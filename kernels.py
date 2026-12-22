"""Frozen loss, exchange, support and assignment kernels. Configure once per process."""
import hashlib, math, random
from types import SimpleNamespace as NS
import numpy as np
import torch as t
import torch
from torch.nn import functional as F
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from simstate_config import GAMMA_SEMANTIC, MASK_TOKEN,TEMPORAL_VOCAB_SIZE,ALPHA_TIME_RECON
from simstate_models import SimStateEncoder, MSTMHead, SemanticDecoder, ClusterLayer
TERMS=('reconstruction','semantic','repulsion','instance','state_contrast','mass_kl')
SEED, DEVICE, GPS, FULL = 42, "cpu", False, True

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)

def apply_mask(spatial, temporal, padding_mask, prob=0.15):
    idx = (torch.rand(spatial.shape, device=spatial.device) < prob) & ~padding_mask
    target_s = torch.full_like(spatial, -100)
    target_t = torch.full_like(temporal, -100)
    target_s[idx] = spatial[idx]
    target_t[idx] = temporal[idx]
    masked_s = spatial.clone()
    masked_t = temporal.clone()
    masked_s[idx] = MASK_TOKEN
    masked_t[idx] = MASK_TOKEN
    return (masked_s, masked_t, target_s, target_t)

def semantic_repulsion_loss(z_global, o_poi_true, d_poi_true, margin_ratio=0.8):
    batch_size = z_global.size(0)
    if batch_size < 2:
        return torch.tensor(0.0, device=z_global.device)
    dist_matrix = torch.cdist(z_global, z_global, p=2)
    combined = torch.cat([o_poi_true, d_poi_true], dim=-1)
    sim = torch.mm(F.normalize(combined, p=2, dim=1), F.normalize(combined, p=2, dim=1).t())
    mean_dist = dist_matrix.sum() / (batch_size * (batch_size - 1))
    mask = 1 - torch.eye(batch_size, device=z_global.device)
    repulsion = torch.relu(mean_dist * margin_ratio - dist_matrix) * (1.0 - sim)
    return (repulsion * mask).sum() / (batch_size * (batch_size - 1))

def elapsed(clock, pad):
    return ((clock - clock[:, :1]) % 1440).masked_fill(pad, 0)

def block_scale(x):
    mu = x.mean(0)
    rad = float(np.sqrt(np.square(x - mu).sum(1).mean()))
    if not np.isfinite(rad) or rad <= 1e-07:
        raise ValueError('degenerate training feature block')
    return (mu, rad)

def pool(h, mask):
    m = (~mask).float().unsqueeze(-1)
    return (h * m).sum(1) / m.sum(1)

def observed_view(spatial, clock, padding, origin, destination, probability=0.15):
    choose = (torch.rand(spatial.shape, device=spatial.device) < probability) & ~padding
    choose[:, 0] = False
    last = (~padding).sum(1) - 1
    choose.scatter_(1, last[:, None], False)
    if not bool(choose.any()):
        eligible = ~padding
        eligible[:, 0] = False
        eligible.scatter_(1, last[:, None], False)
        if bool(eligible.any()):
            first = eligible.nonzero()[0]
            choose[first[0], first[1]] = True
    target_s = spatial.masked_fill(~choose, -100)
    target_t = clock.masked_fill(~choose, -100)
    ms, mt = (spatial.masked_fill(choose, 1), clock.masked_fill(choose, 1))
    observed_poi = []
    for value in (origin, destination):
        keep = torch.rand(value.shape, device=value.device) >= probability
        keep[~keep.any(1), 0] = True
        observed_poi.append(value * keep)
    return ((ms, mt, padding, *observed_poi, ~choose), (target_s, target_t))

def batches(count, seed, epoch):
    rng = np.random.default_rng(seed * 1000 + epoch)
    for ix in np.array_split(rng.permutation(count), math.ceil(count / 64)):
        neg = (ix[:, None] + rng.integers(1, count, size=(len(ix), 15))) % count
        yield (ix, neg)

def instance_contrastive(z, za, temperature=0.2):
    sim = F.normalize(z, dim=-1) @ F.normalize(za, dim=-1).T / temperature
    labels = torch.arange(len(z), device=z.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

def cluster_contrastive(q, qa, temperature=0.5):
    a, b = (F.normalize(q.T, dim=-1), F.normalize(qa.T, dim=-1))
    sim = a @ b.T / temperature
    labels = torch.arange(q.shape[1], device=q.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

def state_loss(self, q, qa):
    contrast = cluster_contrastive(q, qa)
    mass = 0.5 * (q.mean(0) + qa.mean(0))
    mass_kl = (mass * (mass.clamp_min(1e-30).log() - self.initial_mass.log())).sum()
    return (contrast, mass_kl)

class Single(t.nn.Module):
    """One Euclidean dictionary with fixed memberships for centroid transport."""
    state_loss = state_loss

    def __init__(self, route, ctx, k):
        super().__init__()
        x = np.column_stack((route, ctx))
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED, algorithm='lloyd').fit(x)
        dist = np.sort(km.transform(x) ** 2, axis=1)
        labels = km.labels_.astype('int64')
        self.register_buffer('initial_mass', t.tensor(np.bincount(labels, minlength=k) / len(x)))
        self.register_buffer('track_labels', t.tensor(labels))
        self.register_buffer('anchor', t.tensor(km.cluster_centers_))
        self.register_buffer('temp', t.tensor(max(float(np.median(dist[:, 1] - dist[:, 0])) / 3, 1e-08), dtype=t.float64))
        self.offset = t.nn.Parameter(t.zeros_like(self.anchor))

    def forward(self, route, context, hard=False):
        x = t.cat((route.double(), context.double()), 1)
        d = (x[:, None] - self.anchor - self.offset).square().sum(2)
        return (-d / self.temp).softmax(1)

    @t.no_grad()
    def refresh(self, route):
        labels = self.track_labels.cpu().numpy()
        new = np.stack([route[labels == i].mean(0) for i in range(len(self.anchor))])
        self.anchor[:, :256].copy_(t.as_tensor(new, device=DEVICE))

def scale_context(poi, angle, fitted=None):
    poi, angle = (np.asarray(poi, dtype=float), np.asarray(angle, dtype=float))
    if poi.shape[1] != 24 or not np.isfinite(poi).all() or np.any(poi < 0):
        raise ValueError('Expected actual 12D origin and destination proportions')
    np.testing.assert_allclose(poi[:, :12].sum(1), 1.0, atol=2e-05)
    np.testing.assert_allclose(poi[:, 12:].sum(1), 1.0, atol=2e-05)
    blocks = [np.sqrt(poi[:, :12]), np.sqrt(poi[:, 12:]), np.stack([np.sin(angle), np.cos(angle)], 1)]
    if fitted is None:
        fitted = {}
        for j, x in enumerate(blocks):
            mu = x.mean(0)
            radius = max(float(np.sqrt(np.square(x - mu).sum(1).mean())), 1e-06)
            fitted[f'mu{j}'], fitted[f'radius{j}'] = (mu, np.array(radius))
    x = np.concatenate([(b - fitted[f'mu{j}']) / fitted[f'radius{j}'] for j, b in enumerate(blocks)], 1) / np.sqrt(3.0)
    return (x.astype(np.float64), fitted)

def setup(ck, head, arm):
    if hasattr(ck.net, 'i0_state'):
        del ck.net.i0_state
    ck.net.requires_grad_(False)
    ck.net.base.enc.requires_grad_(True)
    ck.net.base.mstm.requires_grad_(True)
    ck.net.base.sem.requires_grad_(True)
    ck.net.add_module('i0_state', head.to(DEVICE))
    ck.net.i0_state.requires_grad_(arm == 'J')
    groups = [dict(params=list(ck.net.base.enc.parameters()), lr=1.25e-05), dict(params=[*ck.net.base.mstm.parameters(), *ck.net.base.sem.parameters()], lr=5e-05)]
    if arm == 'J':
        groups.append(dict(params=list(ck.net.i0_state.parameters()), lr=0.0001, weight_decay=0.0))
    ck.net.zero_grad(set_to_none=True)
    return t.optim.AdamW(groups, weight_decay=0.0001)

def observations(ck, features):
    ck.i0_context = {s: t.as_tensor(features['context_' + s], device=DEVICE) for s in ('train', 'val')}
    ck.i0_scaling = [tuple((t.as_tensor(features['scale_' + key + str(i)], device=DEVICE) for key in ('mu', 'radius'))) for i in range(3)]
    ck.i0_angle = {s: t.as_tensor(features['angle_' + s], device=DEVICE) for s in ('train', 'val')}

def augmented_context(ck, ix, o, d):
    angle = ck.i0_angle['train'][t.as_tensor(ix, device=DEVICE)]
    blocks = (o.double().clamp_min(0).sqrt(), d.double().clamp_min(0).sqrt(), t.stack([angle.sin(), angle.cos()], 1))
    return t.cat([(v - mu) / radius for v, (mu, radius) in zip(blocks, ck.i0_scaling)], 1) / np.sqrt(3.0)

@t.no_grad()
def extract(ck, split):
    ck.net.eval()
    parts = []
    for ix in np.array_split(np.arange(len(ck.d.ids[split])), (len(ck.d.ids[split]) + 63) // 64):
        s, c, pad, o, d = ck.d.batch(split, ix)
        x, _ = ck.net.route(s, elapsed(c, pad), pad, o, d)
        parts.append(x[:, :256].cpu().numpy().astype(np.float64))
    return np.concatenate(parts)

def update(ck, opt, ix, arm):
    net = ck.net
    net.train()
    opt.zero_grad(set_to_none=True)
    s, c, pad, o, d = batch = ck.d.batch('train', ix)
    aug, target = observed_view(*batch)
    ms, mt, pad, mo, md, visible = aug
    rel = elapsed(c, pad)
    x, z = net.route(s, rel, pad, o, d)
    xa, za = net.route(ms, rel.masked_fill(~visible, 1).masked_fill(pad, 0), pad, mo, md)
    hidden, _ = net.base.enc(ms, mt, pad, mo, md)
    ps, pt = net.base.mstm(hidden)
    rc = F.cross_entropy(ps.flatten(0, 1), target[0].flatten()) + 0.4 * F.cross_entropy(pt.flatten(0, 1), target[1].flatten())
    po, pd = net.base.sem(za)
    sem = 0.5 * (F.kl_div((po + 1e-08).log(), o, reduction='batchmean') + F.kl_div((pd + 1e-08).log(), d, reduction='batchmean'))
    rep = semantic_repulsion_loss(z, o, d) if FULL else z.new_zeros(())
    if not FULL: sem = z.new_zeros(())
    if GPS: rc = F.cross_entropy(ps.flatten(0,1),target[0].flatten())
    instance = instance_contrastive(z, za)
    cluster = z.new_zeros(())
    mass = z.new_zeros(())
    if arm == 'J':
        q = net.i0_state(x[:, :256], ck.i0_context['train'][t.as_tensor(ix, device=DEVICE)])
        qa = net.i0_state(xa[:, :256], augmented_context(ck, ix, mo, md) if FULL else ck.i0_context["train"][t.as_tensor(ix, device=DEVICE)])
        cluster, mass = net.i0_state.state_loss(q, qa)
    loss = 0.35 * rc + 0.1 * sem + 0.1 * rep + 0.1 * instance + 0.7 * cluster + 0.05 * mass
    if not bool(t.isfinite(loss)):
        raise FloatingPointError('Nonfinite I0 continuation loss')
    loss.backward()
    norm = t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    values = dict(zip(TERMS, [v.detach() for v in (rc, sem, rep, instance, cluster, mass)]))
    return (loss.detach(), values, float(norm))

@t.no_grad()
def route(ck, mode, ids, rng=None):
    spatial, clock, pad, o, d = ck.d.batch(mode, ids)
    if rng is not None:
        j = t.arange(pad.shape[1], device=pad.device)[None]
        inner = (j > 0) & (j < ((~pad).sum(1) - 1)[:, None])
        spatial = spatial.masked_fill(inner & (t.rand(pad.shape, device=pad.device, generator=rng) < 0.15), 1)
    rel = elapsed(clock, pad)
    x, _ = ck.net.route(spatial, rel, pad, o, d)
    return x[:, :256]

def norm(x, n, params, key):
    center = x[:n].mean(0)
    radius = float(np.sqrt(np.square(x[:n] - center).sum(1).mean()))
    assert radius > 1e-08
    params[key + '_mu'] = center
    params[key + '_radius'] = radius
    return (x - center) / radius

def blocks(xy, dest, raw, z, n, k, params):
    road = norm(xy.reshape(len(xy), -1), n, params, 'road')
    alpha = np.linspace(0, 1, 12)[None, :, None]
    residual = xy - ((1 - alpha) * xy[:, 0:1] + alpha * xy[:, -1:])
    shape = norm(residual[:, 1:-1].reshape(len(xy), -1), n, params, 'shape')
    od = road[:, [0, 1, -2, -1]]
    rng = np.random.default_rng(42)
    ix = rng.choice(n, min(2048, n), replace=False)
    d = cdist(road[ix], road[:n], 'sqeuclidean')
    j0 = max(1, n // k)
    d.partition(j0, axis=1)
    rho = float(np.median(d[:, j0]))
    del d
    gain = 1 / (1 + (rho / 0.2) ** 2)
    prox = cdist(od[ix], od[ix], 'sqeuclidean')
    bandwidth = float(np.median(np.partition(prox, len(ix) // k, axis=1)[:, len(ix) // k]))
    baseline = []
    for start in range(0, len(od), 1024):
        dd = cdist(od[start:start + 1024], od[ix], 'sqeuclidean')
        weights = np.exp(-dd / max(2 * bandwidth, 1e-08))
        baseline.append(weights @ dest[ix] / weights.sum(1, keepdims=True).clip(1e-30))
    innovation = norm(dest - np.vstack(baseline), n, params, 'innovation') if FULL else np.zeros_like(dest)
    params.update(rho=rho, gain=gain, bandwidth=bandwidth, landmark_od=od[ix], landmark_dest=dest[ix])
    deep = norm(z, n, params, 'encoder')
    return dict(base=np.column_stack([raw[:, 24:], np.sqrt(gain) * road, np.sqrt(0.5 * gain) * deep]), shape=shape * np.sqrt(0.5 * gain), innovation=innovation * np.sqrt(0.5 * gain))

def matrix(parts, deep=True, shape=True):
    x = parts['base'] if deep else parts['base'][:, :72]
    if shape:
        x = np.column_stack([x, parts['shape']])
    return x.astype('float32')

def distance_gap(x, y):
    diff = x.mean(0) - y.mean(0)
    return float(diff @ diff / max(1e-10, (x @ diff).std() + (y @ diff).std()))

def split(x, v):
    v = v - v.mean(0)
    if v.shape[1] > 64:
        pc = np.zeros(v.shape[1])
        pc[v.var(0).argmax()] = 1
        for _ in range(12):
            pc = v.T @ (v @ pc)
            pc /= max(np.linalg.norm(pc), 1e-10)
    else:
        pc = np.linalg.eigh(v.T @ v)[1][:, -1]
    score = v @ pc
    cut = 0.0
    for _ in range(20):
        side = score <= cut
        if min(side.mean(), 1 - side.mean()) < 0.12:
            return None
        new = 0.5 * (score[side].mean() + score[~side].mean())
        if abs(cut - new) < 1e-07:
            break
        cut = new
    return (distance_gap(x[side], x[~side]), x[side].mean(0), x[~side].mean(0))

def evidence(a, b):
    return distance_gap(a, b) ** 2 * 2 * len(a) * len(b) / (len(a) + len(b))

@t.no_grad()
def graph(x):

    def scaled(v):
        v = gpu(v)
        v = v - v.mean(0)
        return v / v.square().sum(1).mean().sqrt().clamp_min(1e-09)
    clock, poi, road, shape = [scaled(v) for v in (x[:, :24], x[:, 24:48], x[:, 48:72], x[:, -20:])]
    od = scaled(x[:, [48, 49, 70, 71]])
    edges = []
    for pools, target in [([clock, od, poi], shape), ([clock, road, shape], poi)]:
        cond = t.cat(pools, 1)
        ids = []
        for lo in range(0, len(x), 384):
            sl = slice(lo, lo + 384)
            d = t.cdist(cond[sl], cond)
            d[:, lo:lo + len(d)].fill_diagonal_(t.inf)
            ix = d.topk(128, largest=False).indices
            dist = (target[ix] - target[sl, None]).square().sum(-1)
            order = dist.argsort(1)
            ids.append(ix.gather(1, t.cat((order[:, :16], order[:, -16:]), 1)))
        index = t.cat(ids).cpu().numpy()
        assert not np.any(index == np.arange(len(x))[:, None])
        edges.append(index)
    return np.stack(edges, axis=1)

def score(y, edges):
    agree = (y[:, None, None] == y[edges]).reshape(len(y), 2, 2, 16).sum((0, 3))
    return (agree[:, 0] - agree[:, 1]) / (16 * len(y))

def offers(x, y, k, stage, wide):
    rows = [x[y == j] for j in range(k)]
    if min(map(len, rows)) < 3:
        return []
    cost = distance_gap if stage == 'F' else evidence
    pairs = sorted(((cost(a, b), i, j) for i, a in enumerate(rows) for j, b in enumerate(rows[:i])))
    splits = []
    for i, a in enumerate(rows):
        if len(a) < 30:
            continue
        prop = split(a, a[:, 24:48])
        if prop is None or prop[0] < 1.5:
            continue
        gain, l, r = prop
        if stage == 'H':
            side = cdist(a[:, 24:48], np.stack([l, r])[:, 24:48], 'sqeuclidean').argmin(1) == 0
            if min(side.mean(), 1 - side.mean()) < 0.12 or distance_gap(a[side], a[~side]) < 1.5:
                continue
            gain = cost(a[side], a[~side])
            l, r = (a[side].mean(0), a[~side].mean(0))
        allowed = [v for v in pairs if i not in v[1:]]
        for v, j, b in allowed[:4 if wide else 1]:
            ratio = gain / max(v, 1e-06 if stage == 'F' else 1e-08)
            if not wide and ratio <= 1.1:
                continue
            merged = np.vstack([rows[j], rows[b]]).mean(0)
            splits.append((ratio, i, j, b, l, r, merged))
    splits.sort(key=lambda a: -a[0])
    if not wide:
        return splits[:1]
    top = list(dict.fromkeys((v[1] for v in splits)))[:2]
    return [v for v in splits if v[1] in top]

def nearest(x, c):
    return (2 * (x @ c.T) - np.einsum('ij,ij->i', c, c)).argmax(1)

def trial(x, c, y, offer):
    _, i, j, b, l, r, merged = offer
    z = c.copy()
    z[i], z[j], z[b] = (l, merged, r)
    last = y
    for _ in range(25):
        ids = nearest(x, z)
        if np.array_equal(ids, last):
            return (z, ids)
        if np.bincount(ids, minlength=len(c)).min() < 3:
            return None
        z = np.stack([x[ids == j].mean(0) for j in range(len(c))])
        last = ids
    return (z, nearest(x, z))

def exchange(x, initial, edges, wide):
    x = x.astype(float)
    c = initial.astype(float)
    y = nearest(x, c)
    base = score(y, edges)
    log = {'start': base.tolist(), 'steps': []}
    for stage in ('F', 'H'):
        for step in range(len(c) // 2):
            best = None
            gain = 1e-12
            record = dict(stage=stage, step=step, selected=None, trials=[])
            for idx, offer in enumerate(offers(x, y, len(c), stage, wide)):
                ratio, i, j, b, *_ = offer
                info = dict(ratio=ratio, split=i, merge=[j, b])
                record['trials'].append(info)
                result = trial(x, c, y, offer)
                if result is None:
                    info['invalid'] = True
                    continue
                z, ids = result
                new = score(ids, edges)
                change = new - base
                info.update(delta=change.tolist(), changed=int((y != ids).sum()))
                if change.mean() > gain:
                    gain = change.mean()
                    best = (z, ids, new)
                    record['selected'] = idx
            log['steps'].append(record)
            if best is None:
                break
            c, y, base = best
    final = c.astype('float32')
    assert len(np.unique(nearest(x, final))) == len(c)
    log['end'] = score(nearest(x, final), edges).tolist()
    return (final, log)

class State(t.nn.Module):

    def __init__(self, centers, temp):
        super().__init__()
        self.c = t.nn.Parameter(centers.clone())
        self.register_buffer('temp', temp.clone())
        self.project = t.nn.Sequential(t.nn.Linear(72, 128), t.nn.LayerNorm(128), t.nn.SiLU(), t.nn.Linear(128, centers.shape[1]))
        t.nn.init.zeros_(self.project[-1].weight)
        t.nn.init.zeros_(self.project[-1].bias)

    def forward(self, x, raw):
        z = x + self.project(raw)
        return ((2 * z @ self.c.T - self.c.square().sum(1)) / self.temp).softmax(1)

def initial(x, k):
    return KMeans(n_clusters=k, n_init=20, random_state=SEED, algorithm='lloyd').fit(x).cluster_centers_

def gpu(a):
    return t.as_tensor(a, device=DEVICE, dtype=t.float32)

def soft_sil(x, p):
    with t.no_grad():
        dist = t.cdist(x, x)
        dist.fill_diagonal_(0)
    within = dist @ p / (p.sum(0) - p).clamp_min(1e-06)
    best, idx = within.topk(2, dim=1, largest=False)
    other = t.where(t.arange(p.shape[1], device=x.device) == idx[:, :1], best[:, 1:2], best[:, :1])
    return (p * (other - within) / t.maximum(other, within).clamp_min(1e-06)).sum(1).mean()

def gap(logits, y):
    win = logits.gather(1, y[:, None]).squeeze(1)
    other = logits.scatter(1, y[:, None], -t.inf).amax(1)
    return win - other

@t.no_grad()
def support(scene, ids, r, x, c, temp):
    n = len(r)
    groups = np.arange(n)
    if scene == 'full':
        groups = np.unique([s.rsplit('-', 1)[0] for s in ids[:n]], return_inverse=True)[1]
    halves = np.array_split(np.random.default_rng(SEED).permutation(groups.max() + 1), 2)
    fold = np.empty(groups.max() + 1, dtype=np.int8)
    for k, ix in enumerate(halves):
        fold[ix] = k
    groups_t = t.as_tensor(groups, device=r.device)
    z = (2 * x @ c.T - c.square().sum(1)) / temp
    y = z.argmax(1)
    target = gap(z, y).clamp_max(1.0)
    stable = t.ones((n, 2), device=r.device, dtype=t.bool)
    ctx = r[:, 24:].contiguous()
    for half in range(2):
        pool = t.as_tensor(np.flatnonzero(fold[groups] == half), device=r.device)
        bank = ctx[pool]
        for start in range(0, n, 384):
            sl = slice(start, start + 384)
            d = t.cdist(ctx[sl], bank)
            d.masked_fill_(groups_t[sl, None] == groups_t[pool][None, :], t.inf)
            a = pool[d.topk(64, largest=False, sorted=True).indices]
            route = (r[a, :24] - r[sl, None, :24]).square().sum(-1)
            b = a.gather(1, route.topk(16, largest=False).indices)
            stable[sl] &= (y[t.stack([a[:, :16], b], 1)] == y[sl, None, None]).all(2)
    core = stable.any(1)
    p = t.stack([core[y == j].float().mean() for j in range(len(c))])
    weights = {'A': t.ones_like(target), 'P': core.float(), 'S': (2 * p[y] - 1).relu()}
    meta = dict(n_groups=int(len(fold)), core_fraction=float(core.float().mean()), cluster_support=p.tolist(), mean_weight={k: float(v.mean()) for k, v in weights.items()})
    return (y, target, weights, meta)

def train(arm, x, aug, r, c, temp, constraints, scene):
    n = len(aug)
    t.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = State(c, temp).to(DEVICE)
    opt = [t.optim.Adam([net.c], lr=0.001), t.optim.Adam(net.project.parameters(), lr=0.002)]
    with t.no_grad():
        y = net(x[:n], r[:n]).argmax(1)
        mass = t.bincount(y, minlength=len(c)) / n
        assert mass.min() > 0
    initial, target, weights, _ = constraints
    assert t.equal(initial, y)
    curve = []
    for epoch in range(12):
        values = []
        for idx in np.array_split(rng.permutation(n), 24):
            ix = t.as_tensor(idx, device=DEVICE)
            net.zero_grad(set_to_none=True)
            z = x[ix] + net.project(r[ix])
            logits = (2 * z @ net.c.T - net.c.square().sum(1)) / net.temp
            prob = logits.softmax(1)
            shortfall = (target[ix] - gap(logits, initial[ix])).relu()
            penalty = (weights[arm][ix] * shortfall).mean()
            view = net(aug[ix], r[ix])
            soft = soft_sil(r[ix], prob)
            contrast = cluster_contrastive(prob, view)
            avg = prob.mean(0)
            keep = (avg * (avg.clamp_min(1e-08) / mass).log()).sum()
            loss = 0.1 * contrast + 0.02 * keep + 10 * (0.02 - avg).relu().sum() - soft + penalty
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            for o in opt:
                o.step()
            values.append(t.stack((loss, contrast, soft, penalty)).detach())
        row = t.stack(values).mean(0).tolist()
        assert np.isfinite(row).all()
        curve.append(row)
    assert not t.equal(net.c, c) and net.project[-1].weight.abs().max() > 0
    with t.no_grad():
        net.eval()
        pred = net(x, r).argmax(1).cpu().numpy()
        delta = float((net.c - c).norm())
        path = SAVE / (scene + '_' + arm + '.pt')
        tmp = path.with_suffix('.writing')
        t.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
        tmp.replace(path)
        replay = State(c, temp).to(DEVICE).eval()
        replay.load_state_dict(t.load(path, map_location='cpu', weights_only=True))
        np.testing.assert_array_equal(replay(x, r).argmax(1).cpu().numpy(), pred)
    return (pred, dict(curve=curve, center_change=delta, model=sha(path), reloaded=True))

@t.no_grad()
def bilateral(logits, constraints):
    y, target, weights, meta = constraints
    rival = logits.scatter(1, y[:, None], -t.inf).argmax(1)
    assert (rival != y).all() and t.equal(logits.argmax(1), y)
    w = (2 * logits.new_tensor(meta['cluster_support']) - 1).relu()
    assert t.equal(w[y], weights['S'])
    weight = t.minimum(w[y], w[rival])
    assert (weight <= weights['S']).all()
    info = dict(active_clusters=int((w > 0).sum()), old_mean=float(weights['S'].mean()), mean=float(weight.mean()), active=int((weight > 0).sum()), reduced=int((weight < weights['S']).sum()), cluster_support=meta['cluster_support'])
    return ((y, target, dict(S=weight), meta), rival, info)

def scaled(pair):
    x = pair[0].astype(float)
    mu = x.mean(0)
    radius = float(np.linalg.norm(x - mu) / np.sqrt(len(x)))
    assert radius > 0 and np.isfinite(radius)
    return ([(z - mu) / radius for z in pair], mu, radius)

class BatchMixin:
    def batch(self,s,ix):
        ix=np.asarray(ix)+(self.n if s=='val' else 0)
        sp,tm=[t.nn.utils.rnn.pad_sequence([v[i] for i in ix],batch_first=True) for v in self.seq]
        pad=t.arange(sp.shape[1])[None,:]>=t.tensor([len(self.seq[0][i]) for i in ix])[:,None]
        poi=self.poi[ix]
        return tuple(x.to(DEVICE) for x in (sp,tm,pad,poi[:,:12].contiguous(),poi[:,12:].contiguous()))

class Core(t.nn.Module):
    def __init__(self,v):
        super().__init__()
        self.enc=SimStateEncoder(v,1440,d_model=256,use_temporal=not GPS,use_poi=FULL,poi_scale=.2)
        self.mstm=MSTMHead(256,v,1440)
        self.sem=SemanticDecoder(256)
        self.register_buffer('means',t.zeros(280))
        self.register_buffer('rads',t.ones(280))
    def features(self,s,c,pad,o,d):
        h,z=self.enc(s,c,pad,o,d)
        return (t.cat((pool(h,pad),o,d),1)-self.means)/self.rads,z

class Net(t.nn.Module):
    def __init__(self,core):
        super().__init__()
        self.base=core
    def route(self, s, rel, pad, o, d):
        hidden_ends = s.clone()
        hidden_ends[:, 0] = 1
        hidden_ends.scatter_(1, ((~pad).sum(1) - 1)[:, None], 1)
        return self.base.features(hidden_ends, rel, pad, torch.zeros_like(o), torch.zeros_like(d))

def pretrainer(d,scene):
    seed(SEED)
    core=Core(len(d.vocab)).to(DEVICE)
    if scene=='J32': ClusterLayer(8,256)
    opt=t.optim.AdamW(core.parameters(),lr=.0001,weight_decay=.0001)
    def begin(ep):
        if scene=='J32': seed(SEED*10000+ep)
    def stream(ep):
        if scene=='J32':
            for ix in t.utils.data.DataLoader(range(d.n),batch_size=64,shuffle=True,num_workers=0,
                    generator=t.Generator().manual_seed(SEED*10000+ep)):yield (ix.numpy(),)
        else:
            order=np.random.default_rng(SEED+ep).permutation(d.n)
            for pos in range(0,d.n,64):yield (order[pos:pos+64],)
    def step(ix):
        s,c,pad,o,dest=d.batch('train',ix)
        _, z = core.enc(s,c,pad,o,dest)
        ms,mt,ys,yt=apply_mask(s,c,pad,prob=.15)
        h,_=core.enc(ms,mt,pad,o,dest)
        ps=core.mstm.s_pred(h)
        loss=F.cross_entropy(ps.flatten(0,1),ys.flatten())
        if not GPS:loss+=ALPHA_TIME_RECON*F.cross_entropy(core.mstm.t_pred(h).flatten(0,1),yt.flatten())
        if FULL:
            po, pd = core.sem(z)
            loss += GAMMA_SEMANTIC * (F.kl_div((po + 1e-08).log(), o, reduction='batchmean') + F.kl_div((pd + 1e-08).log(), dest, reduction='batchmean'))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not FULL: assert all(p.grad is None for p in core.enc.poi_proj.parameters())
        if GPS:assert core.enc.temporal_emb.weight.grad is None
        t.nn.utils.clip_grad_norm_(core.enc.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        return loss.detach().reshape(1)
    return core,opt,stream,step,(d.longest,),begin

def continuation(d,enc,k):
    seed(SEED)
    core=Core(len(d.vocab))
    core.enc.load_state_dict(enc)
    ck=NS(net=Net(core).to(DEVICE),d=d)
    ck.net.eval()
    with t.inference_mode():
        rows=[]
        for ix in np.array_split(np.arange(d.n),math.ceil(d.n/64)):
            s,c,pad,o,dest=d.batch('train',ix)
            rows.append(core.features(s,elapsed(c,pad),pad,o,dest)[0].cpu().numpy())
        raw=np.concatenate(rows)
        for sl in [slice(0,256),slice(256,280)][:2 if FULL else 1]:
            mu,rad=block_scale(raw[np.arange(d.n),sl])
            core.means[sl].copy_(t.as_tensor(mu))
            core.rads[sl].fill_(rad)
    if FULL:
        f={}
        scale=None
        for s,sl in [('train',slice(None,d.n)),('val',slice(d.n,None))]:
            angle=d.angle[sl]
            f['angle_'+s]=angle
            f['context_'+s],scale=scale_context(d.poi.numpy()[sl],angle,scale)
        f.update({'scale_'+a:b for a,b in scale.items()})
        observations(ck,f)
    else:
        v=np.column_stack([np.sin(d.angle),np.cos(d.angle)])
        ctx=scaled([v[:d.n],v[d.n:]])[0][0] if not GPS else np.zeros((d.n,2))
        ck.i0_context={'train':t.as_tensor(ctx,device=DEVICE)}
    x=extract(ck,'train')
    head=Single(x,ck.i0_context['train'].cpu().numpy(),k)
    opt=setup(ck,head,'J')
    return ck,opt
