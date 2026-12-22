"""STSMC-DTC, standard observations. Use one process per seed."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch as t
import kernels as k
import observations as obs

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "revision_baselines" / "datasets"
DEFAULTS = {"C8": DATA / "roadmix_v12/env_2026112001",
            "J32": DATA / "roadmix_v2_1/formal/env_2026112502/J8"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def configure(seed, device, out):
    k.SEED, k.DEVICE, k.SAVE = seed, device, out
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    t.backends.cudnn.benchmark = False
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    k.seed(seed)


def select(rows, ids, expected):
    lookup = {item["traj_id"]: item for item in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate trajectory")
    ids = list(lookup) if ids is None else ids
    if len(ids) != expected or len(set(ids)) != expected or not set(ids) <= lookup.keys():
        raise ValueError("Generated observations do not match the locked cohort")
    fields = ("traj_id", "spatial", "temporal", "coords", "o_poi", "d_poi")
    return [{f: lookup[i][f] for f in fields} for i in ids]


class Inputs(k.BatchMixin):
    def __init__(self, rows, n, vocab, fitted=None):
        if (n == 0) != (fitted is not None) or n >= len(rows):
            raise ValueError("Pass TRAIN + VAL for fitting, or held-out rows and fitted scales")
        self.n, self.vocab = n, vocab
        self.keys = np.array([r["traj_id"] for r in rows])
        if len(set(self.keys)) != len(rows):
            raise ValueError("Repeated trajectory across splits")
        self.ids = {"train": self.keys[:n], "val": self.keys[n:]}
        lut = {x: i for i, x in enumerate(vocab)}
        spatial = [t.tensor([lut.get(int(x), 2) for x in r["spatial"]]) for r in rows]
        clocks = [t.as_tensor(r["temporal"], dtype=t.long) for r in rows]
        if not all(3 <= len(a) == len(b) == len(r["coords"]) <= 180
                   for a, b, r in zip(spatial, clocks, rows)):
            raise ValueError("Invalid trajectory lengths")
        self.seq = [spatial, clocks]
        self.longest = np.argsort([len(s) for s in spatial[:n]])[-64:]
        self.angle = np.array([int(x[0]) for x in clocks], float) * 2 * np.pi / 1440
        self.poi = t.tensor(obs.matrix("POI only", rows), dtype=t.float32)
        road = obs.matrix("Route only", rows)
        self.xy = (road.reshape(-1,12,2) - [30.6,114.3]) * [111320.,111320.*np.cos(np.deg2rad(30.6))]
        self.stats = {} if n else fitted
        raw = []
        for name, v in [("road", road), ("clock", obs.matrix("Time only", rows)), ("poi", self.poi.numpy())]:
            if n:
                _, mu, radius = k.scaled([v[:n], v[n:]])
                self.stats[name+"_center"], self.stats[name+"_scale"] = mu, radius
            raw.append((v - self.stats[name+"_center"]) / self.stats[name+"_scale"])
        self.raw = np.column_stack(raw)


def fit_encoder(d, scene, clusters, smoke=False):
    core, _, stream, step, _, begin = k.pretrainer(d, scene)
    for epoch in range(1, 2 if smoke else 61):
        begin(epoch)
        losses = []
        for (ix,) in stream(epoch):
            losses.append(step(ix).item())
            if smoke:
                break
        if not np.isfinite(losses).all():
            raise FloatingPointError("Pretraining loss")
        print("pretrain", epoch, np.mean(losses), flush=True)
    ck, opt = k.continuation(d, core.enc.state_dict(), clusters)
    del step, core
    for epoch in range(1, 2 if smoke else 11):
        k.seed(k.SEED * 1000 + epoch)
        losses = []
        for ix, _ in k.batches(d.n, k.SEED, epoch):
            losses.append(k.update(ck, opt, ix, "J")[0].item())
            if smoke:
                break
        ck.net.i0_state.refresh(k.extract(ck, "train"))
        print("joint", epoch, np.mean(losses), flush=True)
    ck.net.eval().requires_grad_(False)
    return ck


def fit_head(ck, scene, clusters):
    d = ck.d
    n = d.n
    z = np.vstack([k.extract(ck, s) for s in ("train","val")])
    stats = dict(d.stats)
    x = k.matrix(k.blocks(d.xy, d.poi.numpy()[:,12:], d.raw, z, n, clusters, stats))
    rng = t.Generator(device=k.DEVICE).manual_seed(k.SEED)
    aug = t.cat([k.route(ck, "train", ix, rng)
                 for ix in np.array_split(np.arange(n), (n+63)//64)])
    xa = k.gpu(x[:n]).clone()
    xa[:,72:328] = (aug-k.gpu(stats["encoder_mu"])) * float(
        np.sqrt(.5*stats["gain"])/stats["encoder_radius"])
    init = k.initial(x[:n], clusters)
    centers, trace = k.exchange(x[:n], init, k.graph(x[:n]), True)
    xt, c, r = k.gpu(x), k.gpu(centers), k.gpu(d.raw)
    logits = 2*xt[:n]@c.T-c.square().sum(1)
    temp = logits.topk(2).values.diff(dim=1).abs().median().clamp_min(1e-5)/3
    con, _, info = k.bilateral(logits/temp, k.support(scene,d.keys,r[:n],xt[:n],c,temp))
    pred, rec = k.train("S", xt, xa, r, c, temp, con, "J")
    # Inference needs population statistics, not individual reference locations.
    for name in ("landmark_od", "landmark_dest"):
        stats.pop(name)
    np.savez(k.SAVE/"stats.npz", **stats, vocab=d.vocab)
    t.save(ck.net.base.state_dict(), k.SAVE/"encoder.pt")
    np.savez(k.SAVE/"validation.npz", ids=d.keys[n:], pred=pred[n:],
             before=k.nearest(x[n:],init), exchanged=k.nearest(x[n:],centers))
    report = dict(scene=scene, seed=k.SEED, trace=trace, support=info, head=rec,
                  train=n, val=len(pred)-n, gain=float(stats["gain"]))
    (k.SAVE/"training.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return pred[n:]


@t.no_grad()
def predict(rows):
    with np.load(k.SAVE/"stats.npz", allow_pickle=False) as f:
        stats = dict(f)
    d = Inputs(rows, 0, stats.pop("vocab").tolist(), stats)
    base = k.Core(len(d.vocab))
    base.load_state_dict(t.load(k.SAVE/"encoder.pt", map_location="cpu", weights_only=True))
    ck = SimpleNamespace(net=k.Net(base).to(k.DEVICE).eval(), d=d)
    z = k.extract(ck,"val")
    x = obs.transform(d.raw,d.xy,z,stats)
    sd = t.load(k.SAVE/"J_S.pt", map_location="cpu", weights_only=True)
    head = k.State(sd["c"],sd["temp"])
    head.load_state_dict(sd)
    p = head.to(k.DEVICE).eval()(k.gpu(x),k.gpu(d.raw))
    return d.keys, p.argmax(1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit","predict","score"))
    parser.add_argument("scene", choices=DEFAULTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"outputs")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda" if t.cuda.is_available() else "cpu")
    args = parser.parse_args()
    scene = args.scene
    cfg = read(ROOT/"configs"/(scene+".json"))
    ids = read(ROOT/"configs"/(scene+"_synthetic_ids.json"))
    if args.seed not in cfg["seeds"] or not __debug__:
        parser.error("Use one of the five configured seeds with assertions enabled")
    data = args.data or DEFAULTS[scene]
    out = args.output/scene/str(args.seed)
    configure(args.seed, args.device, out)
    if args.action == "score":
        import metrics
        with np.load(out/"test.npz", allow_pickle=False) as packet:
            keys, pred = packet["ids"], packet["pred"]
        truth = data/"test_truth_only.csv"
        expected = ids["test"] if scene=="C8" else [r["traj_id"] for r in metrics.rows(truth)]
        np.testing.assert_array_equal(keys, expected)
        panel = metrics.make_panel(scene,truth,keys) if scene=="C8" else metrics.jpanel(truth,keys)
        result = metrics.measure(panel,pred)[0]
        for key in ("route","period","context","same"):
            if key+"_pair_count" in result:
                result[key+"_split_pct"] = 100*result[key+"_split_count"]/result[key+"_pair_count"]
        report = dict(scene=scene, seed=args.seed, **result)
        (out/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        print(report)
        return
    raw = t.load(data/"simstate_joint_dataset.pt", weights_only=True, mmap=True, map_location="cpu")
    if args.action == "fit":
        train = select(raw["train"],ids["train"],cfg["train"])
        val = select(raw["val"],ids["val"],cfg["validation"])
        if scene=="C8":
            vocab = sorted({0,1,2} | {int(x) for row in train for x in row["spatial"]})
        else:
            vocab = list(range(max(read(data/"simstate_joint_vocab.json").values())+1))
        d = Inputs(train+val,len(train),vocab)
        out.mkdir(parents=True,exist_ok=False)
        ck = fit_encoder(d,scene,cfg["clusters"])
        ref = fit_head(ck,scene,cfg["clusters"])
        np.testing.assert_array_equal(ref,predict(val)[1])
        (out/"verified").touch()
    else:
        if not (out/"verified").is_file():
            raise RuntimeError("Finish fitting and validation replay first")
        test = select(raw["test"],ids.get("test"),cfg["test"])
        keys, pred = predict(test)
        if set(keys) & set(ids["train"]+ids["val"]):
            raise ValueError("Test ID in training or validation")
        with (out/"test.npz").open("xb") as f:
            np.savez(f,ids=keys,pred=pred)


if __name__ == "__main__":
    main()
