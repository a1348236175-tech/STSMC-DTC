"""Full-size RoadMix inputs with frozen latent trips and paired observation views."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pygeohash
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from prepare import ROOT, PROTOCOL, METRES, digest, dump, environment, identifiability, path_points
from road_input import choose

FILE = "simstate_joint_dataset.pt"
VOCAB = "simstate_joint_vocab.json"
SPLITS = ("train", "val", "test")
BOUNDS = (114.225, 30.555, 114.335, 30.665)


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    dump(tmp, obj)
    tmp.replace(path)


class Router:
    """CSR Dijkstra on exactly the same directed edges as the preflight graph."""

    def __init__(self, graph):
        self.nodes = list(graph)
        self.index = {n: i for i, n in enumerate(self.nodes)}
        edges = sorted(graph.edges, key=lambda e: (self.index[e[0]], self.index[e[1]]))
        row = np.array([self.index[u] for u, _ in edges])
        self.col = np.array([self.index[v] for _, v in edges], dtype=np.int32)
        self.ptr = np.r_[0, np.cumsum(np.bincount(row, minlength=len(self.nodes)))].astype(np.int32)
        self.length = np.array([graph.edges[e]["length"] for e in edges])
        self.arterial = np.array([any(t in graph.edges[e]["highway"] for t in
                                     ("motorway", "trunk", "primary", "secondary")) for e in edges])

    def route(self, origin, dest, preference, rng):
        cost = self.length * rng.lognormal(0, .18, len(self.length))
        cost *= np.where(self.arterial, preference[0], preference[1])
        graph = csr_matrix((cost, self.col, self.ptr), shape=(len(self.nodes), len(self.nodes)))
        _, pred = dijkstra(graph, directed=True, indices=self.index[origin], return_predecessors=True)
        current, start = self.index[dest], self.index[origin]
        path = [current]
        while current != start:
            current = int(pred[current])
            if current < 0 or len(path) > len(self.nodes):
                raise ValueError("No legal directed road path")
            path.append(current)
        return [self.nodes[i] for i in reversed(path)]


def observe(clean, seconds, poi, spec, rng):
    xy = clean + rng.normal(0, spec["gps_sigma_m"], clean.shape) / METRES
    times = seconds + rng.normal(0, 60 * spec["clock_shift_sd_min"])
    keep = rng.random(len(clean)) >= spec["drop_fraction"]
    keep[[0, -1]] = True
    xy, times = xy[keep], times[keep]
    if not np.isfinite(xy).all() or not np.all(np.diff(times) > 0):
        raise ValueError("Invalid observed geometry/time")
    w, s, e, n = BOUNDS
    if not ((xy[:, 0] > w) & (xy[:, 0] < e) & (xy[:, 1] > s) & (xy[:, 1] < n)).all():
        raise ValueError("Observation outside predeclared common study buffer")
    od = [rng.multinomial(spec["poi_count"], p).astype(np.float32) / spec["poi_count"] for p in poi]
    return xy, times, od


def row_from_observation(tid, xy, times, od, vocab, fit):
    hashes = [pygeohash.encode(float(y), float(x), 7) for x, y in xy]
    tokens = [vocab.setdefault(h, len(vocab)) if fit else vocab.get(h, 2) for h in hashes]
    return dict(traj_id=tid, spatial=torch.tensor(tokens, dtype=torch.long),
                temporal=torch.tensor(np.floor(times / 60).astype(np.int64) % 1440),
                coords=torch.tensor(xy[:, ::-1].copy(), dtype=torch.float32),
                o_poi=torch.tensor(od[0]), d_poi=torch.tensor(od[1]),
                state_label=0, route_label=0, time_label=0, poi_label=0,
                is_noise=False, contrast="", state_name="")


def generate(out, seed, per_class=None):
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(PROTOCOL.read_text("utf8"))
    pre = ROOT / "revision_baselines/runs/roadmix_v12_readycheck_env1"
    audit = json.loads((pre / "audit.json").read_text("utf8"))
    graph_path = pre / "road_network.json"
    if digest(graph_path) != audit["files"][graph_path.name]:
        raise ValueError("Preflight road graph changed")
    _, input_sha = choose()
    if input_sha != audit["sources"]["road_graph_sha256"]:
        raise ValueError("Original road graph changed")
    graph = nx.node_link_graph(json.loads(graph_path.read_text("utf8")), edges="edges")
    env = environment(graph, cfg, seed)
    oracle = identifiability(cfg, env, seed + 1)
    if oracle["expected_MAP_accuracy"] < cfg["data_acceptance"]["minimum_generator_known_MAP"]:
        raise ValueError("Latent demand identifiability failed")
    counts = per_class or cfg["formal_per_class"]
    router = Router(graph)
    dump(out / "protocol_snapshot.json", cfg)
    dump(out / "environment_audit_only.json", dict(fields=env["fields"].tolist(),
         zones=env["centers"].tolist(), poi=env["poi"].tolist(), generator_known=oracle))
    vocab = {"[PAD]": 0, "[MASK]": 1, "[UNK]": 2}
    data, paired, summaries = {}, {c: {} for c in ("clean", "stress")}, {}
    seen, seen_ids, exemplar = set(), set(), []
    start_wall = time.monotonic()
    with (out / "latent_paths_audit_only.jsonl").open("x", encoding="utf8") as paths:
        for si, split in enumerate(SPLITS):
            rng = np.random.default_rng(np.random.SeedSequence([seed, si, 19]))
            order = np.repeat(np.arange(cfg["K"]), counts[split])
            rng.shuffle(order)
            rows, truth = [], []
            for cond in paired:
                paired[cond][split] = []
            for i, c in enumerate(order):
                pat, p = cfg["patterns"][c], env["pair_probabilities"][c]
                oz, dz = divmod(int(rng.choice(p.size, p=p.ravel())), len(env["pools"]))
                origin, dest = (str(rng.choice(env["pools"][z])) for z in (oz, dz))
                route = router.route(origin, dest, cfg["road_cost_preferences"][c], rng)
                xy, distance, road_ids = path_points(graph, route)
                points = int(rng.integers(cfg["sequence_points"][0], cfg["sequence_points"][1] + 1))
                pos = np.linspace(0, distance[-1], points)
                clean = np.column_stack([np.interp(pos, distance, xy[:, j]) for j in (0, 1)])
                clock = float(rng.normal(pat["hour"], pat["hour_sd"]) % 24 * 3600)
                speed = float(np.clip(rng.lognormal(np.log(8), .2), 4, 15))
                seconds = clock + pos / speed
                fp = hashlib.sha256(clean.tobytes() + np.float64(clock).tobytes()).hexdigest()
                tid = hashlib.sha256(f"RoadMix/formal/{seed}/{split}/{i}".encode()).hexdigest()[:24]
                if fp in seen or tid in seen_ids:
                    raise ValueError("Duplicate latent trip or opaque ID")
                seen.add(fp); seen_ids.add(tid)
                poi = [env["poi"][z] for z in (oz, dz)]
                obs = observe(clean, seconds, poi, cfg["observation_conditions"]["standard"],
                              np.random.default_rng(np.random.SeedSequence([seed, si, i, 200])))
                rows.append(row_from_observation(tid, *obs, vocab, split == "train"))
                # Save robustness inputs only for held-out trips. They do not enter fitting.
                if split != "train":
                    for ci, cond in enumerate(paired):
                        obs = observe(clean, seconds, poi, cfg["observation_conditions"][cond],
                                      np.random.default_rng(np.random.SeedSequence([seed, si, i, 300 + ci])))
                        paired[cond][split].append(row_from_observation(tid, *obs, vocab, False))
                truth.append(dict(traj_id=tid, state_label=int(c), latent_trip_sha256=fp,
                                  origin_zone=oz, dest_zone=dz, start_seconds=clock,
                                  route_metres=float(distance[-1]), duration_seconds=float(distance[-1] / speed)))
                paths.write(json.dumps(dict(traj_id=tid, split=split, road_ids=road_ids)) + "\n")
                if split == "train" and sum(x[0] == int(c) for x in exemplar) < 6:
                    exemplar.append((int(c), xy.tolist()))
                if (i + 1) % 500 == 0 or i + 1 == len(order):
                    status = dict(stage="generating", environment_seed=seed, split=split,
                                  completed=i+1, total=len(order), elapsed_seconds=time.monotonic()-start_wall)
                    atomic_json(out / "progress.json", status)
                    print(json.dumps(status), flush=True)
            data[split] = rows
            with (out / f"{split}_truth_only.csv").open("x", newline="", encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=list(truth[0])); w.writeheader(); w.writerows(truth)
            tokens = sum(len(r["spatial"]) for r in rows)
            oov = sum(int(r["spatial"].eq(2).sum()) for r in rows)
            summaries[split] = dict(n=len(rows), tokens=tokens, oov=oov, oov_ratio=oov/tokens)
    torch.save(data, out / FILE)
    dump(out / VOCAB, vocab)
    for cond, parts in paired.items():
        del parts["train"]
        torch.save(parts, out / f"{cond}_heldout_inputs_only.pt")
    dump(out / "example_paths_audit_only.json", exemplar)
    common = out / "common"; common.mkdir()
    for split, rows in data.items():
        with (common / f"{split}.jsonl").open("x", encoding="utf8") as f:
            for row in rows:
                f.write(json.dumps(dict(traj_id=row["traj_id"], lonlat=row["coords"].numpy()[:, ::-1].tolist(),
                                       minute=row["temporal"].tolist()), separators=(",", ":")) + "\n")
    files = {str(p.relative_to(out)): digest(p) for p in out.rglob("*")
             if p.is_file() and p.name != "progress.json"}
    result = dict(status="generated_not_yet_input_verified", environment_seed=seed, K=cfg["K"],
                  formal=per_class is None, counts=summaries, vocab_size=len(vocab),
                  protocol_sha256=digest(PROTOCOL), generator_sha256=digest(__file__),
                  road_graph_sha256=digest(graph_path), source_road_sha256=input_sha,
                  split_rule="independent trips; paired heldout views retain IDs; standard train vocabulary only",
                  routing="CSR directed Dijkstra, same edge set and random positive cost law as NetworkX preflight",
                  rng="split-specific latent RNG; per-trip observation RNG independent of latent generation",
                  common_input_bounds=BOUNDS, identifiability=oracle, files=files)
    atomic_json(out / "audit.json", result)
    atomic_json(out / "progress.json", dict(stage="generated", counts=summaries))
    print(json.dumps(result["counts"]), flush=True)


def verify(folder):
    a = json.loads((folder / "audit.json").read_text("utf8"))
    for name, sha in a["files"].items():
        if digest(folder / name) != sha:
            raise ValueError("Changed data: " + name)
    ds = torch.load(folder / FILE, map_location="cpu", weights_only=True)
    vocab = json.loads((folder / VOCAB).read_text("utf8"))
    seen, fingerprints = set(), set()
    for split in SPLITS:
        with (folder / f"{split}_truth_only.csv").open(encoding="utf8") as f:
            truth = list(csv.DictReader(f))
        if len(truth) != a["counts"][split]["n"] or len(ds[split]) != len(truth):
            raise ValueError("Split count mismatch")
        for row, t in zip(ds[split], truth, strict=True):
            if row["traj_id"] != t["traj_id"] or row["traj_id"] in seen or t["latent_trip_sha256"] in fingerprints:
                raise ValueError("ID/latent fingerprint mismatch")
            seen.add(row["traj_id"]); fingerprints.add(t["latent_trip_sha256"])
            if any(row[k] != 0 for k in ("state_label", "route_label", "time_label", "poi_label")) or row["is_noise"]:
                raise ValueError("Truth leaked into model input")
            n = len(row["spatial"])
            if not 20 <= n <= 180 or row["coords"].shape != (n, 2) or len(row["temporal"]) != n:
                raise ValueError("Incompatible input length")
            if not row["spatial"].ge(2).all() or not row["spatial"].lt(len(vocab)).all():
                raise ValueError("Invalid token")
            if not row["temporal"].ge(0).all() or not row["temporal"].lt(1440).all():
                raise ValueError("Invalid minute")
            for k in ("o_poi", "d_poi"):
                v = row[k]
                if v.shape != (12,) or not torch.isfinite(v).all() or not v.ge(0).all() or abs(float(v.sum())-1) > 1e-5:
                    raise ValueError("Invalid observed POI")
        if a["formal"] and a["counts"][split]["oov_ratio"] > .05:
            raise ValueError("Formal train vocabulary coverage below 95 percent")
    for cond in ("clean", "stress"):
        parts = torch.load(folder / f"{cond}_heldout_inputs_only.pt", map_location="cpu", weights_only=True)
        for split in ("val", "test"):
            if [r["traj_id"] for r in parts[split]] != [r["traj_id"] for r in ds[split]]:
                raise ValueError("Unpaired robustness observations")
    result = dict(status="input_verified", formal=a["formal"], dataset_sha256=a["files"][FILE],
                  audit_sha256=digest(folder / "audit.json"), counts=a["counts"], checked_files=len(a["files"]))
    atomic_json(folder / "verified.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("generate", "verify")); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2026112001)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.action == "generate":
        generate(args.out.resolve(), args.seed, dict(train=24, val=12, test=12) if args.smoke else None)
    else:
        verify(args.out.resolve())
