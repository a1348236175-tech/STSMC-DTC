"""Generate RoadMix v2 inputs on CPU; never launch model training."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CACHE = BASE / "runtime_cache/roadmix_v2"
for variable in ("TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR", "TORCH_HOME", "XDG_CACHE_HOME"):
    os.environ[variable] = str(CACHE / variable.lower())
    Path(os.environ[variable]).mkdir(parents=True, exist_ok=True)
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone, timedelta

import numpy as np
import pygeohash
from core import ROOT, RoadEnvironment, observe_group, state, split_for, load, write_json, digest
import torch

OUT = BASE / "datasets/roadmix_v2_1"
RUN = BASE / "runs/roadmix_v2_1_preparation"
CN = timezone(timedelta(hours=8))
SPLITS = ("train", "val", "test")


def space(minimum=4):
    assert OUT.resolve().is_relative_to(ROOT)
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < minimum:
        raise OSError(f"Output volume has only {free:.2f} GiB free; no disk fallback")
    return free


def table(path, values):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def sources():
    files = sorted(HERE.glob("*.py")) + [HERE / "protocol.json", BASE / "roadmix_v1/prepare.py"]
    files.append(BASE / "roadmix_v1/road_input.py")
    return {str(path.resolve()): digest(path) for path in files}


def frozen():
    record = load(RUN / "plan.json")
    assert record["sources"] == sources(), "Frozen source changed; create a new version"
    return record


def mark(stage, **values):
    write_json(RUN / "progress.json", dict(at=datetime.now(CN).isoformat(), stage=stage, pid=os.getpid(), **values))


def to_model_row(tid, observed, vocab, fit):
    hashes = [pygeohash.encode(float(y), float(x), 7) for x, y in observed["coords"]]
    tokens = [vocab.setdefault(key, len(vocab)) if fit else vocab.get(key, 2) for key in hashes]
    return dict(traj_id=tid, spatial=torch.tensor(tokens, dtype=torch.long),
                temporal=torch.tensor(np.floor(observed["seconds"] / 60).astype(np.int64) % 1440),
                coords=torch.from_numpy(observed["coords"][:, ::-1].copy()).float(),
                o_poi=torch.from_numpy(observed["origin_poi"].copy()),
                d_poi=torch.from_numpy(observed["destination_poi"].copy()),
                state_label=0, route_label=0, time_label=0, poi_label=0,
                is_noise=False, contrast="", state_name="")


def save_torch(path, value):
    space()
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def generate(env, selection, scenario, pilot):
    plan = frozen()
    cfg = plan["protocol"]
    tier = "pilot" if pilot else "formal"
    home = OUT / tier / f"env_{env.seed}" / scenario
    if (home / "verified.json").exists():
        previous = load(home / "verified.json")
        assert previous["source_hashes"] == sources()
        assert previous["dataset_sha256"] == digest(home / "simstate_joint_dataset.pt")
        print("REUSE VERIFIED", home, flush=True)
        return
    home.mkdir(parents=True, exist_ok=False)
    write_json(home / "protocol_snapshot.json", cfg)
    write_json(home / "geometry_selection_audit_only.json", selection)
    write_json(home / "poi_field_audit_only.json", dict(node_ids=env.nodes, hotspots=env.hotspots.tolist(),
                                                      functions=env.functions.tolist(), poi=env.poi.tolist()))
    counts = cfg["pilot_per_class" if pilot else "per_class"]
    vocab = {"[PAD]": 0, "[MASK]": 1, "[UNK]": 2}
    data, paired, statistics, examples = {}, {key: {} for key in ("clean", "stress")}, {}, []
    all_rejections, seen_fingerprints = Counter(), set()
    started = time.time()
    with gzip.open(home / "latent_paths_audit_only.jsonl.gz", "wt", encoding="utf-8") as path_stream:
        for si, split in enumerate(SPLITS):
            group_count = counts[split] * (4 if scenario == "P8" else 1)
            assert group_count % 4 == 0
            records, truth = [], []
            paired_rows = {key: [] for key in paired}
            for group_index in range(group_count):
                corridor = selection["corridors"][group_index % 4]
                seed = [env.seed, 1 if scenario == "P8" else 2, si, group_index, 510, 0 if pilot else 1]
                group = env.group(corridor, scenario, split, np.random.default_rng(seed))
                all_rejections.update(group["rejected"])
                group_id = hashlib.sha256(f"{cfg['version']}/{tier}/{env.seed}/{scenario}/{split}/{group_index}".encode()).hexdigest()[:24]
                conditions = ("standard",) if split == "train" else ("standard", "clean", "stress")
                observations = {cond: observe_group(env, group, cond, np.random.default_rng(seed + [ci, 600]))
                                for ci, cond in enumerate(conditions)}
                for index, obs in enumerate(observations["standard"]):
                    r, t, c = obs["route"], obs["period"], obs["context"]
                    tid = hashlib.sha256(f"{group_id}/{r}/{t}/{c}".encode()).hexdigest()[:24]
                    route_sha = hashlib.sha256("|".join(obs["path"]["road_ids"]).encode()).hexdigest()
                    trip_sha = hashlib.sha256(obs["clean"].tobytes() + obs["seconds"].tobytes()).hexdigest()
                    if trip_sha in seen_fingerprints:
                        raise ValueError("Duplicate latent trip fingerprint")
                    seen_fingerprints.add(trip_sha)
                    label = state(scenario, corridor["id"], r, t, c)
                    records.append(to_model_row(tid, obs, vocab, split == "train"))
                    truth.append(dict(traj_id=tid, state_label=label, group_id=group_id, corridor=corridor["id"],
                                      route=r, period=t, context=c, origin_node=env.nodes[group["origin"]],
                                      destination_node=env.nodes[group["destinations"][c]],
                                      route_metres=obs["path"]["length"], duration_seconds=group["duration"],
                                      latent_speed_mps=obs["path"]["length"]/group["duration"],
                                      departure_hour=group["clocks"][t], edge_jaccard=obs["path"]["overlap"],
                                      detour=obs["path"]["detour"], route_sha256=route_sha, latent_trip_sha256=trip_sha))
                    path_stream.write(json.dumps(dict(traj_id=tid, group_id=group_id, split=split,
                                                       nodes=obs["path"]["nodes"], road_ids=obs["path"]["road_ids"])) + "\n")
                    for cond in paired_rows:
                        if split != "train":
                            paired_rows[cond].append(to_model_row(tid, observations[cond][index], vocab, False))
                    if split == "train" and group_index < 12 and t == 0:
                        examples.append(dict(traj_id=tid, group_id=group_id, label=label, corridor=corridor["id"],
                                             route=r, context=c, full_road_lonlat=obs["path"]["xy"].tolist(),
                                             observed_lonlat=obs["coords"].tolist()))
                if (group_index+1) % 100 == 0 or group_index+1 == group_count:
                    space()
                    mark("generating", tier=tier, environment=env.seed, scenario=scenario, split=split,
                         completed_groups=group_index+1, total_groups=group_count,
                         elapsed_seconds=time.time()-started)
                    print(tier, env.seed, scenario, split, group_index+1, group_count, flush=True)
            order = np.random.default_rng([env.seed, si, ord(scenario[0]), 810]).permutation(len(records))
            data[split] = [records[int(i)] for i in order]
            truth = [truth[int(i)] for i in order]
            assert Counter(row["state_label"] for row in truth) == Counter({i: counts[split] for i in range(8)})
            table(home / f"{split}_truth_only.csv", truth)
            if split != "train":
                for cond in paired:
                    paired[cond][split] = [paired_rows[cond][int(i)] for i in order]
            tokens = sum(len(row["spatial"]) for row in records)
            oov = sum(int(row["spatial"].eq(2).sum()) for row in records)
            statistics[split] = dict(n=len(records), groups=group_count, per_class=counts[split],
                                     tokens=tokens, oov=oov, oov_ratio=oov/tokens)
    save_torch(home / "simstate_joint_dataset.pt", data)
    write_json(home / "simstate_joint_vocab.json", vocab)
    for cond, value in paired.items():
        save_torch(home / f"{cond}_heldout_inputs_only.pt", value)
    write_json(home / "examples_audit_only.json", examples)
    common = home / "common"
    common.mkdir()
    for split, records in data.items():
        with (common / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(dict(traj_id=row["traj_id"], lonlat=row["coords"].numpy()[:, ::-1].tolist(),
                                             minute=row["temporal"].tolist()), separators=(",", ":")) + "\n")
    info = dict(version=cfg["version"], scenario=scenario, K=8, environment_seed=env.seed,
                tier=tier, statistics=statistics, vocab_size=len(vocab), temporal_vocab_size=1440,
                elapsed_seconds=time.time()-started, rejection_counts=dict(all_rejections),
                source_hashes=sources(), plan_sha256=digest(RUN / "plan.json"),
                dataset_sha256=digest(home / "simstate_joint_dataset.pt"),
                test_performance_scored=False, status="generated_pending_validation")
    write_json(home / "dataset_info.json", info)
    print("GENERATED", home, info["elapsed_seconds"], flush=True)
    from verify import verify
    verify(home, env, pilot)


def prepare():
    space()
    RUN.mkdir(parents=True, exist_ok=True)
    assert not (RUN / "plan.json").exists(), "Do not overwrite an existing frozen plan"
    cfg = load(HERE / "protocol.json")
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(HERE),
                             "-p", "test_*.py", "-v"], capture_output=True, text=True, encoding="utf-8", timeout=180)
    (RUN / "unit_tests.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError("Data tests failed; see unit_tests.log")
    selections = {}
    for seed in cfg["environment_seeds"]:
        env = RoadEnvironment(cfg, seed)
        selection = env.corridors()
        write_json(RUN / f"geometry_{seed}.json", selection)
        selections[str(seed)] = digest(RUN / f"geometry_{seed}.json")
    old = {}
    for seed in (2026112001, 2026112002):
        path = ROOT / cfg["legacy_context"] / f"env_{seed}"
        old[str(seed)] = dict(path=str(path), sha256=digest(path / "simstate_joint_dataset.pt"))
    plan = dict(created=datetime.now(CN).isoformat(), protocol=cfg, sources=sources(),
                geometry_hashes=selections, legacy_C8=old, model_scores_used=False,
                preflight_scope="geometry and unit tests; pilot/full generation still required")
    write_json(RUN / "plan.json", plan)
    snapshot = RUN / "source_snapshot"
    snapshot.mkdir(exist_ok=False)
    for i, path in enumerate(plan["sources"]):
        shutil.copy2(path, snapshot / f"{i:02d}_{Path(path).name}")
    print("DATA DESIGN FROZEN", RUN, flush=True)


def execute(pilot):
    plan = frozen()
    for seed in plan["protocol"]["environment_seeds"]:
        env = RoadEnvironment(plan["protocol"], seed)
        path = RUN / f"geometry_{seed}.json"
        assert digest(path) == plan["geometry_hashes"][str(seed)]
        selection = load(path)
        for scenario in ("P8", "J8"):
            if not pilot:
                gate = OUT / "pilot" / f"env_{seed}" / scenario / "verified.json"
                assert load(gate)["passed"]
            generate(env, selection, scenario, pilot)
    mark("pilot_complete" if pilot else "formal_complete", test_performance_scored=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "pilot", "formal"))
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare()
        else:
            execute(args.action == "pilot")
    except Exception:
        import traceback
        mark("failed", action=args.action, error=traceback.format_exc())
        raise
