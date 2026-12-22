"""Independent structural validation and validation-only observed-feature probes."""
import csv
import gzip
import hashlib
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits
import torch

from core import load, write_json, split_for, digest


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fingerprint(row, keys):
    value = hashlib.sha256()
    for key in keys:
        array = row[key].numpy()
        value.update(str(array.shape).encode())
        value.update(array.tobytes())
    return value.hexdigest()


def ambiguity_bound(records, truth, keys):
    buckets = defaultdict(Counter)
    for row, label in zip(records, truth, strict=True):
        buckets[fingerprint(row, keys)][int(label["state_label"]) ] += 1
    return sum(max(counts.values()) for counts in buckets.values()) / len(records)


def match_check(records, truth, scene):
    groups = defaultdict(dict)
    for row, label in zip(records, truth, strict=True):
        key = tuple(int(label[name]) for name in ("route", "period", "context"))
        assert key not in groups[label["group_id"]]
        groups[label["group_id"]][key] = row
    for group in groups.values():
        assert len(group) == (2 if scene == "P8" else 8)
        for (r, t, c), row in group.items():
            other = group[(1-r, t, c)]
            for field in ("temporal", "o_poi", "d_poi"):
                assert torch.equal(row[field], other[field]), (scene, field, "route pair mismatch")
            assert torch.equal(row["coords"][[0, -1]], other["coords"][[0, -1]])
            if scene == "J8":
                other = group[(r, 1-t, c)]
                for field in ("coords", "spatial", "o_poi", "d_poi"):
                    assert torch.equal(row[field], other[field]), (field, "time pair mismatch")
                assert torch.equal(row["temporal"], group[(r, t, 1-c)]["temporal"])
                assert torch.equal(row["o_poi"], group[(r, t, 1-c)]["o_poi"])
    return len(groups)


def observed_features(records):
    result = {name: [] for name in ("OD", "route", "time", "POI")}
    q = np.linspace(0, 1, 12)
    for row in records:
        xy = row["coords"].numpy().astype(float)
        result["OD"].append(xy[[0, -1]].ravel())
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0) * [111195., 111195.*np.cos(np.deg2rad(30.61))], axis=1))]
        keep = np.r_[True, np.diff(distance) > 1e-8]
        sampled = np.column_stack([np.interp(q*distance[-1], distance[keep], col[keep]) for col in xy.T])
        result["route"].append(sampled.ravel())
        clock = row["temporal"].numpy().astype(float)
        angle = np.interp(q*(len(clock)-1), np.arange(len(clock)), np.unwrap(clock * 2*np.pi/1440))
        result["time"].append(np.column_stack((np.sin(angle), np.cos(angle))).ravel())
        result["POI"].append(np.r_[row["o_poi"].numpy(), row["d_poi"].numpy()])
    return {key: np.asarray(value) for key, value in result.items()}


def metrics(truth, predicted):
    matrix = np.zeros((8, 8), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    rows, cols = linear_sum_assignment(-matrix)
    return dict(NMI=float(normalized_mutual_info_score(truth, predicted)),
                ARI=float(adjusted_rand_score(truth, predicted)),
                UACC=float(matrix[rows, cols].sum()/len(truth)),
                Purity=float(matrix.max(0).sum()/len(truth)))


def probes(home, data, truth):
    from generate import table
    matrices = [observed_features(data[split]) for split in ("train", "val")]
    scaled = [{}, {}]
    for key in matrices[0]:
        mean = matrices[0][key].mean(0)
        scale = np.sqrt(np.mean(np.sum((matrices[0][key]-mean)**2, axis=1)))
        for i in range(2):
            scaled[i][key] = (matrices[i][key]-mean)/max(scale, 1e-8)
    labels = np.array([int(row["state_label"]) for row in truth["val"]])
    definitions = {key: [key] for key in ("OD", "route", "time", "POI")}
    definitions.update(time_POI=["time", "POI"], full=["route", "time", "POI"])
    report = []
    for name, keys in definitions.items():
        train, val = [np.concatenate([scaled[i][key] for key in keys], axis=1) for i in range(2)]
        with threadpool_limits(2):
            model = KMeans(n_clusters=8, random_state=42, n_init=10, algorithm="lloyd").fit(train)
            predicted = model.predict(val)
        report.append(dict(feature=name, protocol="train_fit_val_assign_diagnostic_not_selection_gate",
                           train_n=len(train), val_n=len(val), **metrics(labels, predicted)))
    table(home / "validation_information_probes.csv", report)
    write_json(home / "validation_information_probes.json", report)


def verify(home, env, pilot):
    cfg = env.cfg
    info = load(home / "dataset_info.json")
    assert digest(home / "simstate_joint_dataset.pt") == info["dataset_sha256"]
    data = torch.load(home / "simstate_joint_dataset.pt", map_location="cpu", weights_only=True)
    vocab = load(home / "simstate_joint_vocab.json")
    scene = info["scenario"]
    truth, ids, group_splits, endpoint_splits, unique_paths, bounds = {}, set(), {}, {}, {}, {}
    id_to_truth = {}
    for split, records in data.items():
        truth[split] = read_rows(home / f"{split}_truth_only.csv")
        assert len(records) == len(truth[split]) == info["statistics"][split]["n"]
        assert Counter(int(row["state_label"]) for row in truth[split]) == Counter({i: info["statistics"][split]["per_class"] for i in range(8)})
        paths = defaultdict(set)
        for row, label in zip(records, truth[split], strict=True):
            tid = row["traj_id"]
            assert tid == label["traj_id"] and tid not in ids
            ids.add(tid)
            id_to_truth[tid] = label
            assert row["state_label"] == row["route_label"] == row["time_label"] == row["poi_label"] == 0
            assert not row["is_noise"] and not row["contrast"] and not row["state_name"]
            assert set(row) == {"traj_id", "spatial", "temporal", "coords", "o_poi", "d_poi", "state_label", "route_label", "time_label", "poi_label", "is_noise", "contrast", "state_name"}
            n = len(row["spatial"])
            assert 20 <= n <= cfg["sequence_points"][1] and row["coords"].shape == (n, 2)
            assert len(row["temporal"]) == n and torch.isfinite(row["coords"]).all()
            assert row["spatial"].ge(2).all() and row["spatial"].lt(len(vocab)).all()
            assert row["temporal"].ge(0).all() and row["temporal"].lt(1440).all()
            for key in ("o_poi", "d_poi"):
                vector = row[key]
                assert vector.shape == (12,) and torch.isfinite(vector).all() and vector.ge(0).all()
                assert abs(float(vector.sum())-1) < 1e-5
            pair = (label["origin_node"], label["destination_node"])
            assert split_for(*pair) == split
            assert endpoint_splits.setdefault(pair, split) == split
            assert group_splits.setdefault(label["group_id"], split) == split
            assert cfg["speed_mps"][0]-1e-8 <= float(label["latent_speed_mps"]) <= cfg["speed_mps"][1]+1e-8
            assert float(label["detour"]) <= cfg["max_path_detour"]+1e-8
            paths[int(label["state_label"])].add(label["route_sha256"])
        assert match_check(records, truth[split], scene) == info["statistics"][split]["groups"]
        unique_paths[split] = {str(key): len(value) for key, value in paths.items()}
        bounds[split] = {name: ambiguity_bound(records, truth[split], keys) for name, keys in
                        {"time": ["temporal"], "POI": ["o_poi", "d_poi"],
                         "time_POI": ["temporal", "o_poi", "d_poi"], "GPS": ["coords"]}.items()}
        assert bounds[split]["time_POI"] <= .5 + 1e-12
        if scene == "J8":
            assert bounds[split]["GPS"] <= .5+1e-12
            assert bounds[split]["time"] <= .25+1e-12 and bounds[split]["POI"] <= .25+1e-12
        if not pilot:
            assert info["statistics"][split]["oov_ratio"] <= cfg["gates"]["formal_oov_max"]
            if split == "train":
                assert min(unique_paths[split].values()) >= cfg["gates"]["min_train_distinct_paths_per_class"]
    checked_paths = set()
    selection = load(home / "geometry_selection_audit_only.json")
    with gzip.open(home / "latent_paths_audit_only.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            path = __import__("json").loads(line)
            label = id_to_truth[path["traj_id"]]
            assert path["nodes"][0] == label["origin_node"] and path["nodes"][-1] == label["destination_node"]
            assert len(path["nodes"]) == len(set(path["nodes"]))
            assert all(env.graph.has_edge(a, b) for a, b in zip(path["nodes"][:-1], path["nodes"][1:]))
            corridor = selection["corridors"][int(label["corridor"])]
            own = {env.nodes[i] for i in corridor["gateway_pools"][int(label["route"]) ]}
            other = {env.nodes[i] for i in corridor["gateway_pools"][1-int(label["route"]) ]}
            assert own.intersection(path["nodes"]) and not other.intersection(path["nodes"])
            assert hashlib.sha256("|".join(path["road_ids"]).encode()).hexdigest() == label["route_sha256"]
            checked_paths.add(path["traj_id"])
    assert checked_paths == ids
    if not pilot:
        from generate import OUT
        pilot_home = OUT / "pilot" / home.parent.name / scene
        pilot_fingerprints = {r["latent_trip_sha256"] for split in data
                              for r in read_rows(pilot_home / f"{split}_truth_only.csv")}
        assert not pilot_fingerprints.intersection(r["latent_trip_sha256"] for rows in truth.values() for r in rows)
    for condition in ("clean", "stress"):
        paired = torch.load(home / f"{condition}_heldout_inputs_only.pt", map_location="cpu", weights_only=True)
        assert set(paired) == {"val", "test"}
        for split, records in paired.items():
            assert [row["traj_id"] for row in records] == [row["traj_id"] for row in data[split]]
            match_check(records, truth[split], scene)
    probes(home, data, truth)
    from report import figures
    figures(home, env)
    files = {str(path.relative_to(home)): digest(path) for path in sorted(home.rglob("*")) if path.is_file()}
    result = dict(passed=True, tier="pilot" if pilot else "formal", scenario=scene, environment=env.seed,
                  source_hashes=info["source_hashes"], dataset_sha256=info["dataset_sha256"],
                  structural_checks="directed roads, loops, matching, split OD/group separation, label redaction, validity, vocabulary, path variety",
                  statistics=info["statistics"], unique_paths_per_class=unique_paths,
                  exact_input_ambiguity_accuracy_bounds=bounds, checked_road_paths=len(checked_paths),
                  validation_probes_used_for_admission=False, test_performance_scored=False, files=files)
    write_json(home / "verified.json", result)
    print("VERIFIED", home, bounds["val"], flush=True)
