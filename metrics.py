"""Evaluation-only labels/pairs; no training code imports truth from the dataset."""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def aligned(path, ids):
    source = rows(path)
    mapping = {row["traj_id"]: int(row["cluster"]) for row in source}
    if len(mapping) != len(source) or set(mapping) != set(ids):
        raise ValueError("Prediction IDs differ or are duplicated")
    return np.array([mapping[key] for key in ids], dtype=np.int64)


def make_panel(scene, truth_path, ids, j32_panel=None):
    if scene == "J32":
        p = dict(np.load(j32_panel, allow_pickle=False))
        np.testing.assert_array_equal(p["ids"], ids)
        p["K"] = np.array(32)
        return p
    source = rows(truth_path)
    mapping = {row["traj_id"]: row for row in source}
    if len(mapping) != len(source) or not set(ids).issubset(mapping):
        raise ValueError("Truth ID mismatch")
    records = [mapping[key] for key in ids]
    y = np.array([int(row["state_label"]) for row in records])
    if set(y) != set(range(8)):
        raise ValueError("Expected eight evaluation states")
    p = dict(ids=np.array(ids), truth=y, K=np.array(8))
    rng = np.random.default_rng(120732)
    same = []
    for k in range(8):
        ix = np.flatnonzero(y == k)
        choices = np.array([(a, b) for j, a in enumerate(ix) for b in ix[j+1:]])
        same.extend(choices[rng.choice(len(choices), 250, replace=False)].tolist())
    p["same"] = np.array(same, dtype=np.int64)
    if scene == "P8":
        groups = {}
        for i, row in enumerate(records):
            groups.setdefault(row["group_id"], []).append(i)
        if any(len(v) != 2 for v in groups.values()):
            raise ValueError("Incomplete P8 pairs")
        p["route"] = np.array(list(groups.values()), dtype=np.int64)
        for a, b in p["route"]:
            assert records[a]["route"] != records[b]["route"]
            assert records[a]["corridor"] == records[b]["corridor"]
        p["corridor"] = np.array([int(row["corridor"]) for row in records])
    return p


def measure(panel, prediction):
    y, p, k = panel["truth"], np.asarray(prediction, dtype=np.int64), int(panel["K"])
    if p.shape != y.shape or not ((p >= 0) & (p < k)).all():
        raise ValueError("Invalid cluster assignment")
    matrix = np.bincount(y*k+p, minlength=k*k).reshape(k, k)
    a, b = linear_sum_assignment(-matrix)
    mapping = np.empty(k, dtype=np.int64)
    mapping[b] = a
    counts = np.bincount(p, minlength=k)
    out = dict(NMI=float(normalized_mutual_info_score(y, p)), ARI=float(adjusted_rand_score(y, p)),
               UACC=float(np.mean(mapping[p] == y)), Purity=float(matrix.max(0).sum()/len(y)),
               active_clusters=int((counts > 0).sum()), max_cluster_ratio=float(counts.max()/len(y)), n=len(y))
    for key in ("route", "period", "context", "same"):
        if key in panel:
            a, b = panel[key].T
            out[key+"_split_count"] = int((p[a] != p[b]).sum())
            out[key+"_pair_count"] = len(a)
    if "corridor" in panel:
        for corridor in np.unique(panel["corridor"]):
            ix = panel["corridor"] == corridor
            out[f"corridor_{corridor}_ARI"] = float(adjusted_rand_score(y[ix], p[ix]))
    return out, matrix, mapping[p] == y



from itertools import combinations
def jpanel(path,ids):
    src=rows(path)
    d={r['traj_id']:r for r in src}
    assert len(d)==len(src)==len(ids)==8000 and set(d)==set(ids)
    records=[d[k] for k in ids]
    factors=('route','period','context')
    bits=[tuple(int(r[k]) for k in factors) for r in records]
    assert set(np.ravel(bits))=={0,1}
    corridor=np.array([int(r['corridor']) for r in records])
    y=8*corridor+np.asarray(bits)@np.array([4,2,1])
    assert np.all(np.bincount(y,minlength=32)==250) and y.max()==31
    lookup={(r['group_id'],*b):j for j,(r,b) in enumerate(zip(records,bits))}
    assert len(lookup)==8000
    p=dict(K=32,truth=y,ids=ids,corridor=corridor)
    for k,key in enumerate(factors):
        pairs=[]
        for j,b in enumerate(bits):
            if b[k]:continue
            flip=list(b)
            flip[k]=1
            ix=lookup[(records[j]['group_id'],*flip)]
            assert corridor[j]==corridor[ix]
            pairs.append((j,ix))
        assert len(pairs)==4000
        p[key]=np.array(pairs)
    rng=np.random.default_rng(120732)
    p['same']=np.vstack([np.asarray(list(combinations(np.flatnonzero(y==k),2)))[
        rng.choice(31125,63 if k<16 else 62,replace=False)] for k in range(32)])
    return p
