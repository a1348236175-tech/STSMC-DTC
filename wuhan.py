"""Daily public-space evaluation given authorized, row-aligned observations."""
import numpy as np
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score
from silhouette import all_scores
from summary import DAYS, SEEDS, summarize


def public_space(train, test):
    normalized = []
    for data in (train, test):
        if data.ndim != 2 or data.shape[1] != 72 or not np.isfinite(data).all():
            raise ValueError("Expected 72 finite raw columns")
    for start in (0,24,48):
        tr = train[:,start:start+24].astype(float)
        center = tr.mean(0)
        radius = np.linalg.norm(tr-center)/np.sqrt(len(tr))
        if not radius > 0:
            raise ValueError("Degenerate training block")
        normalized.append((test[:,start:start+24]-center)/radius)
    return np.column_stack(normalized)


def daily(x, labels):
    if labels.shape != (len(SEEDS), len(x)) or labels.dtype.kind not in "iu":
        raise ValueError("Predictions must be a 5 x n integer matrix")
    if labels.min() < 0 or labels.max() >= 8 or any(not 1<len(np.unique(y))<len(y) for y in labels):
        raise ValueError("Invalid daily partition")
    sil = all_scores(x,dict(zip(SEEDS,labels)))
    for i, (seed, y) in enumerate(zip(SEEDS,labels)):
        yield dict(seed=seed, n=len(x), Sil=sil[seed], CH=calinski_harabasz_score(x,y),
                   DB=davies_bouldin_score(x,y), stability=np.mean([
                       adjusted_rand_score(y,other) for j,other in enumerate(labels) if i!=j]))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Private NPZ with train, test, day, labels, seeds, id, label_id")
    args = parser.parse_args()
    with np.load(args.input,allow_pickle=False) as packet:
        np.testing.assert_array_equal(packet["seeds"], SEEDS)
        np.testing.assert_array_equal(packet["id"],packet["label_id"])
        x = public_space(packet["train"],packet["test"])
        day, labels = packet["day"],packet["labels"]
        if day.shape != (len(x),) or labels.shape!=(5,len(x)) or packet["id"].shape!=(len(x),):
            raise ValueError("Unaligned daily inputs")
        if len(np.unique(packet["id"])) != len(x) or len(x)!=104939:
            raise ValueError("Invalid cohort")
    rows = []
    for date, expected in zip(DAYS,[25218,25673,27946,26102]):
        mask = day==date
        if mask.sum()!=expected:
            raise ValueError("Unexpected daily count")
        rows.extend(dict(scene="Wuhan",condition=date,**r) for r in daily(x[mask],labels[:,mask]))
    summarize("Wuhan",rows)
