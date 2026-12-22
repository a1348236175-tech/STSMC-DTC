import numpy as np


def all_scores(x, partitions):
    # One distance block shared by all partitions, including variable-K density fits.
    from scipy.spatial.distance import cdist
    blocks = {}
    for key, y in partitions.items():
        ids, inv = np.unique(y, return_inverse=True)
        if len(ids)>1:
            blocks[key] = np.eye(len(ids))[inv]
    enc = np.column_stack(list(blocks.values()))
    counts = enc.sum(0)
    sums = dict.fromkeys(blocks, 0.)
    for ix in np.array_split(np.arange(len(x)), 96):
        avg = (cdist(x[ix],x) @ enc)/np.maximum(counts-enc[ix],1)
        start = 0
        for key, block in blocks.items():
            end = start+block.shape[1]
            own = block[ix].astype(bool)
            sub = avg[:,start:end]
            a = sub[own]
            sub[own] = np.inf
            b = sub.min(1)
            s = (b-a)/np.maximum(np.maximum(a,b),1e-15)
            s[(counts[start:end] @ block[ix].T)==1] = 0
            sums[key] += float(s.sum())
            start = end
    return {k:v/len(x) for k,v in sums.items()}
