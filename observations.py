import numpy as np
Q=np.linspace(0,1,12)
FIELDS={"Route only":("coords",),"Time only":("temporal",),"POI only":("o_poi","d_poi")}
def features(modality, item):
    if modality == "Route only":
        xy = np.asarray(item["coords"], dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
            raise ValueError("Invalid route")
        steps = np.linalg.norm(np.diff(xy, axis=0) * [1., np.cos(np.deg2rad(30.6))], axis=1)
        keep = np.r_[True, steps > 0]
        pos = np.r_[0., np.cumsum(steps)][keep]
        vec = np.column_stack([np.interp(Q * pos[-1], pos, col[keep]) for col in xy.T])
    elif modality == "Time only":
        t = np.asarray(item["temporal"], dtype=np.float64)
        if t.ndim != 1 or not len(t) or not (np.isfinite(t) & (t >= 0) & (t < 1440)).all():
            raise ValueError("Invalid minute bins")
        angle = np.interp(Q * (len(t) - 1), np.arange(len(t)), np.unwrap(t * (2 * np.pi / 1440)))
        vec = np.column_stack([np.sin(angle), np.cos(angle)])
    elif modality == "POI only":
        od = np.stack([np.asarray(item[k]) for k in FIELDS[modality]])
        if od.shape != (2, 12) or not np.isfinite(od).all() or (od < 0).any() or not np.allclose(od.sum(axis=1), 1, atol=1e-5):
            raise ValueError("Invalid endpoint POI distribution")
        vec = od
    else:
        raise ValueError(modality)
    return vec.ravel().astype(np.float64)

def matrix(modality, samples):
    return np.stack([features(modality, {k: item[k] for k in FIELDS[modality]}) for item in samples])
def transform(raw, xy, z, scale):
    def norm(x, name):
        return (x-scale[name+'_mu'])/scale[name+'_radius']
    gain = float(scale['gain'])
    alpha = np.linspace(0,1,12)[None,:,None]
    delta = xy-((1-alpha)*xy[:,0:1]+alpha*xy[:,-1:])
    x = np.column_stack((raw[:,24:], np.sqrt(gain)*norm(xy.reshape(len(xy),-1),'road'),
                         np.sqrt(.5*gain)*norm(z,'encoder'),
                         np.sqrt(.5*gain)*norm(delta[:,1:-1].reshape(len(xy),-1),'shape')))
    assert x.shape == (len(z),348) and np.isfinite(x).all()
    return x.astype('float32')
