"""Offline CPU integration test. Does not read any study data."""
from pathlib import Path
import tempfile
from pipeline import Inputs, configure, fit_encoder, fit_head, predict, select, np, t
import metrics
from sklearn.metrics import silhouette_score
from wuhan import daily, public_space


def check_public():
    rng = np.random.default_rng(7)
    train = rng.normal(size=(140, 72))
    test = rng.normal(size=(117, 72))
    x = public_space(train, test)
    labels = rng.integers(0,8,(5,len(x)))
    labels[1] = np.arange(len(x)) % 7
    labels[1,0] = 7
    for row, y in zip(daily(x, labels),labels,strict=True):
        np.testing.assert_allclose(row["Sil"],silhouette_score(x,y),atol=1e-12)
    print("Public space OK: daily silhouettes agree with scikit-learn")


def run(scene, clusters, directory):
    configure(42, "cpu", directory)
    rng = np.random.default_rng(101)
    rows = []
    for i in range(272):
        n = 12 + i % 3
        rows.append(dict(traj_id=f"demo-{i}", spatial=t.arange(n)+3+i%7,
                         coords=rng.normal(size=(n,2))*.01 + [30.6,114.3],
                         temporal=(i*53+np.arange(n))%1440,
                         o_poi=rng.dirichlet(np.ones(12)), d_poi=rng.dirichlet(np.ones(12))))
    rows = select(rows,None,len(rows))
    data = Inputs(rows,256,list(range(24)))
    ck = fit_encoder(data,scene,clusters,smoke=True)
    reference = fit_head(ck,scene,clusters)
    ids, predicted = predict(rows[256:])
    np.testing.assert_array_equal(ids,data.ids["val"])
    np.testing.assert_array_equal(predicted,reference)
    y = np.arange(clusters).repeat(3)
    m = metrics.measure(dict(truth=y,K=clusters),(y+1)%clusters)[0]
    assert m["ARI"] == m["UACC"] == 1
    print(scene, "OK: pretrain + joint update, exchange, head, replay and label permutation")


if __name__ == "__main__":
    check_public()
    for scene, clusters in [("C8",8),("J32",32)]:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            run(scene,clusters,Path(folder))
