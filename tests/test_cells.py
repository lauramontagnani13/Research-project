import numpy as np
from cellsdir import CellsDirichlet, choose_M, RegionConformal
from cellsdir.synthetic import toy2d, batches


def test_counts_and_alpha():
    rng = np.random.default_rng(0)
    Ze, _, _ = toy2d(5000, rng)
    mdl = CellsDirichlet(2).fit_centres(Ze, 20)
    Zc, yc, _ = toy2d(4000, rng)
    mdl.count_stream(batches(Zc, yc))
    assert mdl.counts.sum() == 4000
    out = mdl.predict(Zc[:10])
    assert np.allclose(out["alpha"], 1 + mdl.counts[out["cell"]])


def test_far_away_is_prior():
    rng = np.random.default_rng(1)
    Ze, _, _ = toy2d(5000, rng); Zc, yc, _ = toy2d(5000, rng)
    mdl = CellsDirichlet(2).fit_centres(Ze, 30).count_stream(batches(Zc, yc))
    out = mdl.predict(np.array([[10.0, 10.0]]))
    assert out["far"][0] and np.allclose(out["alpha"][0], 1.0)


def test_variance_ratio_close_to_one():
    """Spread of the cell mean across fresh counting sets ~ the Dirichlet sd (Props. 1-2)."""
    rng = np.random.default_rng(2)
    Ze, _, _ = toy2d(20000, rng)
    mdl0 = CellsDirichlet(2).fit_centres(Ze, 50)
    zq = np.array([[0.3, 0.4], [0.7, 0.6]])
    means, sds = [], []
    for _ in range(200):
        mdl = CellsDirichlet(2); mdl.centres = mdl0.centres; mdl.counts = np.zeros((50, 2), int)
        mdl._rsum = np.zeros(50); mdl._dist_sample = []
        Zc, yc, _ = toy2d(20000, rng); mdl.count_stream(batches(Zc, yc))
        o = mdl.predict(zq); means.append(o["mean"][:, 1])
        sds.append(np.sqrt(o["mean"][:, 1] * (1 - o["mean"][:, 1]) / (o["alpha"].sum(1) + 1)))
    ratio = np.std(means, 0) / np.mean(sds, 0)
    assert np.all((ratio > 0.8) & (ratio < 1.2)), ratio


def test_conformal_marginal():
    rng = np.random.default_rng(3)
    Ze, _, _ = toy2d(20000, rng); Zc, yc, _ = toy2d(20000, rng)
    mdl = CellsDirichlet(2).fit_centres(Ze, 100).count_stream(batches(Zc, yc))
    cf = RegionConformal(a=0.1, n_regions=5).fit_regions(mdl.centres)
    Zk, yk, _ = toy2d(3000, rng); cf.calibrate(mdl.predict(Zk), yk)
    Zt, yt, _ = toy2d(20000, rng); S = cf.sets(mdl.predict(Zt))
    assert abs(S[np.arange(len(yt)), yt].mean() - 0.9) < 0.03


def test_choose_M_runs():
    rng = np.random.default_rng(4)
    Ze, _, _ = toy2d(10000, rng); Zc, yc, _ = toy2d(10000, rng)
    M, ll = choose_M(Ze, lambda: batches(Zc, yc), [10, 40, 160], 2)
    assert M in (20, 80, 320)


def test_sqrt_rule_M():
    from cellsdir import sqrt_rule_M
    import pytest
    assert sqrt_rule_M(10000, 1.0) == 100
    assert sqrt_rule_M(2000, 0.5) == 22
    assert sqrt_rule_M(128000, 2.0) == 716
    assert sqrt_rule_M(1, 0.5) == 2
    with pytest.raises(ValueError):
        sqrt_rule_M(100, 0.0)
