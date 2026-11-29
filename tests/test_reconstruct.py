import numpy as np

from hrh import reconstruct as rc


def _world(n=3000, d=40, e=60, k=20, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, k)) * np.linspace(3, 1, k)
    a = np.linalg.qr(rng.standard_normal((d, k)))[0]
    b = np.linalg.qr(rng.standard_normal((e, k)))[0]
    x = z @ a.T + noise * rng.standard_normal((n, d))
    y = z @ b.T + noise * rng.standard_normal((n, e))
    return x, y


def test_rotation_recovers_planted_geometry():
    x, y = _world()
    tr, te = slice(0, 2800), slice(2800, None)
    w = rc.rotation_map(x[tr] - x[tr].mean(0), y[tr] - y[tr].mean(0), 20)
    pred = (x[te] - x[tr].mean(0)) @ w
    assert rc.identify(pred, y[te] - y[tr].mean(0))["top1"] > 0.9


def test_shuffled_pairs_are_at_chance():
    x, y = _world(seed=1)
    perm = np.random.default_rng(2).permutation(2800)
    w = rc.rotation_map(x[:2800] - x[:2800].mean(0), (y[:2800] - y[:2800].mean(0))[perm], 20)
    assert rc.rank_score(x[2800:] @ w, y[2800:]) < 0.6


def test_fit_window_selects_and_predicts():
    x, y = _world(n=2200)
    val = rc.concept_split(np.arange(2000) // 10)
    r = rc.fit_window(x[:2000], y[:2000], x[2000:], val, k_grid=(5, 20, 40))
    yt = y[2000:] - y[:2000].mean(0)
    assert r["k"] == 20
    assert rc.identify(r["rotation"], yt)["top1"] > 0.8
    assert rc.identify(r["ridge"], yt)["top1"] > 0.8


def test_bin_time():
    t = np.arange(-200, 800, 4.0)
    x = np.broadcast_to(t, (2, 3, len(t)))
    b, c = rc.bin_time(x, t)
    assert b.shape == (2, 3, 80) and np.allclose(c[:2], [-95, -85])
    assert np.isclose(b[0, 0, 0], -96) and np.isclose(b[0, 0, 1], -86)
