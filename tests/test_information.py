import math
import numpy as np
import pytest

from slam import graph_metrics as gm
from slam import information as inf
from slam.geometry import between, wrap_angle
from slam.pose_graph import PoseGraph

ODOM = (100.0, 100.0, 400.0)
LOOP = (2500.0, 2500.0, 10000.0)


def path(n):
    return [(i, i + 1) for i in range(n - 1)]


def complete(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def random_info(rng):
    """diag(w_p, w_p, w_theta) with random weights, the paper's noise model."""
    wp, wt = rng.uniform(1, 500, 2)
    return (wp, wp, wt)


def random_graph(rng, n, extra, size=10.0):
    """Connected random pose graph: a random tree plus `extra` random edges, random poses, random weights."""
    g = PoseGraph()
    for _ in range(n):
        g.add_node([rng.uniform(0, size), rng.uniform(0, size), rng.uniform(-np.pi, np.pi)])
    for j in range(1, n):
        i = int(rng.integers(0, j))
        g.add_edge(i, j, np.zeros(3), random_info(rng))
    for _ in range(extra):
        i, j = rng.choice(n, 2, replace=False)
        g.add_edge(i, j, np.zeros(3), random_info(rng))
    return g


def scaled(poses, s):
    out = np.array(poses, dtype=float)
    out[:, :2] *= s
    return out


# ---------- Jacobians ----------
def test_edge_jacobians_match_finite_differences():
    rng = np.random.default_rng(0)
    eps = 1e-6
    for _ in range(20):
        xi = np.array([*rng.uniform(-5, 5, 2), rng.uniform(-np.pi, np.pi)])
        xj = np.array([*rng.uniform(-5, 5, 2), rng.uniform(-np.pi, np.pi)])
        A, B = inf.edge_jacobians(xi, xj)
        for J, which in ((A, 0), (B, 1)):
            num = np.zeros((3, 3))
            for k in range(3):
                d = np.zeros(3)
                d[k] = eps
                plus = between(xi + d, xj) if which == 0 else between(xi, xj + d)
                minus = between(xi - d, xj) if which == 0 else between(xi, xj - d)
                diff = plus - minus
                diff[2] = wrap_angle(diff[2])
                num[:, k] = diff / (2 * eps)
            assert np.allclose(J, num, atol=1e-6)


def test_fisher_information_matches_stacked_numeric_jacobian():
    rng = np.random.default_rng(1)
    g = random_graph(rng, 6, 4)
    poses = g.poses()
    eps = 1e-6
    rows = []
    for e in g.edges:
        Je = np.zeros((3, 3 * len(poses)))
        for k in range(3 * len(poses)):
            d = np.zeros(3 * len(poses))
            d[k] = eps
            hp = between(*(poses + d.reshape(-1, 3))[[e.i, e.j]])
            hm = between(*(poses - d.reshape(-1, 3))[[e.i, e.j]])
            diff = hp - hm
            diff[2] = wrap_angle(diff[2])
            Je[:, k] = diff / (2 * eps)
        rows.append((Je, e.info))
    full = sum(J.T @ om @ J for J, om in rows)
    expected = full[3:, 3:]                                        # anchor 0 removed
    assert np.allclose(inf.fisher_information(g, poses), expected, rtol=1e-6, atol=1e-4)


@pytest.mark.parametrize("anchor", [0, 3, 6])
def test_adding_edges_in_place_matches_building_from_scratch(anchor):
    rng = np.random.default_rng(7)
    g = random_graph(rng, 7, 5)
    poses, pairs, infos = g.poses(), g.pairs(), [e.info for e in g.edges]
    H = np.zeros((18, 18))
    L = np.zeros((6, 6))
    for (i, j), om in zip(pairs, infos):
        inf.add_edge_information(H, poses, i, j, om, anchor)
        inf.add_edge_laplacian(L, i, j, om[0, 0], anchor)
    assert np.allclose(H, inf.information_matrix(poses, pairs, infos, anchor))
    assert np.allclose(L, inf.reduced_laplacian(7, pairs, [om[0, 0] for om in infos], anchor))


# ---------- Matrix-Tree theorem ----------
@pytest.mark.parametrize("n,edges,expected", [
    (5, path(5), 1),                                      # odometry only: one spanning tree
    (4, path(4) + [(0, 3)], 4),                           # 4-cycle
    (5, complete(5), 125),                                # Cayley: n^(n-2)
])
def test_unweighted_tree_counts(n, edges, expected):
    ones = [1.0] * len(edges)
    assert np.array_equal(inf.weighted_laplacian(n, edges, ones), gm.laplacian(n, edges))
    assert math.exp(inf.log_tree_count(n, edges, ones)) == pytest.approx(expected)
    for anchor in range(n):                               # any anchor gives the same count
        assert math.exp(inf.log_tree_count(n, edges, ones, anchor)) == pytest.approx(expected)


def test_weighted_tree_count_triangle():
    a, b, c = 2.0, 3.0, 7.0                               # three spanning trees, each = product of its 2 weights
    assert math.exp(inf.log_tree_count(3, [(0, 1), (1, 2), (0, 2)], [a, b, c])) == pytest.approx(a * b + b * c + a * c)


def test_disconnected_graph_has_no_spanning_tree():
    assert inf.log_tree_count(4, [(0, 1), (2, 3)], [1.0, 1.0]) == -math.inf


def test_edge_weights_need_paper_noise_model():
    assert inf.edge_weights(np.diag(ODOM)) == (100.0, 400.0)
    with pytest.raises(ValueError):
        inf.edge_weights(np.diag([100.0, 50.0, 400.0]))
    bad = np.diag(ODOM)
    bad[0, 2] = bad[2, 0] = 1.0
    with pytest.raises(ValueError):
        inf.edge_weights(bad)


# ---------- the paper's bound ----------
def test_odometry_path_has_no_gap():
    """A tree (odometry only): log det I equals ell exactly, whatever the poses."""
    rng = np.random.default_rng(2)
    g = PoseGraph()
    for _ in range(12):
        g.add_node([*rng.uniform(0, 10, 2), rng.uniform(-np.pi, np.pi)])
    for i, j in path(12):
        g.add_edge(i, j, np.zeros(3), ODOM)
    ell = inf.tree_bound(g)
    assert ell == pytest.approx(11 * (2 * math.log(100) + math.log(400)))
    assert inf.logdet_information(g, g.poses()) == pytest.approx(ell, abs=1e-8)


def test_bound_holds_on_random_graphs():
    rng = np.random.default_rng(3)
    for _ in range(60):
        g = random_graph(rng, int(rng.integers(3, 25)), int(rng.integers(0, 30)))
        logdet = inf.logdet_information(g, g.poses())
        assert inf.tree_bound(g) <= logdet + 1e-9 * max(1.0, abs(logdet))


def test_logdet_approaches_bound_as_positions_shrink():
    rng = np.random.default_rng(4)
    g = random_graph(rng, 15, 12)
    ell = inf.tree_bound(g)
    gaps = [inf.logdet_information(g, scaled(g.poses(), s)) - ell for s in (1.0, 0.1, 0.01, 0.001)]
    msg = f"gaps at scale 1, 0.1, 0.01, 0.001: {gaps}"
    assert all(gap >= -1e-9 for gap in gaps), msg           # the bound holds at every scale
    assert gaps[0] > gaps[1] > gaps[2] > gaps[3], msg
    assert gaps[0] > 0.1, msg                               # real poses: a visible gap
    assert gaps[3] < 1e-5 * gaps[0], msg                    # positions near 0: log det I -> ell
    assert gaps[3] / gaps[2] == pytest.approx(0.01, rel=0.02), msg   # small scales: the gap shrinks like scale^2


def test_gap_does_not_depend_on_where_the_graph_sits():
    """Moving or turning every pose together changes nothing: only relative geometry matters."""
    rng = np.random.default_rng(5)
    g = random_graph(rng, 10, 8)
    poses = g.poses()
    a = 0.7
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    moved = poses.copy()
    moved[:, :2] = poses[:, :2] @ R.T + np.array([3.0, -2.0])
    moved[:, 2] = wrap_angle(poses[:, 2] + a)
    assert inf.logdet_information(g, moved) == pytest.approx(inf.logdet_information(g, poses), abs=1e-8)


# ---------- effective resistance and the determinant lemma ----------
def test_determinant_lemma():
    rng = np.random.default_rng(6)
    for _ in range(20):
        g = random_graph(rng, int(rng.integers(3, 20)), int(rng.integers(0, 15)))
        n, edges = len(g.nodes), g.pairs()
        weights = inf.graph_weights(g, "p")
        i, j = (int(v) for v in rng.choice(n, 2, replace=False))
        w = float(rng.uniform(1, 3000))
        r = inf.effective_resistance(n, edges, weights, i, j)
        before = inf.log_tree_count(n, edges, weights)
        after = inf.log_tree_count(n, edges + [(i, j)], weights + [w])
        assert after - before == pytest.approx(math.log1p(w * r), rel=1e-9, abs=1e-9)


def test_effective_resistance_basics():
    # resistors in series along a path: R = sum of 1/w
    assert inf.effective_resistance(4, path(4), [100.0, 100.0, 100.0], 0, 3) == pytest.approx(0.03)
    assert inf.effective_resistance(4, path(4), [100.0, 100.0, 100.0], 1, 3, anchor=2) == pytest.approx(0.02)
    # two paths in parallel on a 4-cycle (unit weights): 1 and 3 ohms -> 3/4
    assert inf.effective_resistance(4, path(4) + [(0, 3)], [1.0] * 4, 0, 1) == pytest.approx(0.75)
    Linv = np.linalg.inv(inf.reduced_laplacian(4, path(4), [1.0] * 3))
    assert np.allclose(inf.resistances_from_inverse(Linv, [(0, 3), (1, 2)]), [3.0, 1.0])


@pytest.mark.parametrize("anchor", [0, 4])
def test_many_resistances_at_once(anchor):
    rng = np.random.default_rng(8)
    g = random_graph(rng, 9, 6)
    n, edges, w = 9, g.pairs(), inf.graph_weights(g, "theta")
    Linv = np.linalg.inv(inf.reduced_laplacian(n, edges, w, anchor))
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    one_by_one = [inf.effective_resistance(n, edges, w, i, j, anchor) for i, j in pairs]
    assert np.allclose(inf.resistances_from_inverse(Linv, pairs, anchor), one_by_one)
