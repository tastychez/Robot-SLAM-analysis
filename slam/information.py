"""How certain can the map be? Fisher information of the pose graph and its spanning trees.

This follows Khosoussi, Huang, Dissanayake, "Tree-Connectivity: Evaluating the Graphical
Structure of SLAM" (ICRA 2016). Every edge has noise diag(sigma_p^2, sigma_p^2, sigma_theta^2),
so its information matrix is diag(w_p, w_p, w_theta). Two weighted graphs come out of that:
the same edges weighted by w_p, and the same edges weighted by w_theta.

- tree connectivity tau(G) = log det of the weighted Laplacian with the anchor's row and column
  removed. By the weighted Matrix-Tree theorem it is the log of the weighted number of spanning
  trees (each tree counts as the product of its edge weights). Natural log everywhere.
- the bound ell = 2 tau_p + tau_theta. The paper proves log det I >= ell for any poses, and that
  log det I gets close to ell when position noise is large next to heading noise or the poses
  are close together.

Pose and edge conventions are the ones in slam/pose_graph.py: edge i -> j measures
between(x_i, x_j) = [R_i^T (t_j - t_i), theta_j - theta_i]. The anchor node is pinned, so its
3 rows and columns are removed (the same as deleting its row and column of the Laplacian).
"""
import math
import numpy as np

from . import graph_metrics as gm


# ---------- edge weights ----------
def edge_weights(info):
    """(w_p, w_theta) of one edge. Checks the info matrix is diag(w_p, w_p, w_theta), the paper's noise model."""
    info = np.asarray(info, dtype=float)
    if info.shape != (3, 3):
        raise ValueError(f"info must be 3x3, got {info.shape}")
    if np.any(info - np.diag(np.diag(info)) != 0):
        raise ValueError("info must be diagonal (no cross terms) for the tree-connectivity bound")
    if info[0, 0] != info[1, 1]:
        raise ValueError("info must give x and y the same weight (w_p)")
    return float(info[0, 0]), float(info[2, 2])


# ---------- Fisher information ----------
def edge_jacobians(xi, xj):
    """Jacobians of h = between(x_i, x_j) with respect to x_i and x_j (two 3x3 matrices)."""
    ti, tj = np.asarray(xi[:2], dtype=float), np.asarray(xj[:2], dtype=float)
    c, s = math.cos(xi[2]), math.sin(xi[2])
    Rt = np.array([[c, s], [-s, c]])              # R_i^T
    dRt = np.array([[-s, c], [-c, -s]])           # d(R_i^T) / d(theta_i)
    A = np.zeros((3, 3))
    A[:2, :2] = -Rt
    A[:2, 2] = dRt @ (tj - ti)
    A[2, 2] = -1.0
    B = np.zeros((3, 3))
    B[:2, :2] = Rt
    B[2, 2] = 1.0
    return A, B


def true_poses(graph):
    """K x 3 true poses of the graph's nodes (falls back to the current poses if any node has no truth)."""
    if all(n.true_pose is not None for n in graph.nodes):
        return np.array([n.true_pose for n in graph.nodes], dtype=float)
    return graph.poses()


def information_matrix(poses, edges, infos, anchor=0):
    """Fisher information sum_e J_e^T Omega_e J_e for K poses, with the anchor's 3 rows and columns removed.

    poses: K x 3. edges: list of (i, j). infos: one 3x3 info matrix per edge.
    Variables are ordered x0, y0, theta0, x1, ... (anchor removed).
    """
    poses = np.asarray(poses, dtype=float)
    k = len(poses)
    full = np.zeros((3 * k, 3 * k))
    for (i, j), om in zip(edges, infos):
        A, B = edge_jacobians(poses[i], poses[j])
        om = np.asarray(om, dtype=float)
        si, sj = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
        full[si, si] += A.T @ om @ A
        full[si, sj] += A.T @ om @ B
        full[sj, si] += B.T @ om @ A
        full[sj, sj] += B.T @ om @ B
    keep = np.ones(3 * k, dtype=bool)
    keep[3 * anchor:3 * anchor + 3] = False
    return full[np.ix_(keep, keep)]


def _reduced_start(k, anchor, size):
    """Where node k's entries start in a matrix with the anchor removed (None for the anchor)."""
    if k == anchor:
        return None
    return (k - (k > anchor)) * size


def add_edge_information(H, poses, i, j, info, anchor=0):
    """Add one edge's J^T Omega J to an anchored information matrix H in place (fast way to grow a graph)."""
    A, B = edge_jacobians(poses[i], poses[j])
    om = np.asarray(info, dtype=float)
    blocks = [(_reduced_start(i, anchor, 3), A), (_reduced_start(j, anchor, 3), B)]
    for a, Ja in blocks:
        for b, Jb in blocks:
            if a is not None and b is not None:
                H[a:a + 3, b:b + 3] += Ja.T @ om @ Jb


def add_edge_laplacian(L, i, j, w, anchor=0):
    """Add one edge of weight w to a reduced weighted Laplacian L in place."""
    a, b = _reduced_start(i, anchor, 1), _reduced_start(j, anchor, 1)
    if a is not None:
        L[a, a] += w
    if b is not None:
        L[b, b] += w
    if a is not None and b is not None:
        L[a, b] -= w
        L[b, a] -= w


def fisher_information(graph, poses=None, anchor=0):
    """Fisher information of the anchored pose graph, evaluated at `poses` (default: the true poses)."""
    poses = true_poses(graph) if poses is None else poses
    return information_matrix(poses, graph.pairs(), [e.info for e in graph.edges], anchor)


def safe_logdet(M):
    """Natural log of det(M) for a symmetric positive definite M. -inf if M is singular."""
    if M.size == 0:
        return 0.0
    with np.errstate(all="ignore"):   # Apple's Accelerate BLAS emits spurious warnings here
        sign, logdet = np.linalg.slogdet(M)
    return float(logdet) if sign > 0 and np.isfinite(logdet) else -math.inf


def logdet_information(graph, poses=None, anchor=0):
    """log det of the anchored Fisher information (bigger = more certain map). Natural log."""
    return safe_logdet(fisher_information(graph, poses, anchor))


# ---------- weighted graphs and spanning trees ----------
def weighted_laplacian(n, edges, weights):
    """Weighted Laplacian: weighted degree on the diagonal, -w for each edge off the diagonal."""
    L = np.zeros((n, n))
    for (i, j), w in zip(edges, weights):
        if i == j:
            continue
        L[i, i] += w
        L[j, j] += w
        L[i, j] -= w
        L[j, i] -= w
    return L


def reduced_laplacian(n, edges, weights, anchor=0):
    """Weighted Laplacian with the anchor's row and column removed."""
    keep = np.arange(n) != anchor
    return weighted_laplacian(n, edges, weights)[np.ix_(keep, keep)]


def log_tree_count(n, edges, weights, anchor=0):
    """Natural log of the weighted number of spanning trees (weighted Matrix-Tree theorem)."""
    if n > 1 and not gm.is_connected(n, edges):
        return -math.inf
    return safe_logdet(reduced_laplacian(n, edges, weights, anchor))


def graph_weights(graph, kind):
    """One weight per edge: w_p (kind "p") or w_theta (kind "theta")."""
    col = {"p": 0, "theta": 1}[kind]
    return [edge_weights(e.info)[col] for e in graph.edges]


def tree_connectivity(graph, kind="p", anchor=0):
    """tau_w(G): log of the weighted spanning tree count, with weights w_p (kind "p") or w_theta ("theta")."""
    return log_tree_count(len(graph.nodes), graph.pairs(), graph_weights(graph, kind), anchor)


def tree_bound(graph, anchor=0):
    """ell = 2 tau_p + tau_theta, the paper's lower bound on log det I (their eq. 19)."""
    return 2 * tree_connectivity(graph, "p", anchor) + tree_connectivity(graph, "theta", anchor)


def relative_error(logdet, ell):
    """RE_w = |log det I - ell| / |log det I| (the paper's eq. 26)."""
    return abs(logdet - ell) / abs(logdet)


# ---------- effective resistance ----------
def incidence_vector(n, i, j, anchor=0):
    """e_i - e_j with the anchor's entry removed (length n - 1)."""
    b = np.zeros(n)
    b[i] += 1.0
    b[j] -= 1.0
    return np.delete(b, anchor)


def effective_resistance(n, edges, weights, i, j, anchor=0):
    """Effective resistance between nodes i and j when edge e has conductance weights[e].

    It is b^T L^-1 b with L the reduced weighted Laplacian and b the reduced incidence vector.
    Adding an edge (i, j) of weight w multiplies the weighted tree count by (1 + w * R_eff(i, j))
    (matrix determinant lemma), so log(1 + w * R_eff) is exactly how much tau grows.
    """
    L = reduced_laplacian(n, edges, weights, anchor)
    b = incidence_vector(n, i, j, anchor)
    return float(b @ np.linalg.solve(L, b))


def resistances_from_inverse(Linv, pairs, anchor=0):
    """Effective resistance of many node pairs at once, given the inverse reduced Laplacian."""
    n = Linv.shape[0] + 1
    keep = np.arange(n) != anchor
    full = np.zeros((n, n))                       # the anchor's row and column stay 0
    full[np.ix_(keep, keep)] = Linv
    ii, jj = np.asarray(pairs, dtype=int).reshape(-1, 2).T
    return full[ii, ii] + full[jj, jj] - 2 * full[ii, jj]
