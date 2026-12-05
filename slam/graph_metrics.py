"""Discrete math on the pose graph: connectivity, independent loops, spanning trees.

`edges` is a list of (i, j) pairs over nodes 0..n-1. Repeated pairs count as
parallel edges (a multigraph), which the Matrix-Tree theorem handles fine.
"""
import math
from fractions import Fraction
import numpy as np


def laplacian(n, edges):
    """Graph Laplacian L = D - A (degrees on the diagonal, -1 per edge off the diagonal)."""
    L = np.zeros((n, n))
    for i, j in edges:
        if i == j:
            continue
        L[i, i] += 1
        L[j, j] += 1
        L[i, j] -= 1
        L[j, i] -= 1
    return L


def components(n, edges):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in edges:
        parent[find(i)] = find(j)
    return len({find(a) for a in range(n)})


def is_connected(n, edges):
    return n <= 1 or components(n, edges) == 1


def independent_loops(n, edges):
    """Cyclomatic number m - n + c: how many independent cycles (loop closures that add new information)."""
    return len(edges) - n + components(n, edges) if n else 0


def spanning_tree_log10(n, edges):
    """log10 of the number of spanning trees, via Kirchhoff's Matrix-Tree theorem.

    Delete node 0's row and column (the same as pinning pose 0 in SLAM) and take
    the determinant. Logs are used because the count gets astronomically large.
    """
    if n <= 1:
        return 0.0
    if not is_connected(n, edges):
        return -math.inf
    with np.errstate(all="ignore"):   # Apple's Accelerate BLAS emits spurious warnings here
        sign, logdet = np.linalg.slogdet(laplacian(n, edges)[1:, 1:])
    return logdet / math.log(10) if sign > 0 and np.isfinite(logdet) else -math.inf


def spanning_tree_count(n, edges):
    """Exact count for small graphs (exact rational elimination). Use spanning_tree_log10 for big ones."""
    if n <= 1:
        return 1
    L = laplacian(n, edges)[1:, 1:]
    M = [[Fraction(int(v)) for v in row] for row in L]
    size, det = len(M), Fraction(1)
    for c in range(size):
        p = next((r for r in range(c, size) if M[r][c] != 0), None)
        if p is None:
            return 0
        if p != c:
            M[c], M[p] = M[p], M[c]
            det = -det
        det *= M[c][c]
        for r in range(c + 1, size):
            f = M[r][c] / M[c][c]
            if f:
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return int(det)


def format_tree_count(log10_count):
    if log10_count == -math.inf:
        return "0 (graph not connected)"
    if log10_count < 15:
        return f"{round(10 ** log10_count):,}"
    exp = math.floor(log10_count)
    return f"{10 ** (log10_count - exp):.2f} x 10^{exp}"
