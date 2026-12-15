"""Spanning trees vs uncertainty: does counting spanning trees tell us how certain the map can be?

Reproduces the main result of Khosoussi, Huang, Dissanayake, "Tree-Connectivity: Evaluating the
Graphical Structure of SLAM" (ICRA 2016) in our simulator, then asks which loop closures help most.

Run from the repo root (no window opens):
    MPLBACKEND=Agg .venv/bin/python experiments/trees_vs_uncertainty.py

Everything goes to results/trees_vs_uncertainty/: PNG figures, one CSV per table and numbers.json
with every key number. Seeds are fixed, so a rerun gives the same files.

A. One 2-lap autopilot run on the standard loop. Start from the odometry path and add the loop
   closures in the order the robot found them. Track log det I, the spanning tree bound ell and
   the gap at every step.
B. Many graphs: the standard loop with 2, 3 and 4 laps plus random routes inside the room, and
   random subsets of each run's loop closures of every size.
C. Which loop closure helps most. Candidates are every pair of poses truly within oracle_max_dist
   and at least loop_min_gap apart. Greedy (most spanning tree gain) vs time order vs random.

The Fisher information is evaluated at the true poses, like the paper did with ground truth.
The simulator seed only changes sensor noise, so it does not change the true path (checked below).
"""
import csv
import glob
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np                                    # noqa: E402
import matplotlib                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

from slam import graph_metrics as gm                  # noqa: E402
from slam import information as inf                   # noqa: E402
from slam.config import SimConfig                     # noqa: E402
from slam.controllers import WaypointController       # noqa: E402
from slam.sim import Simulation                       # noqa: E402

OUT = os.path.join(ROOT, "results", "trees_vs_uncertainty")
SEED = 0                       # simulator seed for every run (it only changes the noise)
NOISE_SEEDS = [0, 1, 2, 3, 4]  # used once, to show the seed does not move the true path
LAPS_A = 2
LAPS_STANDARD = [2, 3, 4]      # B: the standard loop around the room
LAPS_C = [3, 4]                # C: the standard runs used (plus the random routes)
LAPS_THEORY = 3                # C1: the odometry path the theory panel is drawn on
ROUTE_SEEDS = list(range(1, 11))
ROUTE_WAYPOINTS = (6, 10)      # random routes: this many waypoints (inclusive)
ROUTE_LAPS = (1, 2)            # and this many laps (inclusive)
ROUTE_BOX = ((1.5, 8.5), (1.5, 4.5))   # convex area clear of the corner shapes
MIN_CANDIDATES = 3             # drop a random route with fewer loop candidates than this
SUBSETS_PER_SIZE = 4           # B: random loop-closure subsets drawn for each subset size
RANDOM_ORDERS = 50             # C: random orders of the candidates
SUBSET_SEED = 2026             # random stream for B and C (separate from the simulator)
SECONDS_PER_LAP = 400.0        # safety cap on simulated time

# colors (light mode, validated default palette: blue, orange, plus a neutral gray)
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"

plt.rcParams.update({
    "figure.figsize": (10, 6.5), "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 18, "axes.titlesize": 22, "axes.labelsize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
    "legend.fontsize": 16, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
    "lines.linewidth": 2.5, "lines.markersize": 8,
})


# ---------- data ----------
def random_route(route_seed):
    """6 to 10 waypoints drawn uniformly in the clear middle of the room, driven 1 or 2 times."""
    rng = np.random.default_rng(route_seed)
    k = int(rng.integers(ROUTE_WAYPOINTS[0], ROUTE_WAYPOINTS[1] + 1))
    pts = [(round(float(rng.uniform(*ROUTE_BOX[0])), 3), round(float(rng.uniform(*ROUTE_BOX[1])), 3))
           for _ in range(k)]
    laps = int(rng.integers(ROUTE_LAPS[0], ROUTE_LAPS[1] + 1))
    return pts, laps


def loop_candidates(poses, fe):
    """Every pair (i, j) truly within oracle_max_dist with i at least loop_min_gap poses before j.

    Same rule as Run.icp_pairs("loop") and the oracle, without keeping only the nearest i.
    Listed in time order: the order the robot reaches pose j.
    """
    info = np.diag(np.asarray(fe.loop_info, dtype=float))
    return [(i, j, info) for j in range(len(poses)) for i in range(j - fe.loop_min_gap + 1)
            if np.hypot(*(poses[i, :2] - poses[j, :2])) < fe.oracle_max_dist]


def simulate(name, laps, waypoints=None, seed=SEED):
    """Drive the autopilot with oracle loop closures. Returns true poses, odometry edges and loop edges."""
    cfg = SimConfig(seed=seed)
    cfg.laps = laps
    cfg.frontend.loop_mode = "oracle"
    if waypoints is not None:
        cfg.waypoints = list(waypoints)
    sim = Simulation(cfg)
    auto = WaypointController(cfg.route(), cfg.robot, laps=laps)
    while not auto.done and sim.t < SECONDS_PER_LAP * laps:
        sim.step(*auto.command(sim.robot.pose))
    g = sim.graph
    odom = [(e.i, e.j, e.info) for e in g.edges if e.kind == "odom"]
    loops = [(e.i, e.j, e.info) for e in g.edges if e.kind == "oracle"]   # in the order they were found
    assert len(odom) + len(loops) == len(g.edges)
    poses = inf.true_poses(g)
    return {"name": name, "kind": "standard" if waypoints is None else "random", "seed": seed, "laps": laps,
            "waypoints": [list(p) for p in cfg.route()], "poses": poses, "odom": odom, "loops": loops,
            "candidates": loop_candidates(poses, cfg.frontend), "route_done": bool(auto.done),
            "ever_stuck": bool(any(sim.recorder.stuck)), "sim_seconds": round(sim.t, 2)}


def measure(poses, edges):
    """Every number we track for one graph (edges = list of (i, j, info))."""
    n = len(poses)
    pairs = [(i, j) for i, j, _ in edges]
    infos = [om for _, _, om in edges]
    w = [inf.edge_weights(om) for om in infos]
    logdet = inf.safe_logdet(inf.information_matrix(poses, pairs, infos))
    tau_p = inf.log_tree_count(n, pairs, [a for a, _ in w])
    tau_t = inf.log_tree_count(n, pairs, [b for _, b in w])
    ell = 2 * tau_p + tau_t
    return {"logdet": logdet, "ell": ell, "tau_p": tau_p, "tau_theta": tau_t, "gap": logdet - ell,
            "re": inf.relative_error(logdet, ell), "trees_log10": gm.spanning_tree_log10(n, pairs),
            "independent_loops": gm.independent_loops(n, pairs)}


class Growing:
    """A graph that grows one edge at a time, keeping H and both reduced Laplacians up to date."""

    def __init__(self, poses, edges):
        self.poses = poses
        n = len(poses)
        self.H = np.zeros((3 * n - 3, 3 * n - 3))
        self.Lp = np.zeros((n - 1, n - 1))
        self.Lt = np.zeros((n - 1, n - 1))
        for i, j, om in edges:
            self.add(i, j, om)

    def copy(self):
        other = Growing.__new__(Growing)
        other.poses, other.H, other.Lp, other.Lt = self.poses, self.H.copy(), self.Lp.copy(), self.Lt.copy()
        return other

    def add(self, i, j, om):
        wp, wt = inf.edge_weights(om)
        inf.add_edge_information(self.H, self.poses, i, j, om)
        inf.add_edge_laplacian(self.Lp, i, j, wp)
        inf.add_edge_laplacian(self.Lt, i, j, wt)

    def values(self):
        """(log det I, ell) right now."""
        return (inf.safe_logdet(self.H),
                2 * inf.safe_logdet(self.Lp) + inf.safe_logdet(self.Lt))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return os.path.relpath(path, ROOT)


def r6(x):
    return round(float(x), 6)


# ---------- A: one run, loop closures in time order ----------
def experiment_a(run):
    poses, odom, loops = run["poses"], run["odom"], run["loops"]
    base = measure(poses, odom)
    rows = []
    for k in range(len(loops) + 1):
        m = measure(poses, odom + loops[:k])
        i, j = (loops[k - 1][0], loops[k - 1][1]) if k else ("", "")
        rows.append({"loop_closures": k, "new_edge_i": i, "new_edge_j": j,
                     "poses_apart": abs(j - i) if k else "",
                     "logdet_I": r6(m["logdet"]), "ell": r6(m["ell"]), "tau_p": r6(m["tau_p"]),
                     "tau_theta": r6(m["tau_theta"]), "gap": r6(m["gap"]), "RE_w": r6(m["re"]),
                     "gain_logdet_I": r6(m["logdet"] - base["logdet"]), "gain_ell": r6(m["ell"] - base["ell"]),
                     "spanning_trees_log10": r6(m["trees_log10"]),
                     "spanning_trees": gm.spanning_tree_count(len(poses), [(a, b) for a, b, _ in odom + loops[:k]]),
                     "independent_loops": m["independent_loops"]})
    write_csv(os.path.join(OUT, "A_steps.csv"), rows)

    # the paper's Theorem 5 on our graph: shrink every position toward 0 and log det I -> ell
    scaling = []
    for s in (1.0, 0.1, 0.01, 0.001):
        small = poses.copy()
        small[:, :2] *= s
        m = measure(small, odom + loops)
        scaling.append({"position_scale": s, "logdet_I": r6(m["logdet"]), "ell": r6(m["ell"]),
                        "gap": float(f"{m['gap']:.6g}")})
    write_csv(os.path.join(OUT, "A_scaling.csv"), scaling)

    k = [r["loop_closures"] for r in rows]
    figs = []
    fig, ax = plt.subplots()
    ax.plot(k, [r["logdet_I"] for r in rows], color=BLUE, marker="o", label="log det I  (how certain the map is)")
    ax.plot(k, [r["ell"] for r in rows], color=ORANGE, ls="--", label=r"$2\tau_p + \tau_\theta$  (from spanning trees)")
    ax.set_xlabel("loop closures added, in the order the robot found them")
    ax.set_ylabel("log det of Fisher information")
    ax.set_title("Spanning trees track map certainty", loc="left")
    ax.legend(loc="lower right")
    figs.append(save(fig, "A1_logdet_and_bound_vs_loop_closures.png"))

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    gx = [r["gain_ell"] for r in rows]
    gy = [r["gain_logdet_I"] for r in rows]
    top = max(max(gx), max(gy)) * 1.05
    ax.plot([0, top], [0, top], color=NEUTRAL, lw=2, label="y = x  (perfect prediction)")
    ax.plot(gx, gy, ls="none", marker="o", ms=10, color=BLUE, mec="white", mew=1.5, clip_on=False, zorder=3,
            label="one point per loop closure added")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")
    ax.set_xlabel("gain predicted by spanning trees")
    ax.set_ylabel("actual gain in log det I")
    ax.set_title("Gain over odometry only", loc="left")
    ax.legend(loc="upper left")
    figs.append(save(fig, "A2_gain_logdet_vs_gain_bound.png"))
    return rows, scaling, figs


# ---------- B: many graphs ----------
def b_stats(rows):
    gx = np.array([r["gain_ell"] for r in rows])
    gy = np.array([r["gain_logdet_I"] for r in rows])
    re = np.array([r["RE_w"] for r in rows])
    gap = np.array([r["gap"] for r in rows])
    return {"graphs": len(rows), "pearson_r_gain": r6(np.corrcoef(gx, gy)[0, 1]),
            "median_RE_w": r6(np.median(re)), "max_RE_w": r6(re.max()),
            "median_gap": r6(np.median(gap)), "max_gap": r6(gap.max()), "min_gap": r6(gap.min()),
            "bound_held_every_graph": bool(np.all(gap >= -1e-9))}


def experiment_b(runs, rng):
    rows = []
    for run in runs:
        poses, odom, loops = run["poses"], run["odom"], run["loops"]
        base = measure(poses, odom)
        L = len(loops)
        for size in range(1, L + 1):
            draws = 1 if size == L else SUBSETS_PER_SIZE
            for d in range(draws):
                pick = sorted(rng.choice(L, size, replace=False))
                m = measure(poses, odom + [loops[p] for p in pick])
                rows.append({"run": run["name"], "kind": run["kind"], "laps": run["laps"], "poses": len(poses),
                             "loops_available": L, "loops_used": size, "draw": d,
                             "logdet_I": r6(m["logdet"]), "ell": r6(m["ell"]), "gap": r6(m["gap"]), "RE_w": r6(m["re"]),
                             "gain_logdet_I": r6(m["logdet"] - base["logdet"]), "gain_ell": r6(m["ell"] - base["ell"])})
    write_csv(os.path.join(OUT, "B_graphs.csv"), rows)
    stats = b_stats(rows)
    stats["standard_loop"] = b_stats([r for r in rows if r["kind"] == "standard"])
    stats["random_routes"] = b_stats([r for r in rows if r["kind"] == "random"])

    gx = np.array([r["gain_ell"] for r in rows])
    gy = np.array([r["gain_logdet_I"] for r in rows])
    n_routes = len({r["run"] for r in rows if r["kind"] == "random"})
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    top = max(gx.max(), gy.max()) * 1.05
    ax.plot([0, top], [0, top], color=NEUTRAL, lw=2, label="y = x")
    styles = [("standard", BLUE, "o", "standard loop, " + ", ".join(map(str, LAPS_STANDARD)) + " laps"),
              ("random", ORANGE, "^", f"{n_routes} random routes")]
    for kind, color, marker, label in styles:
        sel = np.array([r["kind"] == kind for r in rows])
        ax.plot(gx[sel], gy[sel], ls="none", marker=marker, ms=8, color=color, alpha=0.6, mec="none", label=label)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")
    ax.set_xlabel("gain predicted by spanning trees")
    ax.set_ylabel("actual gain in log det I")
    ax.set_title(f"{len(rows)} graphs", loc="left")
    ax.legend(loc="upper left", title=f"r = {stats['pearson_r_gain']:.4f}", alignment="left")
    fig_path = save(fig, "B_gain_scatter.png")
    return rows, stats, fig_path


# ---------- C: which loop closure helps most ----------
def ell_gains(grow, cands):
    """Exact gain in ell from adding each candidate alone (determinant lemma), plus both effective resistances."""
    pairs = [(i, j) for i, j, _ in cands]
    rp = inf.resistances_from_inverse(np.linalg.inv(grow.Lp), pairs)
    rt = inf.resistances_from_inverse(np.linalg.inv(grow.Lt), pairs)
    w = np.array([inf.edge_weights(om) for _, _, om in cands])
    return 2 * np.log1p(w[:, 0] * rp) + np.log1p(w[:, 1] * rt), rp, rt


def greedy_order(poses, odom, cands, k = None):
    if k is None:
        k = len(cands)

    if k < 0 or k > len(cands):
        raise ValueError("Invalid edge budget")
    grow = Growing(poses, odom)
    chosen, left = [], list(range(len(cands)))
    while left and len(chosen) < k:
        gain, _, _ = ell_gains(grow, [cands[c] for c in left])
        best = left.pop(int(np.argmax(gain)))
        chosen.append(best)
        grow.add(*cands[best])
    return chosen


def curve(base, cands, order):
    """Gain in log det I and in ell after the first k candidates of `order`, k = 0..L."""
    grow = base.copy()
    start = np.array(grow.values())
    out = [np.zeros(2)]
    for c in order:
        grow.add(*cands[c])
        out.append(np.array(grow.values()) - start)
    return np.array(out)


def loops_to_reach(gains, frac):
    """Fewest loop closures whose gain reaches `frac` of the gain from all of them."""
    return int(np.argmax(gains >= frac * gains[-1] - 1e-9))


def compare_orders(run, rng):
    """Greedy vs time order vs random orders on one run's candidates."""
    poses, odom, cands = run["poses"], run["odom"], run["candidates"]
    L = len(cands)
    base = Growing(poses, odom)
    greedy = greedy_order(poses, odom, cands)
    g = curve(base, cands, greedy)
    t = curve(base, cands, list(range(L)))
    r = np.array([curve(base, cands, list(rng.permutation(L)))[:, 0] for _ in range(RANDOM_ORDERS)])
    summary = {"run": run["name"], "kind": run["kind"], "laps": run["laps"], "poses": len(poses), "candidates": L,
               "full_gain_logdet_I": r6(t[-1, 0])}
    for frac in (0.5, 0.9):
        p = int(frac * 100)
        summary[f"greedy_loops_to_{p}pct"] = loops_to_reach(g[:, 0], frac)
        summary[f"time_order_loops_to_{p}pct"] = loops_to_reach(t[:, 0], frac)
        summary[f"random_median_loops_to_{p}pct"] = float(np.median([loops_to_reach(c, frac) for c in r]))
    for name in ("greedy", "time_order", "random_median"):
        summary[f"{name}_pct_of_candidates_to_90pct"] = round(100.0 * summary[f"{name}_loops_to_90pct"] / L, 1)
    return greedy, g, t, r, summary


def theory_panel(run):
    """On the odometry path alone: the tree gain log(1 + w_p R_eff) for every pair of poses, w_p weights."""
    poses, odom, cands = run["poses"], run["odom"], run["candidates"]
    n = len(poses)
    grow = Growing(poses, odom)
    w_loop = inf.edge_weights(cands[0][2])[0]
    w_odom = inf.edge_weights(odom[0][2])[0]
    all_pairs = [(i, j) for j in range(n) for i in range(j)]
    r_all = inf.resistances_from_inverse(np.linalg.inv(grow.Lp), all_pairs)
    g_all = np.log1p(w_loop * r_all)
    d_all = np.array([j - i for i, j in all_pairs])
    r_c = inf.resistances_from_inverse(np.linalg.inv(grow.Lp), [(i, j) for i, j, _ in cands])
    d_c = np.array([j - i for i, j, _ in cands])
    g_c = np.log1p(w_loop * r_c)
    spread = max(float(np.ptp(g_all[d_all == d])) for d in np.unique(d_all))

    fig, ax = plt.subplots()
    order = np.argsort(d_all, kind="stable")
    ax.plot(d_all[order], g_all[order], color=NEUTRAL, lw=6, alpha=0.45, solid_capstyle="round",
            label="if a loop closure joined these two poses")
    ax.plot(d_c, g_c, ls="none", marker="o", ms=11, color=BLUE, mec="white", mew=1.5, zorder=3,
            label=f"real loop candidates ({len(cands)})")
    lap = n / run["laps"]                                   # poses per lap
    for m in range(1, run["laps"]):
        sel = np.abs(d_c - m * lap) < lap / 2
        if sel.any():
            ax.annotate(f"{m} lap{'s' if m > 1 else ''} apart", (d_c[sel].mean(), g_c[sel].max()), xytext=(0, 16),
                        textcoords="offset points", ha="center", va="bottom", color=INK2, fontsize=16)
    ax.set_xlim(0, n)
    ax.set_ylim(0, g_all.max() * 1.08)
    ax.set_xlabel("poses apart along the path  (j - i)")
    ax.set_ylabel(r"tree gain  log(1 + $w_p R_{eff}$)" + "\n(position weights)")
    ax.set_title(f"Longer loops add more spanning trees ({run['laps']} laps)", loc="left")
    ax.legend(loc="lower right")
    fig_path = save(fig, "C1_theory_gain_vs_poses_apart.png")
    stats = {"run": run["name"], "pairs": len(all_pairs), "w_loop_p": w_loop, "w_odom_p": w_odom,
             "R_eff_equals_poses_apart_over_w_odom": bool(np.allclose(r_all, d_all / w_odom)),
             "max_spread_at_same_poses_apart": spread,
             "candidate_poses_apart": sorted(int(d) for d in np.unique(d_c)),
             "gain_at_poses_apart": {str(d): r6(np.log1p(w_loop * d / w_odom)) for d in (1, 5, 11, 12, 22, 23, n - 1)}}
    return fig_path, stats


def experiment_c(runs, rng):
    # one table: each candidate added alone to its run's odometry path
    cand_rows = []
    for run in runs:
        poses, odom, cands = run["poses"], run["odom"], run["candidates"]
        base = Growing(poses, odom)
        b_logdet, _ = base.values()
        pred, rp, rt = ell_gains(base, cands)
        for c, (i, j, om) in enumerate(cands):
            one = base.copy()
            one.add(i, j, om)
            cand_rows.append({"run": run["name"], "time_order": c + 1, "i": i, "j": j, "poses_apart": j - i,
                              "R_eff_p": r6(rp[c]), "R_eff_theta": r6(rt[c]),
                              "predicted_gain_ell": r6(pred[c]),
                              "actual_gain_logdet_I": r6(one.values()[0] - b_logdet)})
    write_csv(os.path.join(OUT, "C_candidates.csv"), cand_rows)

    theory_run = next(r for r in runs if r["kind"] == "standard" and r["laps"] == LAPS_THEORY)
    figs = []
    fig_theory, theory = theory_panel(theory_run)
    figs.append(fig_theory)

    summaries, featured = [], None
    for run in runs:
        greedy, g, t, r, summary = compare_orders(run, rng)
        summaries.append(summary)
        if run is theory_run:
            featured = (run, greedy, g, t, r)
    write_csv(os.path.join(OUT, "C_summary.csv"), summaries)

    run, greedy, g, t, r = featured
    L = len(run["candidates"])
    r_med, r_lo, r_hi = np.median(r, 0), np.percentile(r, 10, 0), np.percentile(r, 90, 0)
    cands = run["candidates"]
    strat_rows = [{"loop_closures": k, "greedy_gain_logdet_I": r6(g[k, 0]), "greedy_gain_ell": r6(g[k, 1]),
                   "time_order_gain_logdet_I": r6(t[k, 0]), "time_order_gain_ell": r6(t[k, 1]),
                   "random_median_gain_logdet_I": r6(r_med[k]), "random_p10_gain_logdet_I": r6(r_lo[k]),
                   "random_p90_gain_logdet_I": r6(r_hi[k]),
                   "greedy_pick_i": cands[greedy[k - 1]][0] if k else "",
                   "greedy_pick_j": cands[greedy[k - 1]][1] if k else "",
                   "greedy_pick_poses_apart": cands[greedy[k - 1]][1] - cands[greedy[k - 1]][0] if k else ""}
                  for k in range(L + 1)]
    write_csv(os.path.join(OUT, "C_strategies.csv"), strat_rows)

    fig, ax = plt.subplots()
    k = np.arange(L + 1)
    ax.fill_between(k, r_lo, r_hi, color=NEUTRAL, alpha=0.25, lw=0, label="random order (10 to 90%)")
    ax.plot(k, r_med, color=NEUTRAL, lw=2.5, label="random order (median)")
    ax.plot(k, t[:, 0], color=ORANGE, label="time order (as the robot reached them)")
    ax.plot(k, g[:, 0], color=BLUE, lw=3, label="greedy (most spanning tree gain)")
    ax.set_xlabel("loop closures kept")
    ax.set_ylabel("gain in log det I over odometry")
    ax.set_title(f"Picking loop closures by tree count ({run['laps']} laps)", loc="left")
    ax.legend(loc="lower right")
    figs.append(save(fig, "C2_greedy_vs_time_vs_random.png"))

    # every run: how many loop closures each strategy needs for 90% of the full gain
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(summaries) + 2.2))
    y = np.arange(len(summaries))[::-1]
    pct = lambda s, key: 100.0 * s[key] / s["candidates"]          # noqa: E731
    for key, color, marker, label, dy in (("greedy_loops_to_90pct", BLUE, "o", "greedy", 0.2),
                                          ("random_median_loops_to_90pct", NEUTRAL, "s", "random order (median)", 0.0),
                                          ("time_order_loops_to_90pct", ORANGE, "D", "time order", -0.2)):
        ax.plot([pct(s, key) for s in summaries], y + dy, ls="none", marker=marker, ms=10, color=color,
                mec="white", mew=1.2, label=label, zorder=3)
    ax.set_yticks(y, [f"{s['run']}  ({s['candidates']})" for s in summaries])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of loop candidates needed for 90% of the full gain")
    ax.set_title("Every run: fewer loop closures with greedy", loc="left")
    ax.set_ylabel("run  (loop candidates)", labelpad=16)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left")
    figs.append(save(fig, "C3_loops_needed_every_run.png"))

    featured_stats = {"run": run["name"], "candidates": L, "full_gain_logdet_I": r6(t[-1, 0]),
                      "greedy_first_10_poses_apart": [s["greedy_pick_poses_apart"] for s in strat_rows[1:11]],
                      "time_order_first_10_poses_apart": [c[1] - c[0] for c in cands[:10]]}
    for kk in (1, 3, 5, 10, 20):
        if kk <= L:
            featured_stats[f"k{kk}"] = {"greedy": r6(g[kk, 0]), "time_order": r6(t[kk, 0]),
                                        "random_median": r6(r_med[kk])}
    for frac in (0.5, 0.9):
        p = int(frac * 100)
        featured_stats[f"loops_to_{p}pct_of_full_gain"] = {
            "greedy": loops_to_reach(g[:, 0], frac), "time_order": loops_to_reach(t[:, 0], frac),
            "random_median": float(np.median([loops_to_reach(c, frac) for c in r]))}
    single = [row for row in cand_rows if row["run"] == run["name"]]
    single_stats = {"max_abs_predicted_minus_actual": r6(max(abs(s["predicted_gain_ell"] - s["actual_gain_logdet_I"])
                                                             for s in cand_rows)),
                    "featured_gain_by_poses_apart": {
                        str(d): [r6(min(s["actual_gain_logdet_I"] for s in single if s["poses_apart"] == d)),
                                 r6(max(s["actual_gain_logdet_I"] for s in single if s["poses_apart"] == d))]
                        for d in sorted({s["poses_apart"] for s in single})}}
    wins = {f"greedy_fewer_than_time_order_{p}pct": sum(s[f"greedy_loops_to_{p}pct"] < s[f"time_order_loops_to_{p}pct"]
                                                        for s in summaries) for p in (50, 90)}
    wins |= {f"greedy_fewer_than_random_median_{p}pct": sum(s[f"greedy_loops_to_{p}pct"] < s[f"random_median_loops_to_{p}pct"]
                                                            for s in summaries) for p in (50, 90)}
    wins |= {f"greedy_more_than_time_order_{p}pct": sum(s[f"greedy_loops_to_{p}pct"] > s[f"time_order_loops_to_{p}pct"]
                                                        for s in summaries) for p in (50, 90)}
    wins["runs"] = len(summaries)
    for name in ("greedy", "time_order", "random_median"):
        vals = [s[f"{name}_pct_of_candidates_to_90pct"] for s in summaries]
        wins[f"{name}_pct_of_candidates_to_90pct_range"] = [min(vals), max(vals)]
    return {"theory": theory, "featured": featured_stats, "single_candidates": single_stats,
            "every_run": summaries, "greedy_wins": wins}, figs


def main():
    os.makedirs(OUT, exist_ok=True)
    for old in glob.glob(os.path.join(OUT, "*.png")) + glob.glob(os.path.join(OUT, "*.csv")):
        os.remove(old)                                      # only this script writes here
    t0 = time.time()
    rng = np.random.default_rng(SUBSET_SEED)

    # the seed only changes sensor noise: same true path and same oracle loop pairs for every seed
    noise_runs = [simulate(f"seed {s}", LAPS_A, seed=s) for s in NOISE_SEEDS]
    seed_check = {"seeds": NOISE_SEEDS, "laps": LAPS_A,
                  "true_poses_max_difference": max(float(np.abs(r["poses"] - noise_runs[0]["poses"]).max())
                                                   for r in noise_runs),
                  "same_loop_pairs": all([(i, j) for i, j, _ in r["loops"]] ==
                                         [(i, j) for i, j, _ in noise_runs[0]["loops"]] for r in noise_runs)}

    standard = [simulate(f"loop, {laps} laps", laps) for laps in LAPS_STANDARD]
    routes, dropped = [], []
    for rs in ROUTE_SEEDS:
        pts, laps = random_route(rs)
        run = simulate(f"route {rs}, {laps} lap{'s' if laps > 1 else ''}", laps, waypoints=pts)
        run["route_seed"] = rs
        reason = ("robot got stuck" if run["ever_stuck"] else "route not finished" if not run["route_done"]
                  else f"fewer than {MIN_CANDIDATES} loop candidates" if len(run["candidates"]) < MIN_CANDIDATES
                  else None)
        run["dropped"] = reason
        (dropped if reason else routes).append(run)
    for r in standard + routes + dropped:
        print(f"{r['name']}: {len(r['poses'])} poses, {len(r['loops'])} oracle loop closures, "
              f"{len(r['candidates'])} candidates, {r['sim_seconds']} s"
              + (f"  DROPPED ({r['dropped']})" if r.get("dropped") else ""))

    run_a = next(r for r in standard if r["laps"] == LAPS_A)
    a_rows, a_scaling, a_figs = experiment_a(run_a)
    print(f"A done ({time.time() - t0:.1f} s)")
    b_rows, b_stats_all, b_fig = experiment_b(standard + routes, rng)
    print(f"B done ({time.time() - t0:.1f} s)")
    c_runs = [r for r in standard if r["laps"] in LAPS_C] + routes
    c_stats, c_figs = experiment_c(c_runs, rng)
    print(f"C done ({time.time() - t0:.1f} s)")

    first, last = a_rows[0], a_rows[-1]
    keep = ("name", "kind", "seed", "laps", "route_seed", "waypoints", "route_done", "ever_stuck", "sim_seconds", "dropped")
    numbers = {
        "settings": {"world": SimConfig().world, "seed": SEED, "laps_A": LAPS_A, "laps_standard": LAPS_STANDARD,
                     "laps_C": LAPS_C, "route_seeds": ROUTE_SEEDS, "route_waypoints": list(ROUTE_WAYPOINTS),
                     "route_laps": list(ROUTE_LAPS), "route_box": [list(b) for b in ROUTE_BOX],
                     "min_candidates": MIN_CANDIDATES, "subsets_per_size": SUBSETS_PER_SIZE,
                     "random_orders": RANDOM_ORDERS, "subset_seed": SUBSET_SEED,
                     "odom_info": list(SimConfig().frontend.odom_info), "loop_info": list(SimConfig().frontend.loop_info),
                     "oracle_max_dist": SimConfig().frontend.oracle_max_dist,
                     "loop_min_gap": SimConfig().frontend.loop_min_gap, "evaluated_at": "true poses"},
        "seed_check": seed_check,
        "runs": [{k: r[k] for k in keep if k in r}
                 | {"poses": len(r["poses"]), "oracle_loop_closures": len(r["loops"]),
                    "candidates": len(r["candidates"]),
                    "oracle_poses_apart": sorted({j - i for i, j, _ in r["loops"]}),
                    "candidate_poses_apart_range": [min((j - i for i, j, _ in r["candidates"]), default=None),
                                                    max((j - i for i, j, _ in r["candidates"]), default=None)]}
                 for r in standard + routes + dropped],
        "routes_kept": len(routes), "routes_dropped": len(dropped),
        "A": {"run": run_a["name"], "poses": len(run_a["poses"]), "loop_closures": len(run_a["loops"]),
              "odometry_only": {k: first[k] for k in ("logdet_I", "ell", "gap", "RE_w", "spanning_trees")},
              "all_loops": {k: last[k] for k in ("logdet_I", "ell", "gap", "RE_w", "spanning_trees",
                                                 "spanning_trees_log10", "independent_loops")},
              "max_gap": max(r["gap"] for r in a_rows), "max_RE_w": max(r["RE_w"] for r in a_rows),
              "gain_logdet_I_all_loops": last["gain_logdet_I"], "gain_ell_all_loops": last["gain_ell"],
              "pearson_r_gain": r6(np.corrcoef([r["gain_ell"] for r in a_rows],
                                               [r["gain_logdet_I"] for r in a_rows])[0, 1]),
              "bound_held_every_step": all(r["gap"] >= -1e-9 for r in a_rows),
              "scaling_all_loops": a_scaling},
        "B": b_stats_all,
        "C": c_stats,
        "figures": a_figs + [b_fig] + c_figs,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "numbers.json"), "w") as f:
        json.dump(numbers, f, indent=2)
    print(json.dumps({"seed_check": seed_check, "routes_kept": len(routes), "routes_dropped": len(dropped),
                      "A": numbers["A"], "B": numbers["B"]}, indent=2))
    print(json.dumps({k: v for k, v in c_stats.items() if k != "every_run"}, indent=2))
    for s in c_stats["every_run"]:
        print(s)
    print("figures:", *numbers["figures"], sep="\n  ")


if __name__ == "__main__":
    main()
