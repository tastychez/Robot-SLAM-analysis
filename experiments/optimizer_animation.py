"""Visualize optimization of a saved SLAM graph as springs.

From the repo root: uv run python -m experiments.optimizer_animation_clean
Default uses recorded ICP edges, not oracle edges. This is a batch
optimization visualization, not a replay of the robot's original drive.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
import numpy as np

from slam.geometry import wrap_angle
from slam.optimizer import optimize
from slam.pose_graph import PoseGraph

ODOM = "#df7480"
LOOP = "#2c8e96"
INK = "#1c1c1b"
FPS = 12


def optimization_history(graph):
    # Store the pose estimates after every actual solver iteration
    history = [graph.poses().copy()]
    for _ in range(10):
        optimize(graph, iterations=1, anchor=0)
        current = graph.poses().copy()
        delta = current - history[-1]
        delta[:, 2] = wrap_angle(delta[:, 2])
        history.append(current)
        if np.linalg.norm(delta) < 1e-6:
            break
    return history


def spring_points(a, b, amplitude, coils):
    # Draw a spring between two poses
    direction = b - a
    length = np.linalg.norm(direction)
    if length < 1e-8:
        return np.array([a, b]).T
    normal = np.array([-direction[1], direction[0]]) / length
    t = np.linspace(0, 1, max(30, coils * 16))
    envelope = np.minimum(1, np.minimum(t, 1 - t) / .12)
    wave = np.sin(2*np.pi*coils*t) * envelope * min(amplitude, length/7)
    return a[:, None] + direction[:, None]*t + normal[:, None]*wave


def make_frames(history, loop_count):
    initial = history[0]
    n = len(initial)
    frames = []
    # Reveal odometry poses in order, followed by the saved loop closures
    for visible in range(1, n+1):
        frames.append((initial, visible, 0, False))
    frames.extend([(initial, n, 0, False)]*FPS)
    for count in range(1, loop_count+1):
        frames.append((initial, n, count, False))
    frames.extend([(initial, n, loop_count, False)]*FPS)
    # Interpolate for smooth playback between actual solver iterations
    for i, (a, b) in enumerate(zip(history[:-1], history[1:])):
        delta = b - a
        delta[:, 2] = wrap_angle(delta[:, 2])
        if np.linalg.norm(delta) < 1e-6:
            continue
        for t in np.linspace(0, 1, 25 if i == 0 else 8)[1:]:
            t = t*t*(3-2*t)
            poses = a + t*delta
            poses[:, 2] = wrap_angle(poses[:, 2])
            frames.append((poses, n, loop_count, True))
    frames.extend([(history[-1], n, loop_count, True)]*(3*FPS))
    return frames


def render(graph, history, output):
    initial = history[0]
    odom = [e for e in graph.edges if e.kind == "odom"]
    loops = [e for e in graph.edges if e.kind != "odom"]
    frames = make_frames(history, len(loops))
    all_xy = np.concatenate(history)[:, :2]
    extent = np.ptp(all_xy, axis=0).max()
    margin = max(.45, .09*extent)
    lo = all_xy.min(axis=0)-margin
    hi = all_xy.max(axis=0)+margin
    size = extent+2*margin
    radius = size*.010
    amplitude = size*.008

    fig = plt.figure(figsize=(8.8, 5.4), dpi=100, facecolor="white")
    ax = fig.add_axes([.025, .025, .95, .95], facecolor="white")

    def update(index):
        poses, visible, loop_visible, correcting = frames[index]
        ax.clear()
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal")
        ax.axis("off")
        # Keep the uncorrected path visible as a reference
        if correcting:
            ax.plot(initial[:, 0], initial[:, 1], "--", color="#b4b4b4",
                    lw=1.5, alpha=.85, zorder=0)
        for edge in odom + loops[:loop_visible]:
            if edge.i >= visible or edge.j >= visible:
                continue
            a, b = poses[edge.i, :2], poses[edge.j, :2]
            coils = max(2, min(12, round(np.linalg.norm(b-a)/size*35)))
            x, y = spring_points(a, b, amplitude, coils)
            loop = edge.kind != "odom"
            ax.plot(x, y, color=LOOP if loop else ODOM, lw=1.8,
                    alpha=.85 if loop else 1, zorder=2 if loop else 1)
        # Draw the poses and their heading indicators
        for i, (x, y, theta) in enumerate(poses[:visible]):
            color = INK if i == 0 else "#535353"
            length = radius*2.5
            ax.plot([x, x+length*np.cos(theta)], [y, y+length*np.sin(theta)],
                    color=color, lw=1.5, zorder=3)
            ax.add_patch(Circle((x,y), radius*(1.3 if i == 0 else 1),
                               facecolor=color, edgecolor="white", lw=1, zorder=4))
        # The starting pose remains anchored
        ax.add_patch(Circle(poses[0, :2], radius*1.8, facecolor="none",
                           edgecolor=INK, lw=1.2, zorder=5))

    output.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, update, frames=len(frames), interval=1000/FPS,
                              repeat=False)
    animation.save(output, writer=PillowWriter(fps=FPS), dpi=100)
    plt.close(fig)
    print(f"Saved {output}")
    print(f"Poses: {len(initial)}, odometry edges: {len(odom)}, loop closures: {len(loops)}")
    print(f"Weighted constraint error: {graph.total_error(initial):.6f} -> "
          f"{graph.total_error(history[-1]):.6f}")
    print(f"Anchor unchanged: {np.allclose(initial[0], history[-1][0])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/sample", help="Saved simulation folder")
    parser.add_argument("--oracle", action="store_true", help="Use oracle loop closures instead")
    parser.add_argument("--g2o", type=Path, help="Optional saved pose graph export")
    parser.add_argument("--output", type=Path, help="Output GIF path")
    args = parser.parse_args()
    if args.g2o:
        graph = PoseGraph.load_g2o(args.g2o)
    else:
        from slam.dataset import load_run
        graph = load_run(args.run).graph(loops="oracle" if args.oracle else "recorded")
    if not graph.nodes or not any(e.kind != "odom" for e in graph.edges):
        parser.error("The graph must have poses and loop closures")
    name = "optimizer_oracle" if args.oracle else "optimizer_recorded"
    output = args.output or Path("results/optimizer_animation")/(name+".gif")
    if output.suffix.lower() != ".gif":
        parser.error("Output must end in .gif")
    history = optimization_history(graph)
    render(graph, history, output)


if __name__ == "__main__":
    main()
