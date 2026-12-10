
"""Compare greedy and exhaustive loop closure selection."""

from time import perf_counter
from math import comb
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from slam.edge_selection import score_subset, brute_force_selection
from experiments.trees_vs_uncertainty import greedy_order
from slam.dataset import load_run
from slam.optimizer import optimize


def build_selected_graph(run, candidate_records, selected_indices):
    # Create a graph containing only odometry edges
    graph = run.graph(loops="none")

    # Add the selected loop closures to the graph
    for i in sorted(selected_indices):
        edge = candidate_records[i]
        graph.add_edge(
            edge.i, edge.j, edge.z, edge.info, edge.kind
        )

    return graph


def compare_budget(run, poses, odom_edges, candidate_edges,
                   candidate_records, k):

    n = len(poses)
    m = len(candidate_edges)

    # Calculate the number of evaluations for both algorithms
    brute_evaluations = comb(m, k)
    greedy_evaluations = k * m - k * (k - 1) // 2

    # Run brute force and measure its runtime
    start = perf_counter()

    brute_subset, brute_score = brute_force_selection(
        n, odom_edges, candidate_edges, k
    )

    brute_time = perf_counter() - start

    # Run greedy and measure its runtime
    start = perf_counter()

    greedy_indices = greedy_order(
        poses, odom_edges, candidate_edges, k
    )

    greedy_subset = [
        candidate_edges[i] for i in greedy_indices
    ]

    greedy_score = score_subset(n, odom_edges, greedy_subset)

    greedy_time = perf_counter() - start

    # Calculate the difference in connectivity scores
    optimality_gap = brute_score - greedy_score

    # Find the indices selected by brute force
    brute_indices = [
        i for i, edge in enumerate(candidate_edges)
        if any(edge is chosen for chosen in brute_subset)
    ]

    # Construct separate pose graphs
    brute_graph = build_selected_graph(
        run, candidate_records, brute_indices
    )

    greedy_graph = build_selected_graph(
        run, candidate_records, greedy_indices
    )

    # Optimize the brute force graph
    start = perf_counter()
    optimize(brute_graph)
    brute_opt_time = perf_counter() - start

    # Optimize the greedy graph
    start = perf_counter()
    optimize(greedy_graph)
    greedy_opt_time = perf_counter() - start

    # Evaluate both optimized trajectories
    brute_metrics = run.evaluate(brute_graph.poses())
    greedy_metrics = run.evaluate(greedy_graph.poses())

    # Return the results for the current edge budget
    return {
        "budget": k,
        "brute_score": brute_score,
        "greedy_score": greedy_score,
        "optimality_gap": optimality_gap,
        "brute_evaluations": brute_evaluations,
        "greedy_evaluations": greedy_evaluations,
        "brute_time": brute_time,
        "greedy_time": greedy_time,
        "brute_opt_time": brute_opt_time,
        "greedy_opt_time": greedy_opt_time,
        "brute_position_rmse": brute_metrics["rmse_position_m"],
        "greedy_position_rmse": greedy_metrics["rmse_position_m"],
        "brute_heading_rmse": brute_metrics["rmse_heading_deg"],
        "greedy_heading_rmse": greedy_metrics["rmse_heading_deg"],
        "greedy_speedup": brute_time / greedy_time,
        "evaluation_ratio": brute_evaluations / greedy_evaluations
    }


def save_results(results, output_folder):
    # Save the results for every edge budget to a CSV file
    with open(output_folder / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)


def plot_comparison(results, brute_key, greedy_key, ylabel,
                    title, filename, output_folder,
                    log_scale=False, baseline=None):

    # Extract the values for each algorithm
    budgets = [r["budget"] for r in results]
    brute_values = [r[brute_key] for r in results]
    greedy_values = [r[greedy_key] for r in results]

    # Plot both algorithms across all edge budgets
    plt.figure(figsize=(9, 5))

    plt.plot(budgets, brute_values, marker="o", label="Brute Force")
    plt.plot(budgets, greedy_values, marker="s", label="Greedy")

    if baseline is not None:
        plt.axhline(
            baseline, linestyle="--", label="Odometry Only"
        )

    if log_scale:
        plt.yscale("log")

    plt.xlabel("Number of Selected Loop Closures")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(budgets)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_folder / filename, dpi=300)
    plt.close()


def main():
    # Load the recorded simulation and construct the pose graph
    run = load_run("runs/sample")
    graph = run.graph(loops="oracle")

    poses = graph.poses()
    n = len(graph.nodes)

    # Extract the permanent odometry edges
    odom_edges = [
        (e.i, e.j, e.info)
        for e in graph.edges if e.kind == "odom"
    ]

    # Store the original loop closure edges and their measurements
    candidate_records = [
        e for e in graph.edges if e.kind == "oracle"
    ]

    candidate_edges = [
        (e.i, e.j, e.info) for e in candidate_records
    ]

    m = len(candidate_edges)

    # Calculate the initial trajectory error
    initial_metrics = run.evaluate(poses)

    print("\nExperimental Setup")
    print("Vertices:", n)
    print("Odometry edges:", len(odom_edges))
    print("Candidate loop closures:", m)
    print("Initial trajectory metrics:", initial_metrics)

    results = []

    # Compare both algorithms for every possible nonzero edge budget
    for k in range(1, m + 1):

        result = compare_budget(
            run, poses, odom_edges, candidate_edges,
            candidate_records, k
        )

        results.append(result)

        print(f"\nEdge Budget: {k}/{m}")
        print(f"Brute force score: {result['brute_score']:.6f}")
        print(f"Greedy score: {result['greedy_score']:.6f}")
        print(f"Optimality gap: {result['optimality_gap']:.6f}")
        print(f"Brute force evaluations: {result['brute_evaluations']}")
        print(f"Greedy evaluations: {result['greedy_evaluations']}")
        print(f"Greedy speedup: {result['greedy_speedup']:.2f}x")
        print(f"Brute position RMSE: {result['brute_position_rmse']:.6f} m")
        print(f"Greedy position RMSE: {result['greedy_position_rmse']:.6f} m")

    # Create the folder for our experimental results
    output_folder = Path("results/greedy_vs_optimal")
    output_folder.mkdir(parents=True, exist_ok=True)

    save_results(results, output_folder)

    # Compare the number of evaluations
    plot_comparison(
        results,
        "brute_evaluations", "greedy_evaluations",
        "Number of Evaluations",
        "Edge Selection Evaluations",
        "evaluations.png", output_folder
    )

    # Compare the runtime of both selection algorithms
    plot_comparison(
        results,
        "brute_time", "greedy_time",
        "Runtime (seconds)",
        "Edge Selection Runtime",
        "runtime.png", output_folder,
        log_scale=True
    )

    # Compare the weighted spanning tree connectivity
    plot_comparison(
        results,
        "brute_score", "greedy_score",
        "Weighted Tree Connectivity Score",
        "Spanning Tree Connectivity",
        "connectivity.png", output_folder
    )

    # Compare the position error after optimization
    plot_comparison(
        results,
        "brute_position_rmse", "greedy_position_rmse",
        "Position RMSE (m)",
        "Position Accuracy",
        "position_rmse.png", output_folder,
        baseline=initial_metrics["rmse_position_m"]
    )

    # Compare the heading error after optimization
    plot_comparison(
        results,
        "brute_heading_rmse", "greedy_heading_rmse",
        "Heading RMSE (degrees)",
        "Heading Accuracy",
        "heading_rmse.png", output_folder,
        baseline=initial_metrics["rmse_heading_deg"]
    )

    # Plot the difference between greedy and optimal selection
    plt.figure(figsize=(9, 5))

    plt.plot(
        [r["budget"] for r in results],
        [r["optimality_gap"] for r in results],
        marker="o"
    )

    plt.xlabel("Number of Selected Loop Closures")
    plt.ylabel("Optimality Gap")
    plt.title("Greedy vs Optimal Connectivity Gap")
    plt.xticks(range(1, m + 1))
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_folder / "optimality_gap.png", dpi=300)
    plt.close()

    print("\nExperiment complete")
    print("Results saved to:", output_folder)


if __name__ == "__main__":
    main()
