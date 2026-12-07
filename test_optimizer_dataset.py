from slam.dataset import load_run
from slam.optimizer import optimize

run = load_run("runs/sample")
graph = run.graph(loops="oracle")

print("Nodes:", len(graph.nodes))
print("Edges:", len(graph.edges))

print("\nTrajectory metrics before optimization:")
print(run.evaluate(graph.poses()))

stats = optimize(graph)

print("\nOptimizer statistics:")
print(stats)

print("\nTrajectory metrics after optimization:")
print(run.evaluate(graph.poses()))