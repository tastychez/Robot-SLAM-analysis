import numpy as np
from slam.pose_graph import PoseGraph
from slam.optimizer import optimize

graph = PoseGraph()

graph.add_node([0, 0, 0])
graph.add_node([5, 0, 0])
graph.add_node([10, 0, 0])

graph.add_edge(0, 1, [5, 0, 0], [1, 1, 1])
graph.add_edge(1, 2, [5, 0, 0], [1, 1, 1])

graph.add_edge(0, 2, [8, 0, 0], [10, 10, 10], "loop")

print("Before optimization:")
print(graph.poses())

stats = optimize(graph)

print("After optimization:")
print(graph.poses())

print("Statistics:")
print(stats)