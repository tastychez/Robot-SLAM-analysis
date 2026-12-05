"""Pose graph optimization. TEAMMATE TODO: implement `optimize` below.

Reference: Stachniss, "Graph-based SLAM using Pose Graphs" (2020 lecture) and
Grisetti et al., "A Tutorial on Graph-Based SLAM" (2010).
"""


def optimize(graph, iterations=10, anchor=0):
    """Gauss-Newton on the pose graph.

    Args:
        graph:      slam.pose_graph.PoseGraph. Read graph.nodes[k].pose (current
                    estimate) and graph.edges (i, j, z, info). Never read
                    node.true_pose, which is ground truth for evaluation only.
        iterations: maximum Gauss-Newton iterations.
        anchor:     node to pin in place (removes the "slide everything" freedom).

    Effect:
        Updates graph.nodes[k].pose in place (use graph.set_poses(...) so the
        viewer redraws).

    Returns:
        dict with "iterations", "error_before", "error_after"
        (graph.total_error() before and after).

    Per edge: e = graph.edge_error(edge), build H (3n x 3n) and b, solve
    H dx = -b, add dx to every pose (wrap the angles), repeat.
    """
    raise NotImplementedError("Optimizer is not implemented yet (slam/optimizer.py)")
