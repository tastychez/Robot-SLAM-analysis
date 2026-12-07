
"""Pose graph optimization.

Reference: Stachniss, "Graph-based SLAM using Pose Graphs" (2020 lecture) and
Grisetti et al., "A Tutorial on Graph-Based SLAM" (2010).
"""

import numpy as np
from .geometry import wrap_angle


def calculate_jacobians(graph, edge, poses, epsilon=1e-6):
    # Initialize both Jacobians for the two endpoints of the edge
    A = np.zeros((3, 3))
    B = np.zeros((3, 3))
    i = edge.i
    j = edge.j

    # Slightly change each of the three pose variables individually
    for k in range(3):
        # Jacobian A is the sensitivity of the residual to changes in node i
        poses_plus = poses.copy()
        poses_minus = poses.copy()
        poses_plus[i, k] += epsilon
        poses_minus[i, k] -= epsilon

        error_plus = graph.edge_error(edge, poses_plus)
        error_minus = graph.edge_error(edge, poses_minus)

        difference = error_plus - error_minus
        difference[2] = wrap_angle(difference[2])

        # Use central difference to calculate the partial derivatives for column k
        A[:, k] = difference / (2 * epsilon)

        # Jacobian B is the sensitivity of the residual to changes in node j
        poses_plus = poses.copy()
        poses_minus = poses.copy()
        poses_plus[j, k] += epsilon
        poses_minus[j, k] -= epsilon

        error_plus = graph.edge_error(edge, poses_plus)
        error_minus = graph.edge_error(edge, poses_minus)

        difference = error_plus - error_minus
        difference[2] = wrap_angle(difference[2])
        B[:, k] = difference / (2 * epsilon)

    return A, B


def build_system(graph, poses):
    n = len(graph.nodes)

    # Initialize the Hessian and gradient based on the number of pose variables
    H = np.zeros((3 * n, 3 * n))
    b = np.zeros(3 * n)

    # Calculate the contributions of each edge to the Hessian and gradient
    for edge in graph.edges:
        i = edge.i
        j = edge.j
        e = graph.edge_error(edge, poses)
        omega = edge.info
        A, B = calculate_jacobians(graph, edge, poses)

        # Find the three indices that correspond to each node
        idx_i = slice(3 * i, 3 * i + 3)
        idx_j = slice(3 * j, 3 * j + 3)

        # Add the four Hessian block contributions for the current edge
        H[idx_i, idx_i] += A.T @ omega @ A
        H[idx_i, idx_j] += A.T @ omega @ B
        H[idx_j, idx_i] += B.T @ omega @ A
        H[idx_j, idx_j] += B.T @ omega @ B

        # Add the gradient contributions for both endpoints of the edge
        b[idx_i] += A.T @ omega @ e
        b[idx_j] += B.T @ omega @ e

    return H, b


def solve_system(H, b, anchor=0):
    # Set the three variables of the anchored node to False
    free = np.ones(len(b), dtype=bool)
    free[3 * anchor:3 * anchor + 3] = False

    # Remove the rows and columns associated with the anchored node
    H_reduced = H[np.ix_(free, free)]
    b_reduced = b[free]

    # Solve for the correction vector using the reduced Hessian and gradient
    dx_reduced = np.linalg.solve(H_reduced, -b_reduced)

    # Restore the original size of the correction vector while keeping the anchor at zero
    dx = np.zeros(len(b))
    dx[free] = dx_reduced

    return dx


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
    poses = graph.poses()
    error_before = graph.total_error(poses)
    iterations_used = 0

    # Check if the graph is empty
    if len(poses) == 0:
        return {
            "iterations": 0,
            "error_before": error_before,
            "error_after": error_before
        }

    # Make sure the anchor is an existing node
    if anchor < 0 or anchor >= len(poses):
        raise ValueError("Invalid anchor node")

    # There is nothing to optimize if there is only one node or no edges
    if len(poses) == 1 or len(graph.edges) == 0:
        return {
            "iterations": 0,
            "error_before": error_before,
            "error_after": error_before
        }

    for _ in range(iterations):
        # Recalculate the Hessian and gradient using the updated poses
        H, b = build_system(graph, poses)
        dx = solve_system(H, b, anchor)

        # Reshape the correction vector so each node has three correction values
        dx = dx.reshape(-1, 3)

        # Apply the corrections and keep the angles between -pi and pi
        poses = poses + dx
        poses[:, 2] = wrap_angle(poses[:, 2])
        iterations_used += 1

        # Stop iterating once the magnitude of the correction vector is small enough
        if np.linalg.norm(dx) < 1e-6:
            break

    # Update the graph with the optimized poses and calculate the final error
    graph.set_poses(poses)
    error_after = graph.total_error(poses)

    return {
        "iterations": iterations_used,
        "error_before": error_before,
        "error_after": error_after
    }
