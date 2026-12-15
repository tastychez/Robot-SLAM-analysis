"""Loop closure selection using weighted spanning tree connectivity."""

from itertools import combinations
import numpy as np
from . import information as inf

def score_subset(n, odom_edges, selected_edges):
    # Combine the odometry edges and selected loop closures
    edges = list(odom_edges) + list(selected_edges)

    # Extract the endpoints of each edge
    pairs = [(i, j) for i, j, info in edges]

    # Extract the position and heading weights of each edge
    weights = [inf.edge_weights(info) for i, j, info in edges]
    position_weights = [wp for wp, wt in weights]
    heading_weights = [wt for wp, wt in weights]

    # Calculate the log of both weighted spanning tree counts
    tau_p = inf.log_tree_count(n, pairs, position_weights)
    tau_theta = inf.log_tree_count(n, pairs, heading_weights)

    # Return the combined tree connectivity score
    return 2 * tau_p + tau_theta

def brute_force_selection(n, odom_edges, candidate_edges, k):
    # Initialize the best subset and its score
    best_subset = None
    best_score = -np.inf

    # Go through every possible combination of k loop closures
    for subset in combinations(candidate_edges, k):

        # Calculate the tree connectivity score of the current subset
        score = score_subset(n, odom_edges, subset)
    
        # Update the best subset if the current score is greater
        if best_subset is None or score > best_score:
            best_score = score
            best_subset = subset

    return best_subset, best_score