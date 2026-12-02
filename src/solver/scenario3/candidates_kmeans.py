# Scenario 3: candidate refrigerator sites by k-means on the client coordinates.
# Same output as candidates_grid.grid_candidates, so both can feed location_routing_gurobi and location_routing_metaheuristic.


def kmeans_candidates(problem):
    """Return k candidate refrigerator sites.

    Returns:
        numpy array of shape (k, 2), coordinates in hm (like problem.coords_hm).
    """
    raise NotImplementedError
