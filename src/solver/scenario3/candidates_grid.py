# Scenario 3: candidate refrigerator sites from a grid.
# The bounding box of the clients is split into cells and each non-empty cell gives one candidate.
# Same output as candidates_kmeans.kmeans_candidates, so both can feed location_routing_gurobi and location_routing_metaheuristic.


def grid_candidates(problem):
    """Return one candidate refrigerator site per non-empty grid cell.

    Returns:
        numpy array of shape (k, 2), coordinates in hm (like problem.coords_hm).
    """
    raise NotImplementedError
