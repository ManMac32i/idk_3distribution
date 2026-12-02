# Scenario 3: location-routing problem solved with a metaheuristic.
# Same problem and inputs as location_routing_gurobi, for instances too large for the exact model.


def solve_location_routing_metaheuristic(problem, candidates):
    """Open refrigerators among the candidates and route the trucks (metaheuristic).

    Args:
        problem: Problem3 instance.
        candidates: numpy array (k, 2) of candidate sites in hm (from candidates_grid or candidates_kmeans).

    Returns:
        (solution | None, meta dict), like the other solution methods.
    """
    raise NotImplementedError
