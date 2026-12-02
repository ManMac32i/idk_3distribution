# Scenario 3, location-routing problem solved exactly with Gurobi.
# Chooses which candidate refrigerators to open and the truck routes depot -> refrigerators;
# clients then drive or bike to their refrigerator.


def solve_location_routing_gurobi(problem, candidates):
    """Open refrigerators among the candidates and route the trucks (exact MILP).

    Args:
        problem: Problem3 instance.
        candidates: numpy array (k, 2) of candidate sites in hm (from candidates_grid or candidates_kmeans).

    Returns:
        (solution | None, meta dict), like the other solution methods.
    """
    raise NotImplementedError
