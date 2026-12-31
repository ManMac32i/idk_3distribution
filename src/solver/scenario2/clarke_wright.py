import time

from ...helpers.string_model import string_to_routes, string_to_arcs

def flower_routes(problem):
    """Trivial initial solution: one trip per client, S = [0, 1, 0, 2, 0, ..., n, 0].

    Always feasible (if no client demand exceeds the truck capacity) but bad.
    It fixes the length of the string for the whole SA: n + 1 zeros, i.e. up to n trips.

    Args:
        problem: Problem2 instance.

    Returns:
        String solution as a list of node labels (0 = depot, 1..n = clients).
    """
    solution = [0]
    for i in range(len(problem.clients)):
        solution += [i+1, 0]
    return solution

def merge_saving(problem, route_i, route_j):
    """Best saving (g of CO2) of merging two routes, trying both orders (route_i first or route_j first).

    Saving = CO2 of the two separate routes minus CO2 of the merged route.
    The order matters because the load of the truck decreases along the route.

    Args:
        problem: Problem2 instance, with distance_matrix_km already calculated.
        route_i: first route, with the depot
        route_j: second route, with the depot

    Returns:
        (saving, first_better):
        - saving: g of CO2 saved with the best order (negative if merging is worse),
          or -inf if the merged load exceeds the truck capacity.
        - first_better: True if the best order is route_i then route_j, False if it is route_j then route_i.
    """
    # 1. Load (kg) of each route: load_i, load_j (problem.demands_kg)
    load_i = sum([problem.demands_kg[node] for node in route_i])
    load_j = sum([problem.demands_kg[node] for node in route_j])

    # 2. If both loads together exceed problem.capacity, the merge is not allowed: return -inf
    if load_i + load_j > problem.capacity:
        return float("-inf"), True

    # 3. Cost of the routes separated
    cost_i = problem.route_co2(route_i)[0]
    cost_j = problem.route_co2(route_j)[0]
    initial_total_cost = cost_i + cost_j

    join_i_first = route_i[:-1] + route_j[1:]
    join_j_first = route_j[:-1] + route_i[1:]

    cost_i_first = problem.route_co2(join_i_first)[0]
    cost_j_first = problem.route_co2(join_j_first)[0]

    cost_join = min(cost_i_first, cost_j_first)
    first_better = cost_i_first <= cost_j_first

    return initial_total_cost - cost_join, first_better

def clarke_wright(problem):
    """Clarke and Wright heuristic: start with one route per client and merge routes while the CO2 decreases.

    At each iteration only the best merge is done. The savings are stored, and after a merge only the ones
    of the merged route are calculated again (the other routes have not changed).

    Args:
        problem: Problem2 instance.

    Returns:
        List of routes, each one with the depot. e.g. [[0, 3, 1, 0], [0, 2, 0]].
    """
    # 1. Calculate the distance matrix of the problem (only once, merge_saving uses it many times)
    problem.calculate_distance_matrix_km()

    # 2. Initial routes: one per client, [[0, 1, 0], [0, 2, 0], ..., [0, n, 0]]
    routes = string_to_routes(flower_routes(problem))

    # 3. Savings of every pair of routes i < j: savings[(i, j)] = (saving, first_better)
    #    Only the positive ones are stored, the others would never be chosen
    savings = {}
    for i in range(len(routes)):
        for j in range(i + 1, len(routes)):
            saving, first_better = merge_saving(problem, routes[i], routes[j])
            if saving > 0:
                savings[(i, j)] = (saving, first_better)

    # 4. Repeat until no merge reduces the CO2
    while savings:
        # a. Best pair of routes
        i, j = max(savings, key=lambda pair: savings[pair][0])
        first_better = savings[(i, j)][1]

        # b. Merge them in position i, without the depot in the middle
        if first_better:
            routes[i] = routes[i][:-1] + routes[j][1:]
        else:
            routes[i] = routes[j][:-1] + routes[i][1:]
        # position j is left empty (not removed), so the other routes keep their position
        routes[j] = None

        # c. The savings of the pairs with route i or route j are not valid anymore
        savings = {pair: value for pair, value in savings.items() if i not in pair and j not in pair}

        # d. Calculate again only the savings of the merged route with the other routes
        for k in range(len(routes)):
            if k == i or routes[k] is None:
                continue
            first, second = min(i, k), max(i, k)
            saving, first_better = merge_saving(problem, routes[first], routes[second])
            if saving > 0:
                savings[(first, second)] = (saving, first_better)

    # 5. Return the routes, without the empty positions
    return [route for route in routes if route is not None]

def routes_to_string(routes):
    # [[0, 3, 1, 0], [0, 2, 0]] -> [0, 3, 1, 0, 2, 0]
    S = [0]
    for route in routes:
        S += route[1:]
    return S

def clarke_wright_string(problem, spare_trips=2):
    """Clarke and Wright solution as a string, to use it as initial solution of the SMSA.

    The length of the string is fixed during the SMSA, so spare_trips empty trips (extra zeros at the end)
    are added to let it use more trucks than Clarke and Wright.
    """
    return routes_to_string(clarke_wright(problem)) + [0] * spare_trips

def solve_clarke_wright(problem):
    """Run Clarke and Wright and return the solution in the common format of scenario 2.

    Returns:
        (solution, meta):
        - solution: DataFrame i, j, q (q in tonnes), see string_to_arcs.
        - meta: dict of metadata written at the top of the results CSV.
    """
    start = time.time()
    routes = clarke_wright(problem)
    runtime = time.time() - start

    meta = {
        "instance":      problem.instance,
        "method":        "clarke_wright",
        "include_tare":  problem.include_tare,
        "include_build": problem.include_build,
        "runtime":       round(runtime, 2),
        "obj_val_g":     round(float(sum(problem.route_co2(route)[0] for route in routes)), 2),
        "n_trips":       len(routes),
    }
    return string_to_arcs(problem, routes_to_string(routes)), meta
