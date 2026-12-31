import time

import numpy as np

from ...helpers.co2_calculation import get_co2
from ...helpers.string_model import string_to_arcs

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

def clarke_wright(problem):
    """Clarke and Wright heuristic: start with one route per client and merge routes while the CO2 decreases.

    At each iteration only the best merge is done. The savings are stored in a matrix, and after a merge only
    the ones of the merged route are calculated again (the other routes have not changed).

    Saving of doing route i and then route j in the same trip (a = last client of i, b = first client of j):
        co2_empty * (d(a,0) + d(0,b) - d(a,b))                the truck does a -> b, not a -> 0 and 0 -> b
        + co2_kg * load_j * (d(0,b) - d(a,b) - length_i)      the load of j now travels along i until a
    It is the CO2 of the two separate routes minus the CO2 of the merged route, without going through the routes.

    Args:
        problem: Problem2 instance.

    Returns:
        List of routes, each one with the depot. e.g. [[0, 3, 1, 0], [0, 2, 0]].
    """
    problem.calculate_distance_matrix_km()
    d = problem.distance_matrix_km
    n = problem.n_clients()

    # g of CO2 per km of the empty truck, and extra g per km for each kg of load
    co2_empty = get_co2(1, 0, "truck", problem.include_tare, problem.include_build)
    co2_kg = get_co2(1, 1, "truck", problem.include_tare, problem.include_build) - co2_empty

    # 1. Initial routes: one per client (without the depot, it is added at the end)
    #    For each route: first and last client, load (kg) and length (km from the depot to the last client)
    routes = [[client] for client in range(1, n + 1)]
    first = np.arange(1, n + 1)
    last = np.arange(1, n + 1)
    load = problem.demands_kg[1:].copy()
    length = d[0, 1:].copy()
    active = np.ones(n, dtype=bool)  # False when the route has been merged into another one

    def merge_saving(i, j):
        # saving of route i then route j; one of them can be an array of routes
        a, b = last[i], first[j]
        saving = (co2_empty * (d[a, 0] + d[0, b] - d[a, b])
                  + co2_kg * load[j] * (d[0, b] - d[a, b] - length[i]))
        allowed = active[i] & active[j] & (load[i] + load[j] <= problem.capacity) & (i != j)
        return np.where(allowed, saving, -np.inf)

    # 2. savings[i, j] = saving of route i then route j (-inf if not allowed). Not symmetric: the order matters
    every_route = np.arange(n)
    savings = np.empty((n, n))
    for i in range(n):
        savings[i, :] = merge_saving(i, every_route)

    # best merge of each row, to not look for the maximum in the whole matrix at each iteration
    best_j = savings.argmax(axis=1)
    best_saving = savings[every_route, best_j]

    while True:
        # a. Best pair of routes. Stop when no merge reduces the CO2
        i = best_saving.argmax()
        j = best_j[i]
        if best_saving[i] <= 0:
            break

        # b. Merge them in position i (length first, it uses the old last client of i)
        length[i] += d[last[i], first[j]] + length[j] - d[0, first[j]]
        routes[i] += routes[j]
        last[i] = last[j]
        load[i] += load[j]
        active[j] = False

        # c. Route j does not exist anymore, and the savings of the merged route have changed
        savings[j, :] = -np.inf
        savings[:, j] = -np.inf
        savings[i, :] = merge_saving(i, every_route)
        savings[:, i] = merge_saving(every_route, i)

        # d. Update the best merge of each row
        #    rows where the new saving with route i is better than their best one
        better = savings[:, i] > best_saving
        best_j[better] = i
        best_saving[better] = savings[better, i]
        #    rows i and j, and rows whose best merge was with i or j: look for the maximum again
        again = (best_j == i) | (best_j == j)
        again[[i, j]] = True
        best_j[again] = savings[again].argmax(axis=1)
        best_saving[again] = savings[again, best_j[again]]

    # 3. Return the routes that still exist, with the depot
    return [[0] + routes[i] + [0] for i in range(n) if active[i]]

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
        "runtime":       round(runtime, 4),
        "obj_val_g":     round(float(sum(problem.route_co2(route)[0] for route in routes)), 2),
        "n_trips":       len(routes),
    }
    return string_to_arcs(problem, routes_to_string(routes)), meta
