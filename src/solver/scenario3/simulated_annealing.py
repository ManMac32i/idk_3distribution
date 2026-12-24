"""Simulated annealing (SMSA) for scenario 3. The loop is the one of scenario 2, in helpers/simulated_annealing.py.

A solution is S = [routing_string, assigned_refrigerators]:
- routing_string: array [0, route, 0, route, 0, ..., 0] of the open refrigerators (0 = depot);
- assigned_refrigerators: refrigerator label of each client (0 = depot).
"""
import time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from ..scenario2.simulated_annealing import swap, fn_2_opt, relocation
from ...helpers.configuration import HM_PER_KM
from ...helpers.string_model import string_to_routes
from ...helpers import simulated_annealing as sa
from .clarke_wright import (assign_closest_refrigerator, get_flower_routes,
                            apply_clarke_wright_modified, clients_co2, route_co2, fridge_co2)

def routes_to_strings(routes):
    # [[3, 1], [2]] -> [0, 3, 1, 0, 2, 0]
    return np.array([0] + [node for r in routes for node in r + [0]], dtype=int)

def get_refrigerators_demand(problem, assigned_refrigerators):
    # kg assigned to each candidate (position 0 = clients going to the depot)
    return np.bincount(assigned_refrigerators,
                       weights=problem.demands_kg[1:],
                       minlength=len(problem.candidates_coords))

def basic_bad_solution(problem):
    """Trivial initial solution:
    - each client assigned to the closest refrigerator that doesn't exceed truck capacity
    - one trip per open refrigerator, S = [0, 1, 0, 2, 0, ..., n, 0].

    Always feasible (the load of a trip is the demand of its only refrigerator) but bad.

    Args:
        problem: Problem3 instance, with the candidates loaded.

    Returns:
        Solution S = [routing_string, assigned_refrigerators].
    """
    assigned_refrigerators, refrigerators_demand = assign_closest_refrigerator(problem, problem.candidates_coords)
    flower_routes, _ = get_flower_routes(refrigerators_demand)
    return [routes_to_strings(flower_routes), assigned_refrigerators]

def get_clarke_wright_with_closest_assignment_sol(problem):
    """
    Clarke&Wright initial solution: modified clarke & wright algorithm applied to basic bad solution.
    Same arguments and output as basic_bad_solution.
    """
    assigned_refrigerators, refrigerators_demand = assign_closest_refrigerator(problem, problem.candidates_coords)
    routes, _ = apply_clarke_wright_modified(problem.candidates_coords, refrigerators_demand, problem.capacity,
                                             problem.include_tare, problem.include_build)
    return [routes_to_strings(routes), assigned_refrigerators]

# radius of the neighbourhood of a refrigerator (exchange_status) or of a client (add)
NEIGHBOURS_RADIUS = 3 #km

# OPERATORS: they receive S = [routing_string, assigned_refrigerators] and return a new S, without modifying the
# original one (the move can be rejected). If the move is not possible they return S unchanged.

def move_refrigerator(problem, S, rng):
    """
    Effectively move a random open refrigerator by replacing it, in the same position of its route, with a random
    closed one among closeby candidates (i.e. at a distance at most NEIGHBOURS_RADIUS).
    Open refrigerators cannot be moved to depot (otherwise it would be an elimination)
    Reassign clients to the closest open refrigerator keeping the routing solution feasible, then close the
    refrigerators left without clients.
    """
    routing_string = S[0]
    open_refrigerators = np.unique(routing_string[routing_string != 0])
    all_refrigerators = np.arange(len(problem.candidates_coords))
    closed_refrigerators = np.delete(all_refrigerators, np.append(open_refrigerators, 0))  # cannot swap with depot
    if len(open_refrigerators) == 0 or len(closed_refrigerators) == 0:
        return S

    i = rng.choice(open_refrigerators)
    distances = cdist(problem.candidates_coords[[i]], problem.candidates_coords[closed_refrigerators])[0] / HM_PER_KM
    closest_refrigerators = closed_refrigerators[distances <= NEIGHBOURS_RADIUS]
    if len(closest_refrigerators) == 0:
        return S
    j = rng.choice(closest_refrigerators)

    routing_string = np.where(routing_string == i, j, routing_string)
    assigned_refrigerators = assign_closest_open_refrigerator(problem, routing_string)
    routing_string = remove_unused_refrigerators(routing_string, assigned_refrigerators)
    return [routing_string, assigned_refrigerators]

def eliminate(problem, S, rng):
    """
    Close a random open refrigerator. If it was the only one of its route, the route is removed too.
    Reassign clients to the closest open refrigerator keeping the routing solution feasible, then close the
    refrigerators left without clients.
    """
    routing_string = S[0]
    open_refrigerators = np.unique(routing_string[routing_string != 0])
    if len(open_refrigerators) == 0:
        return S

    i = rng.choice(open_refrigerators)
    where_i = np.flatnonzero(routing_string == i)[0]
    is_direct_route = routing_string[where_i - 1] == 0 and routing_string[where_i + 1] == 0
    indices_to_remove = [where_i]
    if is_direct_route:
        indices_to_remove.append(where_i + 1)
    routing_string = np.delete(routing_string, indices_to_remove)
    assigned_refrigerators = assign_closest_open_refrigerator(problem, routing_string)
    routing_string = remove_unused_refrigerators(routing_string, assigned_refrigerators)
    return [routing_string, assigned_refrigerators]

def add(problem, S, rng):
    """
    Choose a random route and open a random closed refrigerator among the candidates close to at least one
    client of the route (i.e. at a distance at most NEIGHBOURS_RADIUS).
    The new refrigerator is inserted in the route where the truck detour is the shortest.
    The clients going to the depot count as a route too: there the new refrigerator gets its own truck route.
    Reassign clients to the closest open refrigerator keeping the routing solution feasible, then close the
    refrigerators left without clients (possibly the new one: in that case the solution doesn't change).
    """
    routing_string, assigned_refrigerators = S
    routes = [r[1:-1] for r in string_to_routes(routing_string)]
    if np.any(assigned_refrigerators == 0):
        routes.append([0])  # clients going to the depot
    route = routes[rng.randrange(len(routes))]

    route_clients = np.flatnonzero(np.isin(assigned_refrigerators, route))
    distances = cdist(problem.coords_hm[1:][route_clients], problem.candidates_coords) / HM_PER_KM
    distances[:, 0] = np.inf  # the depot is not a refrigerator to open
    neighbours = np.flatnonzero((distances <= NEIGHBOURS_RADIUS).any(axis=0))
    closed_neighbours = np.setdiff1d(neighbours, routing_string)  # the string contains the depot and the open ones
    if len(closed_neighbours) == 0:
        return S
    new_refrigerator = rng.choice(closed_neighbours)

    if route == [0]:
        routing_string = np.append(routing_string, [new_refrigerator, 0])
    else:
        # detour of the truck for each arc of the route (depot -> first, ..., last -> depot)
        start = np.flatnonzero(routing_string == route[0])[0]
        stops = problem.candidates_coords[[0] + route + [0]]
        to_new = np.linalg.norm(stops - problem.candidates_coords[new_refrigerator], axis=1)
        detours = to_new[:-1] + to_new[1:] - np.linalg.norm(stops[1:] - stops[:-1], axis=1)
        routing_string = np.insert(routing_string, start + np.argmin(detours), new_refrigerator)
    assigned_refrigerators = assign_closest_open_refrigerator(problem, routing_string)
    routing_string = remove_unused_refrigerators(routing_string, assigned_refrigerators)
    return [routing_string, assigned_refrigerators]

def swap_satellites(problem, S, rng):
    routing_string, assigned_refrigerators = S
    if len(routing_string) < 4:  # fewer than two positions to exchange
        return S
    i, j = rng.sample(range(1, len(routing_string) - 1), 2)
    return [swap(routing_string, i, j), assigned_refrigerators]

def relocation_satellites(problem, S, rng):
    routing_string, assigned_refrigerators = S
    if len(routing_string) < 4:
        return S
    i, j = rng.sample(range(1, len(routing_string) - 1), 2)
    return [relocation(routing_string, i, j), assigned_refrigerators]

def fn_2_opt_satellites(problem, S, rng):
    routing_string, assigned_refrigerators = S
    if len(routing_string) < 4:
        return S
    i, j = sorted(rng.sample(range(1, len(routing_string) - 1), 2))
    return [fn_2_opt(routing_string, i, j), assigned_refrigerators]

def assign_closest_open_refrigerator(problem, routing_string):
    """
    Given:
    - a scenario3 instance
    - a routing string: its nodes are the open refrigerators, its zeros separate the truck routes
    Assign each client (by decreasing demand) to the closest open refrigerator whose route has enough capacity left.
    The depot is always open and has no capacity limit.
    Ties (same demand or same distance) are broken as in assign_closest_refrigerator: reassigning the clients of an
    initial solution without moving any refrigerator changes nothing.
    Return
    - assigned_refrigerators: 1d array of length n_clients with the assigned refrigerator label for each client
    """
    client_demands = problem.demands_kg[1:]
    open_refrigerators = np.unique(routing_string)  # the depot (0) is always in the string

    # residual_capacity[k] = kg still free on route k; the last position is the depot
    routes = string_to_routes(routing_string)
    residual_capacity = np.full(len(routes) + 1, float(problem.capacity))
    residual_capacity[-1] = np.inf
    route_of_refrigerator = np.full(len(problem.candidates_coords), len(routes))
    for k, route in enumerate(routes):
        route_of_refrigerator[route[1:-1]] = k

    distances = cdist(problem.coords_hm[1:], problem.candidates_coords[open_refrigerators]) / HM_PER_KM
    closest_open_refrigerators = open_refrigerators[np.argsort(distances, axis=1, kind="stable")]

    assigned_refrigerators = np.zeros(len(client_demands), dtype=int)
    for c in np.argsort(client_demands, descending=True):
        for refrigerator in closest_open_refrigerators[c]:
            k = route_of_refrigerator[refrigerator]
            if client_demands[c] <= residual_capacity[k]:
                assigned_refrigerators[c] = refrigerator
                residual_capacity[k] -= client_demands[c]
                break

    return assigned_refrigerators

def remove_unused_refrigerators(routing_string, assigned_refrigerators):
    """
    Given:
    - a routing string
    - assigned_refrigerators: 1d array of length n_clients with the assigned refrigerator label for each client
    Return the routing string without the refrigerators that have no clients and without the empty routes
    (consecutive zeros). The order of the other refrigerators doesn't change.
    """
    routing_string = routing_string[np.isin(routing_string, np.append(assigned_refrigerators, 0))]
    is_repeated_zero = (routing_string[1:] == 0) & (routing_string[:-1] == 0)
    routing_string = routing_string[np.append(True, ~is_repeated_zero)]
    return routing_string

INITIAL_SOLUTION_METHODS = {
    "bad": basic_bad_solution,
    "clarke_wright_closest_refrigerator": get_clarke_wright_with_closest_assignment_sol
}

OPERATORS = {
    "swap": swap_satellites,
    "relocation": relocation_satellites,
    "2-opt": fn_2_opt_satellites,
    'exchange_status': move_refrigerator,
    'eliminate': eliminate,
    'add': add
}

def is_feasible(problem, S):
    """True if the load of every truck route of S is within the truck capacity."""
    routing_string, assigned_refrigerators = S
    refrigerators_demand = get_refrigerators_demand(problem, assigned_refrigerators)
    for r in string_to_routes(routing_string):
        if refrigerators_demand[r[1:-1]].sum() > problem.capacity:
            return False
    return True

def string_cost(problem, S, omega, refr_distance_matrix):
    """Objective H(S) of a solution S = [routing_string, assigned_refrigerators]

    H(S) = g of CO2 of the clients (clients_co2)
           + g of CO2 of every truck route (route_co2)
           + g of CO2 of refrigerators emissions (fridge_co2)
           + omega * sum over routes of max(route load - truck capacity, 0)
    Without the penalty (last term) it is the same value as calculate_emissions.

    Args:
        problem: Problem3 instance, with the candidates loaded.
        S: solution [routing_string, assigned_refrigerators].
        omega: penalty in g of CO2 per kg of load above the truck capacity.
        refr_distance_matrix: km between every pair of candidates (row/column 0 = depot).

    Returns:
        H(S) in g of CO2 (penalty included).
    """
    routing_string, assigned_refrigerators = S
    refrigerators_demand = get_refrigerators_demand(problem, assigned_refrigerators)
    cost = clients_co2(problem, problem.candidates_coords, assigned_refrigerators) + fridge_co2(problem)
    penalization = 0
    for r in string_to_routes(routing_string):
        route = r[1:-1]  # without the depot
        cost += route_co2(route, refrigerators_demand, refr_distance_matrix, problem.include_tare, problem.include_build)
        penalization += max(refrigerators_demand[route].sum() - problem.capacity, 0)
    cost += omega * penalization
    return cost

def random_move(problem, S, operators, rng, weights=None):
    """Apply one of the operators, chosen at random (weights = probability of each one, None = uniform).

    Returns:
        (new solution, name of the operator used).
    """
    o = rng.choices(operators, weights=weights)[0]
    return OPERATORS[o](problem, S, rng), o

def smsa(problem, S0, tau, T_end, LevelLoop, operators, omega=1000, seed=23, verbose=False):
    """Run the SMSA from S0 with the given operators (location or routing ones). Returns (S_best, H_best, T0)."""
    P = [1 / len(operators)] * len(operators)
    refr_distance_matrix = cdist(problem.candidates_coords, problem.candidates_coords) / HM_PER_KM
    return sa.smsa(S0=S0,
                   P=P,
                   cost=lambda S: string_cost(problem, S, omega, refr_distance_matrix),
                   random_move=lambda S, *args: random_move(problem, S, *args),
                   is_feasible=lambda S: is_feasible(problem, S),
                   operators=operators, tau=tau, T_end=T_end, LevelLoop=LevelLoop, seed=seed,
                   verbose=verbose, title=f"SMSA instance {problem.instance}")

def string_to_arcs(problem, S):
    """Truck arcs of a solution S = [routing_string, assigned_refrigerators], in the format of save_solution_csv.

    Returns:
        DataFrame with columns i, j, q: one row per arc used, q = load on the arc in kg
        (the truck leaves the depot full and the load decreases after each refrigerator).
    """
    routing_string, assigned_refrigerators = S
    refrigerators_demand = get_refrigerators_demand(problem, assigned_refrigerators)
    arcs = []
    for r in string_to_routes(routing_string):
        load = refrigerators_demand[r[1:-1]].sum()
        for a, b in zip(r[:-1], r[1:]):
            arcs.append([a, b, load])
            load -= refrigerators_demand[b]
    return pd.DataFrame(arcs, columns=['i', 'j', 'q'])

def solve_sa(problem,
             S0,
             tau,
             T_end,
             LevelLoop,
             operators,
             omega=1000,
             seed=23,
             verbose=False):
    """Run the SMSA from S0 and return the best solution found with its metadata.

    Args:
        problem: Problem3 instance, with the candidates loaded.
        S0: initial solution [routing_string, assigned_refrigerators].
        tau: cooling rate. T_end: final temperature. LevelLoop: number of moves per temperature level.
        operators: names of the OPERATORS to use (location, routing or both).
        omega: penalty in g of CO2 per kg of load above the truck capacity.

    Returns:
        (solution, meta):
        - solution: list [routing_string, assigned_refrigerators]
        - meta: dict of metadata written at the top of the results CSV.
    """
    start = time.time()
    S_best, H_best, T0 = smsa(problem, S0, tau, T_end, LevelLoop, operators, omega, seed, verbose)
    runtime = time.time() - start

    meta = {
        "instance":         problem.instance,
        "method":           "smsa",
        "operators":        " ".join(operators),
        "tau":              tau,
        "T_end":            T_end,
        "LevelLoop":        LevelLoop,
        "omega":            omega,
        "seed":             seed,
        "T0":               round(float(T0), 2),
        "runtime":          round(runtime, 2),
        "obj_val_g":        round(float(H_best), 2),
        "n_trips":          len(string_to_routes(S_best[0])),
    }

    return S_best, meta
