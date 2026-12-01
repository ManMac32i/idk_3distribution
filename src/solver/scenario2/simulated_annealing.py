"""String-model-based simulated annealing (SMSA) for scenario 2, from Xiao et al. (2012).

A solution is a string S = [0, trip, 0, trip, 0, ..., 0]: every client appears once and the
zeros (depot) separate the truck trips; two consecutive zeros are an empty trip.

- initial_solution(problem): a simple initial solution (random string, or e.g. Clarke-Wright
  or nearest neighbour respecting the capacity).
- simulated_annealing(problem, ...): the SMSA with the hybrid exchange rule (swap, relocation, 2-opt).
"""

from ...helpers.string_model import string_to_routes

def string_cost(problem, S, omega):
    """Objective H(S) of a string solution

    H(S) = sum of the g of CO2 of every trip (Problem.route_co2)
           + omega * sum over trips of max(trip load - truck capacity, 0)

    Args:
        problem: Problem2 instance (capacity in kg, include_tare, include_build).
        S: string solution, e.g. [0, 3, 1, 0, 0, 2, 0].
        omega: penalty in g of CO2 per kg of load above the truck capacity.

    Returns:
        H(S) in g of CO2 (penalty included).
    """
    routes = string_to_routes(S)
    cost = 0
    penalization = 0
    for r in routes:
        co2, total_load = problem.route_co2(r)
        penalization += max(total_load-problem.capacity, 0)
        cost += co2
    cost += omega * penalization
    return cost

def basic_bad_solution(problem):
    """Trivial initial solution: one trip per client, S = [0, 1, 0, 2, 0, ..., n, 0].

    Always feasible (if no client demand exceeds the truck capacity) but bad.
    It fixes the length of the string for the whole SA: n + 1 zeros, i.e. up to n trips.

    Args:
        problem: Problem2 instance.

    Returns:
        String solution as a list of node labels (0 = depot, 1..n = clients).
    """
    bad_solution = [0]
    for i in range(len(problem.clients)):
        bad_solution += [i+1, 0]
    return bad_solution


# EXCHANGE RULES swap(S, i, j), relocation(S, i, j) and two_opt(S, i, j)

def swap(S, i, j):
    assert i != j, "You can not swap the client with itself. There is no change"
    S_new = S.copy()
    S_new[i], S_new[j] = S[j], S[i]
    return S_new

def relocation(S, i, j):
    assert i != j, "You can not relocate the client with itself. There is no change"
    S_new = S.copy()
    S_new[i] = S[j]
    if i < j:
        for h in range(i+1, j+1):
            S_new[h] = S[h-1]
    else:
        for h in range(j, i):
            S_new[h] = S[h+1]
    return S_new

def fn_2_opt(S, i, j):
    assert i < j, "For the function 2-opt, the first index should be lower than the second, to avoid simmetric operations"
    S_new = S.copy()
    for h in range(i, j+1):
        S_new[h] = S[i + j - h]
    return S_new

