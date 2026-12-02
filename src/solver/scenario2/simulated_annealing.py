"""String-model-based simulated annealing (SMSA) for scenario 2, from Xiao et al. (2012).

A solution is a string S = [0, trip, 0, trip, 0, ..., 0]: every client appears once and the
zeros (depot) separate the truck trips; two consecutive zeros are an empty trip.

- initial_solution(problem): a simple initial solution (random string, or e.g. Clarke-Wright
  or nearest neighbour respecting the capacity).
- simulated_annealing(problem, ...): the SMSA with the hybrid exchange rule (swap, relocation, 2-opt).
"""

from ...helpers.string_model import string_to_routes
import random
import math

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
    assert i < j, "For the function 2-opt, the first index should be lower than the second, to avoid symmetric operations"
    S_new = S.copy()
    for h in range(i, j+1):
        S_new[h] = S[i + j - h]
    return S_new


# FINDING NEIGHBOURS

OPERATORS = {
    "swap": swap,
    "relocation": relocation,
    "2-opt": fn_2_opt
}

def random_move(S, operators, rng, weights=None):
    """Apply one exchange rule, chosen at random, on two random positions of S.

    Positions are drawn in 1 .. len(S)-2, so the first and last zeros never move.

    Args:
        S: string solution.
        operators: list of names of OPERATORS to choose from.
        rng: random.Random generator.
        weights: probability of each operator (None = uniform).

    Returns:
        (new string, name of the operator used).
    """
    o = rng.choices(operators, weights=weights)[0]
    i, j = rng.sample(range(1, len(S) - 1), 2)
    if o == '2-opt' and i > j:
        i, j = j, i
    return OPERATORS[o](S, i, j), o

def calculate_initial_temperature(problem, S, operators, rng, omega, num_neighbours=1000):
    """Initial temperature T0: maximum |H(S_new) - H(S)| over num_neighbours random neighbours of S.

    Args:
        problem: Problem2 instance.
        S: initial string solution.
        operators: list of names of OPERATORS to choose from.
        rng: random.Random generator.
        omega: penalty in g of CO2 per kg of load above the truck capacity.
        num_neighbours: number of random moves of the walk (default 1000).

    Returns:
        (T0 in g of CO2, incumbent string at the end of the walk).
    """
    cost = string_cost(problem, S, omega)
    max_diff = 0
    for _ in range(num_neighbours):
        newS, _ = random_move(S, operators, rng)
        new_cost = string_cost(problem, newS, omega)
        diff_cost = abs(new_cost - cost)
        max_diff = diff_cost if diff_cost>max_diff else max_diff
        S, cost = newS, new_cost  # the neighbour becomes the incumbent
    return max_diff, S

# ALGORITHM SMSA

INITIAL_SOLUTION_METHODS = {
    "bad": basic_bad_solution
}

def is_feasible(problem, S):
    for r in string_to_routes(S):
        if sum(problem.demands_kg[node] for node in r) > problem.capacity:
            return False
    return True

def smsa(problem, tau, T_end, LevelLoop, operators, omega = 999, method = 'bad', seed = 23):
    problem.calculate_distance_matrix_km()
    rng = random.Random(seed)
    S0 = INITIAL_SOLUTION_METHODS[method](problem)
    S = S0.copy()
    T0, S = calculate_initial_temperature(problem, S, operators, rng, omega, num_neighbours=1000)
    T = T0
    H = string_cost(problem, S, omega)

    S_best = S0.copy()
    H_best = string_cost(problem, S0, omega)

    P = [1/len(operators)] * len(operators)

    while T > T_end:
        T = T * tau
        successes = [0] * len(operators)
        for k in range(LevelLoop):
            S_new, o = random_move(S, operators, rng, P)
            H_new = string_cost(problem, S_new, omega)
            delta_H = H_new - H
            if delta_H <= 0 or rng.random() < math.exp(-delta_H / T):
                S, H = S_new, H_new
                successes[operators.index(o)] += 1
                if H < H_best and is_feasible(problem, S):
                    S_best, H_best = S.copy(), H
        if sum(successes) > 0:
            P = [0.1 + 0.7 * s / sum(successes) for s in successes]

    return S_best, H_best
