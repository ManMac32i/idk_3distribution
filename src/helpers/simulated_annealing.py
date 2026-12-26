"""Main loop of the string-model-based simulated annealing (SMSA) of Xiao et al. (2012), shared by scenarios 2 and 3.

The loop knows nothing about the problem: each scenario passes its own functions.
- cost(S): objective H(S) of the solution S.
- random_move(S, operators, rng, weights): (new solution, name of the operator used). It must not modify S.
- is_feasible(S): True if S can be kept as the best solution.
A solution S can be any object with a copy() method.
"""
import random
import math
from tqdm import tqdm

def calculate_initial_temperature(S, cost, random_move, operators, rng, num_neighbours=1000):
    """Initial temperature T0: maximum |H(S_new) - H(S)| over a random walk of num_neighbours moves from S.

    Returns:
        (T0, solution at the end of the walk).
    """
    H = cost(S)
    max_diff = 0
    for _ in range(num_neighbours):
        S_new, _ = random_move(S, operators, rng)
        H_new = cost(S_new)
        max_diff = max(max_diff, abs(H_new - H))
        S, H = S_new, H_new  # the neighbour becomes the incumbent
    return max_diff, S

def smsa(S0, P, cost, random_move, is_feasible, operators, tau, T_end, LevelLoop, seed=23, verbose=False, title="SMSA"):
    """Run the SMSA from the initial solution S0.

    After each temperature level the probability of each operator is updated to 0.1 + 0.7 * its share of the successes
    of the level. A success is an accepted move that changes the cost: null moves are accepted but not counted.

    Args:
        S0: initial solution.
        P: initial probability distribution (array or list) for choice of operators.
        cost, random_move, is_feasible: functions of the scenario (see the top of this file).
        operators: list of names of the operators random_move can choose from.
        tau: cooling rate. T_end: final temperature. LevelLoop: number of moves per temperature level.
        title: text printed at the beginning if verbose.

    Returns:
        (best solution, its cost, T0).
    """
    rng = random.Random(seed)
    T0, S = calculate_initial_temperature(S0.copy(), cost, random_move, operators, rng)
    if T0 == 0:  # no move changes the cost: nothing to optimise
        print(f"{title}, seed {seed}: T0={T0:.2f}: nothing to optimize, skipping")
        return S0.copy(), cost(S0), T0
    T = T0
    H = cost(S)

    S_best = S0.copy()
    H_best = cost(S0)

    n_levels = max(1, math.ceil(math.log(T_end / T0) / math.log(tau)))
    if verbose:
        print(f"{title}, seed {seed}: T0={T0:.2f}, {n_levels} levels x {LevelLoop} moves, "
              f"initial cost {H_best:.2f} g")
    progress = tqdm(total=n_levels, unit="level", disable=not verbose)

    while T > T_end:
        T = T * tau
        successes = [0] * len(operators)
        for _ in range(LevelLoop):
            S_new, o = random_move(S, operators, rng, P)
            H_new = cost(S_new)
            delta_H = H_new - H
            if delta_H <= 0 or rng.random() < math.exp(-delta_H / T):
                S, H = S_new, H_new
                if abs(delta_H) > 1e-9:  # null moves are accepted but are not successes
                    successes[operators.index(o)] += 1
                if H < H_best and is_feasible(S):
                    S_best, H_best = S.copy(), H
        if sum(successes) > 0:
            P = [0.1 + 0.7 * s / sum(successes) for s in successes]
        progress.update(1)
        progress.set_postfix_str(f"T={T:.2f} best={H_best:.2f} g "
                                 + " ".join(f"{o}={p:.2f}" for o, p in zip(operators, P)))

    progress.close()
    return S_best, H_best, T0
