import random

from src import Problem2
from src.solver.scenario2.simulated_annealing import (string_cost, basic_bad_solution,
                                                      swap, relocation, fn_2_opt,
                                                      random_move, calculate_initial_temperature,
                                                      smsa, is_feasible)
from experiments.scenario2 import run_paper_parameters, run_gurobi, plot_results

def test_SA_operators():
    p = Problem2(5, include_tare=True, include_build=False)

    # string_cost: Gurobi optimum of instance 5 as a string (+ one empty trip)
    S_gurobi = [0, 18, 5, 13, 15, 9, 7, 0, 6, 2, 8, 16, 17, 3, 0, 1, 10, 12, 14, 11, 4, 0, 0]
    cost = string_cost(p, S_gurobi, omega=1000)
    print("string_cost Gurobi solution:", round(cost, 2))
    assert abs(cost - 110338.82) < 0.01, f"string_cost: got {cost}, expected 110338.82"

    # basic_bad_solution: one trip per client
    S_bad = basic_bad_solution(p)
    print("basic_bad_solution:", S_bad)
    expected = [0] + [x for k in range(1, p.n_clients() + 1) for x in (k, 0)]
    assert S_bad == expected, f"basic_bad_solution: got {S_bad}, expected {expected}"

    # exchange rules on a small string
    S = [0, 1, 2, 3, 0, 4, 5, 0]
    checks = [
        ("swap(S, 1, 5)", swap(S, 1, 5), [0, 4, 2, 3, 0, 1, 5, 0]),
        ("relocation(S, 1, 3)", relocation(S, 1, 3), [0, 3, 1, 2, 0, 4, 5, 0]),
        ("relocation(S, 3, 1)", relocation(S, 3, 1), [0, 2, 3, 1, 0, 4, 5, 0]),
        ("fn_2_opt(S, 2, 6)", fn_2_opt(S, 2, 6), [0, 1, 5, 4, 0, 3, 2, 0]),
    ]
    print("S:", S)
    for name, got, expected in checks:
        print(f"{name}: {got}")
        assert got == expected, f"{name}: got {got}, expected {expected}"
    assert S == [0, 1, 2, 3, 0, 4, 5, 0], f"S was modified: {S}"
    print("All checks passed")

def test_random_move_temperature():
    p = Problem2(5, include_tare=True, include_build=False)

    # basic_bad_solution: one trip per client
    S_bad = basic_bad_solution(p)
    # random_move and initial temperature on the bad solution of instance 5
    rng = random.Random(0)
    operators = ["swap", "relocation", "2-opt"]
    S_new, o = random_move(S_bad, operators, rng)
    print(f"random_move ({o}): {S_new}")
    assert sorted(S_new) == sorted(S_bad) and S_new[0] == S_new[-1] == 0, f"random_move: invalid string {S_new}"

    T0, S_walk = calculate_initial_temperature(p, S_bad, operators, rng, omega=1000)
    assert sorted(S_walk) == sorted(S_bad), f"initial temperature: invalid string at the end of the walk {S_walk}"
    print("initial temperature:", round(T0, 2))
    assert T0 > 0, f"initial temperature: got {T0}, expected > 0"

def test_smsa():
    p = Problem2(5, include_tare=True, include_build=False)

    # quick run (small parameters): feasible and better than the bad solution
    S_best, H_best = smsa(p, tau=0.9, T_end=1, LevelLoop=500,
                          operators=["swap", "relocation", "2-opt"], omega=1000, seed=0)
    H_bad = string_cost(p, basic_bad_solution(p), omega=1000)
    print("smsa best solution:", S_best)
    print(f"smsa cost: {H_best:.2f} (bad solution {H_bad:.2f}, Gurobi optimum 110338.82)")
    assert is_feasible(p, S_best), f"smsa: solution exceeds the capacity {S_best}"
    assert H_best < H_bad, f"smsa: got {H_best}, expected < {H_bad}"

if __name__ == '__main__':
    # test_SA_operators()
    # test_random_move_temperature()
    # test_smsa()
    # Run paper parameters
    # run_paper_parameters()
    # plot_results()
    # run_gurobi()
    # plot_results(pattern="gurobi", method_name="Gurobi")
    from experiments.gurobi_sc2_performance_analysis import benchmark_gurobi
