from src import Problem2
from src.solver.scenario2.simulated_annealing import (string_cost, basic_bad_solution,
                                                      swap, relocation, fn_2_opt)

if __name__ == '__main__':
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
