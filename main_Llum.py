import random
import time

from src import Problem2
from src.solver.scenario2.simulated_annealing import (string_cost,
                                                      swap, relocation, fn_2_opt,
                                                      random_move, calculate_initial_temperature,
                                                      smsa, is_feasible)
from src.solver.scenario2.clarke_wright import flower_routes, clarke_wright
from experiments.scenario2 import run_paper_parameters, run_gurobi, plot_results
from src import Problem, Problem3
from src.solver.scenario3.candidates_grid import grid_candidates

def test_SA_operators():
    p = Problem2(5, include_tare=True, include_build=True)

    # string_cost: Gurobi solution of instance 5 as a string (+ one empty trip), truck tare 100 kg
    # (results/scenario2/truckTare_100/gurobi_instance_5.csv)
    S_gurobi = [0, 1, 10, 12, 14, 0, 3, 0, 4, 11, 0, 5, 15, 0, 6, 2, 7, 9, 0, 8, 16, 17, 0, 18, 13, 0, 0]
    cost = string_cost(p, S_gurobi, omega=1000)
    print("string_cost Gurobi solution:", round(cost, 2))
    assert abs(cost - 27162.34) < 0.01, f"string_cost: got {cost}, expected 27162.34"

    # flower_routes: one trip per client
    S_bad = flower_routes(p)
    print("flower_routes:", S_bad)
    expected = [0] + [x for k in range(1, p.n_clients() + 1) for x in (k, 0)]
    assert S_bad == expected, f"flower_routes: got {S_bad}, expected {expected}"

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

    # flower_routes: one trip per client
    S_bad = flower_routes(p)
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
    S_best, H_best, T0 = smsa(p, tau=0.9, T_end=1, LevelLoop=500,
                          operators=["swap", "relocation", "2-opt"], omega=1000, seed=0)
    H_bad = string_cost(p, flower_routes(p), omega=1000)
    print("smsa best solution:", S_best)
    print(f"smsa cost: {H_best:.2f} (bad solution {H_bad:.2f})")
    assert is_feasible(p, S_best), f"smsa: solution exceeds the capacity {S_best}"
    assert H_best < H_bad, f"smsa: got {H_best}, expected < {H_bad}"

def test_clarke_wright():
    # compared with the flower solution (one trip per client), where clarke_wright starts
    for instance in (1, 3, 5):
        p = Problem2(instance, include_tare=True, include_build=True)
        routes = clarke_wright(p)
        cost = sum(p.route_co2(r)[0] for r in routes)
        flower_cost = sum(p.route_co2([0, client, 0])[0] for client in range(1, p.n_clients() + 1))
        print(f"clarke_wright instance {instance}: {cost:.2f} g (flower {flower_cost:.2f} g), {len(routes)} routes")

        clients = sorted(node for r in routes for node in r if node != 0)
        assert clients == list(range(1, p.n_clients() + 1)), "clarke_wright: clients missing or repeated"
        assert all(p.route_co2(r)[1] <= p.capacity for r in routes), "clarke_wright: route over the capacity"
        assert cost < flower_cost, f"clarke_wright: got {cost}, not better than the flower {flower_cost}"

def test_clarke_wright_all(instances=(2, 4, 6, 7, 8, 9, 10, 11, 12)):
    # instances not tested in test_clarke_wright; 11 and 12 have 3000 and 4000 clients
    # compared with the flower solution (one trip per client), where clarke_wright starts
    for instance in instances:
        p = Problem2(instance, include_tare=True, include_build=True)
        print(f"clarke_wright instance {instance} ({p.n_clients()} clients)...", flush=True)
        start = time.time()
        routes = clarke_wright(p)
        runtime = time.time() - start
        cost = sum(p.route_co2(r)[0] for r in routes)
        flower_cost = sum(p.route_co2([0, client, 0])[0] for client in range(1, p.n_clients() + 1))
        print(f"    {cost:.2f} g (flower {flower_cost:.2f} g), {len(routes)} routes, {runtime:.1f} s", flush=True)

        clients = sorted(node for r in routes for node in r if node != 0)
        assert clients == list(range(1, p.n_clients() + 1)), "clarke_wright: clients missing or repeated"
        assert all(p.route_co2(r)[1] <= p.capacity for r in routes), "clarke_wright: route over the capacity"
        assert cost < flower_cost, f"clarke_wright: got {cost}, not better than the flower {flower_cost}"

def test_grid_candidates():
    size_km = 3
    cell = size_km * 10  # cell side in hm

    # instance 1: points in [1, 98] x [2, 97] -> 4 x 4 cells of 30 hm
    p = Problem(1, include_tare=True, include_build=False)
    c = grid_candidates(p, size_km)
    print("grid candidates instance 1:", c.shape, "first", c[0], "last", c[-1])
    assert c.shape == (16, 2), f"grid: got shape {c.shape}, expected (16, 2)"
    assert tuple(c[0]) == (16, 17), f"grid: first centre {c[0]}, expected (16, 17)"

    # instance 7 (negative coordinates): every point lies in some cell
    p = Problem(7, include_tare=True, include_build=False)
    c = grid_candidates(p, size_km)
    print("grid candidates instance 7:", c.shape, "first", c[0])
    for point in p.coords_hm:
        inside = False
        for centre in c:
            if abs(point[0] - centre[0]) <= cell / 2 and abs(point[1] - centre[1]) <= cell / 2:
                inside = True
        assert inside, f"grid: point {point} is not in any cell"

if __name__ == '__main__':
    # test_SA_operators()
    # test_random_move_temperature()
    # test_smsa()
    test_clarke_wright()
    test_clarke_wright_all()
    # test_grid_candidates()

    # Plot grid candidates (scenario 3)
    # size_km = 3
    # for instance in [1, 7]:
    #     p3 = Problem3(instance, include_tare=True, include_build=False)
    #     candidates = grid_candidates(p3, size_km)
    #     p3.plot_candidates(candidates, "grid", size_km=size_km, save_fig=True, show_fig=True)
    # Run paper parameters
    # run_paper_parameters()
    # plot_results()
    # run_gurobi()
    # plot_results(pattern="gurobi", method_name="Gurobi")
    # from experiments.gurobi_sc2_performance_analysis import benchmark_gurobi
