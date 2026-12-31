"""Simulated annealing (SMSA) runs of scenario 2, instances 1-10, and the rows of the report table.

Run from the repository root:
    python -m experiments.sa_scenario2 run 5          # solve instance 5
    python -m experiments.sa_scenario2 run 1 3 4      # solve several instances, one after the other
    python -m experiments.sa_scenario2 table          # check the results and print the LaTeX rows
"""
import os
import shutil
import sys
from collections import defaultdict

from src import Problem2
from src.helpers.configuration import VEHICLE_WEIGHTS

SEED = 0
FOLDER = "results/scenario2/truckTare_100"  # the Gurobi results with the 100 kg tare are here


def run(instances):
    assert VEHICLE_WEIGHTS["truck"] == 100, "The truck tare in configuration.py must be 100 kg"
    for k in instances:
        # tau, T_end, LevelLoop and omega: default values, the same as in the report
        problem = Problem2(k, include_tare=True, include_build=True)
        problem.solve_sa(LevelLoop=500, seed=SEED, results_fname_prefix=f"sa_seed{SEED}", verbose=True)
        name = f"sa_seed{SEED}_instance_{k}.csv"
        shutil.copy(f"local_results/scenario2/{name}", f"{FOLDER}/{name}")
        print(f"Saved {FOLDER}/{name}")


def read_and_check(problem, path):
    """Return (metadata, number of trips) after checking the solution."""
    meta, arcs = problem.read_solution(path)
    successors = defaultdict(list)
    for i, j in zip(arcs["i"], arcs["j"]):
        successors[int(i)].append(int(j))
    trips = []
    while successors[0]:
        trip = [0, successors[0].pop()]
        while trip[-1] != 0:
            trip.append(successors[trip[-1]].pop())
        trips.append(trip)

    visited = sorted(node for trip in trips for node in trip if node != 0)
    co2_and_load = [problem.route_co2(trip) for trip in trips]
    co2 = sum(c for c, _ in co2_and_load)
    assert meta["truck_tare_kg"] == "100", f"{path}: wrong truck tare"
    assert visited == list(range(1, problem.n_clients() + 1)), f"{path}: a client is missing or repeated"
    assert all(load <= problem.capacity for _, load in co2_and_load), f"{path}: a trip is above the capacity"
    assert abs(co2 - float(meta["obj_val_g"])) < 0.05, f"{path}: the CO2 of the routes is {co2:.2f} g"
    return meta, len(trips)


def table():
    def number(x):
        return f"{x:,.2f}".replace(",", r"\,")

    rows, comparison = [], []
    for k in range(1, 11):
        problem = Problem2(k, include_tare=True, include_build=True)
        gurobi, _ = read_and_check(problem, f"{FOLDER}/gurobi_instance_{k}.csv")
        g, bound = float(gurobi["obj_val_g"]), float(gurobi["obj_bound"])
        row = [str(k), str(problem.n_clients()), number(g / 1000), f"{100 * (g - bound) / g:.2f}",
               number(float(gurobi["runtime"]))]
        path = f"{FOLDER}/sa_seed{SEED}_instance_{k}.csv"
        if os.path.exists(path):
            sa, n_trips = read_and_check(problem, path)
            s = float(sa["obj_val_g"])
            assert s >= bound - 0.05, f"{path}: below the Gurobi lower bound, something is wrong"
            row += [number(s / 1000), str(n_trips), number(float(sa["runtime"]))]
            comparison.append(f"instance {k}: SMSA vs Gurobi {100 * (s - g) / g:+.2f} %, "
                              f"at most {100 * (s - bound) / bound:.2f} % above the optimum")
        else:
            row += ["--"] * 3
        rows.append(" & ".join(row) + r" \\")
    print("\n".join(rows))
    print("\nAll checks passed. For the comment in the report:")
    print("\n".join(comparison) or "no SMSA results yet")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "run":
        run([int(k) for k in sys.argv[2:]])
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        print(__doc__)
