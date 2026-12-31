"""Clarke and Wright runs of scenario 2, instances 1-12, and the rows of the report table.

Run from the repository root:
    python -m experiments.clarke_wright_scenario2 run      # solve the 12 instances (a few seconds)
    python -m experiments.clarke_wright_scenario2 table    # check the results and print the LaTeX rows

Simulated annealing (SMSA) starting from Clarke and Wright, instances 1-10, compared with the one from the flower:
    python -m experiments.clarke_wright_scenario2 run_sa 5      # solve instance 5 (or several: run_sa 5 1 3), slow
                                                                # (11 and 12: hours, not in table_sa)
    python -m experiments.clarke_wright_scenario2 table_sa      # check the results and print the LaTeX rows
"""
import os
import shutil
import sys

from src import Problem2
from src.helpers.configuration import VEHICLE_WEIGHTS
from experiments.sa_scenario2 import FOLDER, SEED, read_and_check

INSTANCES = range(1, 13)


def run():
    # no seeds: Clarke and Wright always gives the same solution
    assert VEHICLE_WEIGHTS["truck"] == 100, "The truck tare in configuration.py must be 100 kg"
    for k in INSTANCES:
        problem = Problem2(k, include_tare=True, include_build=True)
        result = problem.solve_clarke_wright()
        shutil.copy(result["fpath"], FOLDER)
        print(f"instance {k}: {result['objective_value']:.2f} g, saved in {FOLDER}")


def table():
    # columns: instance, clients, CO2 (kg), trips, runtime (s), % above the Gurobi lower bound,
    #          % of CO2 saved compared with the flower solution (one trip per client)
    for k in INSTANCES:
        problem = Problem2(k, include_tare=True, include_build=True)
        meta, n_trips = read_and_check(problem, f"{FOLDER}/clarke_wright_instance_{k}.csv")
        co2 = float(meta["obj_val_g"])
        flower = sum(problem.route_co2([0, client, 0])[0] for client in range(1, problem.n_clients() + 1))

        # the optimum is above the lower bound, so Clarke and Wright is at most this % above the optimum
        above_bound = "--"
        if k <= 10:  # Gurobi found nothing for 11 and 12
            gurobi, _ = problem.read_solution(f"{FOLDER}/gurobi_instance_{k}.csv")
            bound = float(gurobi["obj_bound"])
            assert co2 >= bound - 0.05, f"instance {k}: below the Gurobi lower bound, something is wrong"
            above_bound = f"{100 * (co2 - bound) / bound:.2f}"

        co2_kg = f"{co2 / 1000:,.2f}".replace(",", r"\,")
        print(f"{k} & {problem.n_clients()} & {co2_kg} & {n_trips} & {float(meta['runtime']):.3f} & "
              f"{above_bound} & {100 * (flower - co2) / flower:.1f} " + r"\\")


def run_sa(instances):
    # same seed and moves per level as the saved run from the flower (sa_scenario2.py): only the start changes
    assert VEHICLE_WEIGHTS["truck"] == 100, "The truck tare in configuration.py must be 100 kg"
    for k in instances:
        problem = Problem2(k, include_tare=True, include_build=True)
        LevelLoop = 500  # instances 11 and 12: there is no run from the flower
        flower_path = f"{FOLDER}/sa_seed{SEED}_instance_{k}.csv"
        if os.path.exists(flower_path):
            flower_meta, _ = problem.read_solution(flower_path)
            LevelLoop = int(flower_meta["LevelLoop"])
        prefix = f"sa_clarke_wright_seed{SEED}"
        problem.solve_sa(LevelLoop=LevelLoop, method="clarke_wright", seed=SEED,
                         results_fname_prefix=prefix, verbose=True)
        shutil.copy(f"local_results/scenario2/{prefix}_instance_{k}.csv", FOLDER)
        print(f"Saved {FOLDER}/{prefix}_instance_{k}.csv")


def table_sa():
    # columns: instance, moves per level, CO2 (kg) of Clarke and Wright, SMSA from the flower and
    #          SMSA from Clarke and Wright, % of difference between the two SMSA (negative: Clarke and Wright is better)
    for k in range(1, 11):
        path = f"{FOLDER}/sa_clarke_wright_seed{SEED}_instance_{k}.csv"
        if not os.path.exists(path):
            continue  # not solved yet
        problem = Problem2(k, include_tare=True, include_build=True)
        cw, _ = read_and_check(problem, f"{FOLDER}/clarke_wright_instance_{k}.csv")
        flower, _ = read_and_check(problem, f"{FOLDER}/sa_seed{SEED}_instance_{k}.csv")
        sa, _ = read_and_check(problem, path)
        for key in ("tau", "T_end", "LevelLoop", "omega", "seed", "operators"):
            assert sa[key] == flower[key], f"instance {k}: the two SMSA runs have a different {key}"

        co2_cw, co2_flower, co2_sa = (float(meta["obj_val_g"]) for meta in (cw, flower, sa))
        print(f"{k} & {sa['LevelLoop']} & {co2_cw / 1000:.2f} & {co2_flower / 1000:.2f} & {co2_sa / 1000:.2f} & "
              f"{100 * (co2_sa - co2_flower) / co2_flower:+.2f} " + r"\\")


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif sys.argv[1:] == ["table"]:
        table()
    elif len(sys.argv) > 2 and sys.argv[1] == "run_sa":
        run_sa([int(k) for k in sys.argv[2:]])
    elif sys.argv[1:] == ["table_sa"]:
        table_sa()
    else:
        print(__doc__)
