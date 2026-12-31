"""Clarke and Wright runs of scenario 2, instances 1-12, and the rows of the report table.

Run from the repository root:
    python -m experiments.clarke_wright_scenario2 run      # solve the 12 instances (a few seconds)
    python -m experiments.clarke_wright_scenario2 table    # check the results and print the LaTeX rows
"""
import shutil
import sys

from src import Problem2
from src.helpers.configuration import VEHICLE_WEIGHTS
from experiments.sa_scenario2 import FOLDER, read_and_check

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


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        print(__doc__)
