# Run from the repository root: python -m experiments.scenario2

import glob

from src import Problem2
from src.helpers.configuration import RESULTS_FOLDERS

# # Gurobi optimum (g of CO2), tare 10 t, no building emissions
# GUROBI_OPTIMUM = {5: 110338.82, 1: 338708.85}

# Best Gurobi solution (g of CO2), tare 100 kg, with building emissions (results/scenario2/truckTare_100).
# Gurobi stopped at a gap of 1 %, so a heuristic can be slightly better (negative gap)
GUROBI_OPTIMUM = {5: 27162.34, 1: 84666.85}

def run_paper_parameters(instance=5, seeds=(0, 1, 2), method="flower", tau=0.99, LevelLoop=5000):
    # method: initial solution, "flower" (one trip per client) or "clarke_wright"
    p = Problem2(instance, include_tare=True, include_build=True)
    for seed in seeds:
        result = p.solve_sa(tau=tau, LevelLoop=LevelLoop, method=method, seed=seed,
                            results_fname_prefix=f"sa_{method}_seed{seed}", verbose=True)
        meta = result["meta"]
        gap = 100 * (meta["obj_val_g"] - GUROBI_OPTIMUM[instance]) / GUROBI_OPTIMUM[instance]
        print(f"instance {instance}, initial solution {method}, seed {seed}: {meta['obj_val_g']:.2f} g, gap {gap:.2f} %, "
              f"{meta['runtime']:.0f} s, T0 {meta['T0']:.0f}")



def run_clarke_wright(instance=5):
    # saved in local_results/scenario2/clarke_wright_instance_<instance>.csv
    p = Problem2(instance, include_tare=True, include_build=True)
    result = p.solve_clarke_wright()
    gap = 100 * (result["objective_value"] - GUROBI_OPTIMUM[instance]) / GUROBI_OPTIMUM[instance]
    print(f"instance {instance}, Clarke and Wright: {result['objective_value']:.2f} g, gap {gap:.2f} %, "
          f"{result['meta']['n_trips']} trips")


def run_gurobi(instance=5, time_limit=60):
    # exact solution, saved in local_results/scenario2/gurobi_instance_<instance>.csv
    p = Problem2(instance, include_tare=True, include_build=True)
    result = p.solve_gurobi(time_limit=time_limit, gap_limit=0)
    print(f"instance {instance}, Gurobi: {result['objective_value']:.2f} g, gap {result['optimality_gap']}")


def plot_results(instance=5, pattern="sa_*", method_name="SMSA", show_fig=True, test_mode=True):
    # plot every saved solution of the instance whose file name matches pattern,
    # e.g. local_results/scenario2/sa_flower_seed0_instance_5.csv -> sa_flower_seed0_instance_5.html
    p = Problem2(instance, include_tare=True, include_build=True)
    folder = RESULTS_FOLDERS["local"] if test_mode else RESULTS_FOLDERS["shared"]
    csv_paths = sorted(glob.glob(f"{folder}/scenario2/{pattern}_instance_{instance}.csv"))
    if not csv_paths:
        print(f"No results found for {folder}/scenario2/{pattern}_instance_{instance}.csv")
    for csv_path in csv_paths:
        p.plot_trips_scenario2(csv_path, method_name, save_fig=True, show_fig=show_fig)
        print(f"Plot saved to {csv_path.replace('.csv', '.html')}")
