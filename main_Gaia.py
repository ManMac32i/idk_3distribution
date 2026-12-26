import os
import time
import pandas as pd
import numpy as np

from src import Problem1, Problem2, Problem3
from src.solver.scenario3.candidates_grid import grid_candidates
from src.solver.scenario3.candidates_kmeans import kmeans_candidates
from experiments import benchmark_gurobi, pipeline_scenarios_comparison

if __name__ == '__main__':
    destination_folder = 'results'

    # --------- SCENARIO 3 RUNS -------
    instances = list(range(1, 13))
    meta_dicts = {'kmeans': dict(quantiles_low=(0.5,),
                               quantiles_high=(0.5,),
                               weighted=True,
                               add_additional=True,
                               only_bike_clients=True,
                               n_init=5,
                               seed=0),
                  'grid': dict(size_km=1)
                  }
    candidates_functions = {'grid': grid_candidates}

    for i in instances:
        problem3 = Problem3(instance=i, include_tare=True, include_build=True)

        for m, func in candidates_functions.items():
            results_dir = f"{destination_folder}/scenario2"
            ###############################

            solution_method = 'sa_joint_' + m
            if m == "grid":
                fname = f'grid_instance{problem3.instance}_sizekm{meta_dicts[m]["size_km"]}.txt'
            elif m == "kmeans":
                fname = (f'kmeans_instance{problem3.instance}'
                         + f'_ql{"_".join(map(str, meta_dicts[m]["quantiles_low"]))}'
                         + f'_qh{"_".join(map(str, meta_dicts[m]["quantiles_high"]))}'
                         + ('_w' if meta_dicts[m]["weighted"] else '')
                         + ('_add' if meta_dicts[m]["add_additional"] else '')
                         + ('_onlyBike' if meta_dicts[m]["only_bike_clients"] else '')
                         + f'_init{meta_dicts[m]["n_init"]}'
                         + f'_seed{meta_dicts[m]["seed"]}'
                         + '.txt')
            else:
                raise ValueError(f"Method {m} not supported.")

            results_dir = f"{destination_folder}/scenario3/candidates"
            candidates_fpath = f"{results_dir}/{fname}"

            problem3.load_candidates(candidates_fpath)
            res = problem3.solve_sa_joint(LevelLoop=500, results_fname_prefix=solution_method, verbose=True, test_mode=False)
            if res is not None:
                problem3.plot_trips_scenario3(res['initial_fpath'], solution_method=solution_method)
                problem3.plot_trips_scenario3(res['fpath'], solution_method=solution_method)

    # --------- SCENARIO 2 AND 3 RUNS, LAST 2 INSTANCES -------

    instances = list(range(11, 13))
    for i in instances:
        problem2 = Problem2(instance=i, include_tare=True, include_build=True)

        res = problem2.solve_gurobi(time_limit=3600, verbose=True, test_mode=False)
        if res is not None:
            problem2.plot_trips_scenario2(solution_method="Gurobi", csv_path=res["fpath"])
