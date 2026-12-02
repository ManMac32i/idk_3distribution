import os
import pandas as pd

from src.solver.scenario2 import solve_gurobi
from src.solver import Problem2
from src.helpers import RESULTS_FOLDERS


def benchmark_gurobi(instances,
                     seeds=(0,),
                     add_optional_cuts_options=(True, False),
                     time_limit=120,
                     gap_limit=0.01,
                     threads=4,
                     include_tare=True,
                     include_build=True,
                     test_mode=True,
                     fname_prefix="gurobi_benchmark"):
    """Performance analysis of the Gurobi MILP: solve every instance with every seed and
    every add_optional_cuts option, and collect the log summary of each run in one table.

    The two add_optional_cuts options are run one after the other for the same instance and
    seed (innermost loop), so a change of the machine conditions during the benchmark
    (heat, other programs) affects both options in the same way.
    The solutions are not saved: only the log summaries.

    The table is saved after every run (so a crash keeps the finished runs) in
    ``<results folder>/scenario2/<fname_prefix>_tl<time_limit>.csv``,
    in the local folder if ``test_mode`` else in the shared one.

    Args:
        instances: list of instance numbers.
        seeds: Gurobi seeds to run for each instance (performance variability).
        add_optional_cuts_options: values of add_optional_cuts to compare.
        time_limit, gap_limit, threads: Gurobi parameters, the same for every run.
            Fix threads (e.g. 4 = performance cores of an Apple M4) so that times are comparable.
        include_tare, include_build: options of Problem2.
        test_mode: save in the local results folder if True, else in the shared one.
        fname_prefix: prefix of the CSV file name.

    Returns:
        DataFrame with one row per run (columns of the log summary).
    """

    destination_folder = RESULTS_FOLDERS["local"] if test_mode else RESULTS_FOLDERS["shared"]
    results_dir = f"{destination_folder}/scenario2"
    os.makedirs(results_dir, exist_ok=True)
    path = f"{results_dir}/{fname_prefix}_tl{time_limit}.csv"

    rows = []
    for instance in instances:
        problem = Problem2(instance=instance, include_tare=include_tare, include_build=include_build)
        for seed in seeds:
            for add_cuts in add_optional_cuts_options:
                print("-" * 50)
                print(f"instance: {instance}, seed: {seed}, optional cuts: {add_cuts}")

                _, _, log_summary = solve_gurobi(problem,
                                                 time_limit=time_limit,
                                                 gap_limit=gap_limit,
                                                 seed=seed,
                                                 threads=threads,
                                                 add_optional_cuts=add_cuts)
                rows.append(log_summary)
                pd.DataFrame(rows).to_csv(path, index=False)  # save after every run

    print(f"Benchmark summary saved to {path}")
    return pd.DataFrame(rows)