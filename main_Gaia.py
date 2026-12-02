import os
import time
import pandas as pd

from src import Problem1, Problem2
from experiments import benchmark_gurobi

def pipeline_gurobi_scenario1_comparison(gurobi_time_limit,
                                         results_dir):
    instances_solved = []
    dimensions_solved = []
    sol_times = []
    values_scenario2_gurobi = []
    optimality_gaps = []
    values_scenario1 = []

    instances_not_solved = []
    dimensions_not_solved = []
    for i in range(5, 6):
        p1 = Problem1(instance=i, include_tare=True, include_build=False)
        p2 = Problem2(instance=i, include_tare=True, include_build=True)

        time_start = time.time()

        print(f"Solving instance {i} of dimension {len(p2.clients)}...")

        sol = p2.solve_gurobi(time_limit=gurobi_time_limit)
        time_end = time.time()
        elapsed_time = time_end - time_start

        if sol is not None:
            print(f"Instance {i} solved in {elapsed_time:.2f} seconds.")

            instances_solved.append(i)
            dimensions_solved.append(len(p2.clients))
            sol_times.append(int(elapsed_time))
            values_scenario2_gurobi.append(int(sol["objective_value"]))
            optimality_gaps.append(round(sol["optimality_gap"], 3))
            values_scenario1.append(int(p1.calculate_co2()))
        else:
            print(f"Instance {i} could not be solved.")
            instances_not_solved.append(i)
            dimensions_not_solved.append(len(p2.clients))

        print("-" * 50, "\n")

    analysis_df = pd.DataFrame({
        'Instance': instances_solved,
        'Clients': dimensions_solved,
        'Sol_time_seconds': sol_times,
        'Value_Scenario2_Gurobi_g': values_scenario2_gurobi,
        'Optimality_Gap': optimality_gaps,
        'Value_Scenario1_g': values_scenario1
    })

    errors_df = pd.DataFrame({
        'Instance': instances_not_solved,
        'Clients': dimensions_not_solved
    })

    os.makedirs('results', exist_ok=True)
    if not analysis_df.empty:
        analysis_df.to_csv(f'{results_dir}/summary_scenario1_scenario2_gurobi.csv', index=False)
    if not errors_df.empty:
        errors_df.to_csv(f'{results_dir}/problem2_errors_gurobi_{gurobi_time_limit}.csv', index=False)

if __name__ == '__main__':
    test_mode = True # Set to True to save results locally, False to save in the shared "results" folder
    instances = list(range(1, 4))

    p2 = Problem2(instance=instances[2], include_tare=True, include_build=False)
    p2.solve_gurobi(time_limit=120, gap_limit=1e-4, results_fname_prefix='gurobi_test', add_optional_cuts=False)