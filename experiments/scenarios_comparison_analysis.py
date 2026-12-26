import time
import pandas as pd
import numpy as np

from src import Problem1, Problem2, Problem3

def pipeline_scenarios_comparison():
    scenario_method_map = {1: ['classic'],
                           2: ['gurobi'],
                           3: ['sa_joint_grid', 'sa_joint_kmeans']}
    scenario_class_map = {1: Problem1, 2: Problem2, 3: Problem3}
    scenario_tare_map = {1: True, 2: True, 3: True}
    scenario_build_map = {1: False, 2: True, 3: True}
    instance_list = list(range(1,13))
    results_dir = 'results'

    scenarios = []
    methods = []
    instances = []
    dimensions = []
    include_tare = []
    include_build = []
    runtime = []
    obj_value = []
    optimality_gaps = []

    for scenario, method_list in scenario_method_map.items():
        for i in instance_list:
            p = scenario_class_map[scenario](instance=i,
                                             include_tare=scenario_tare_map[scenario],
                                             include_build=scenario_build_map[scenario])
            for m in method_list:
                if scenario == 1:
                    s = time.time()
                    sol_value = p.calculate_co2()
                    e = time.time()
                    meta = {'runtime': e - s,
                            'obj_val_g': sol_value,
                            'include_tare': scenario_tare_map[scenario],
                            'include_build': scenario_build_map[scenario],}
                elif scenario == 2:
                    results_fpath = f"results/scenario2/truckTare_1000/{m}_instance_{i}.csv"
                    try:
                        meta, _ = p.read_solution(results_fpath)
                    except pd.errors.EmptyDataError:
                        continue
                elif scenario == 3:
                    results_fpath= f"results/scenario3/truckTare_1000/levelLoop_500/{m}_instance_{i}.csv"
                    meta, _, _ = p.read_solution(results_fpath)
                else:
                    raise ValueError(f"Scenario {scenario} is not implemented.")

                # the solution file must have been computed with the same options as p
                for option in ('include_tare', 'include_build'):
                    expected = str(getattr(p, option))
                    if str(meta[option]) != expected:
                        raise ValueError(f"{results_fpath}: {option} is {meta[option]}, expected {expected}")

                scenarios.append(scenario)
                methods.append(m)
                instances.append(i)
                dimensions.append(len(p.clients))
                include_tare.append(p.include_tare)
                include_build.append(p.include_build)
                runtime.append(meta.get('runtime', np.nan))
                obj_value.append(meta.get('obj_val_g', np.nan))
                optimality_gaps.append(meta.get("mip_gap", np.nan))

    df = pd.DataFrame({'Scenario': scenarios,
                       'Method': methods,
                       'Instance': instances,
                       'N_clients': dimensions,
                       'Include_Tare': include_tare,
                       'Include_Build': include_build,
                       'Runtime': runtime,
                       'Objective_Value': obj_value,
                       'Optimality_Gap': optimality_gaps, })

    if not df.empty:
        df.to_csv(f'{results_dir}/summary_scenarios.csv', index=False)