import time
import pandas as pd
import numpy as np

from src import Problem1, Problem2, Problem3

def pipeline_scenarios_comparison():
    """Compare the CO2 emissions of the three scenarios and save the summary in results/summary_scenarios.csv.

    The summary has one row per scenario, method and instance: number of clients, include_tare, include_build,
    runtime (s), objective value (g of CO2) and optimality gap (only for Gurobi).
    Scenario 1 is computed here. Scenarios 2 and 3 are NOT solved here: their solution files must already exist and
    only their metadata are read.

    Weak points:

    * Everything is hardcoded: scenarios, methods, instances, include_tare / include_build of each scenario, output
      file and paths of the solution files (truck tare and LevelLoop are part of the path). To compare other
      runs, edit this function. The output file is overwritten at each call and its name does not tell the tare.
    * scenario_tare_map and scenario_build_map do not change the results of scenarios 2 and 3, which were fixed when
      the solution files were computed. They only initialise the problems and check that each file is the expected
      one: if its include_tare or include_build is different (ValueError) or missing (KeyError), the function stops
      and saves nothing. Only for scenario 1 do they change the result.
    * The vehicle weights are not checked: scenario 1 uses the current VEHICLE_WEIGHTS of configuration.py, scenarios
      2 and 3 the weights used when the files were computed (truck_tare_kg and car_tare_kg in their metadata).
      Make sure they are the same.
    * A missing solution file stops the function (FileNotFoundError). A scenario 2 file without a solution (Gurobi
      found none within the time limit) is skipped, so that instance has no scenario 2 row in the summary.
    """
    scenario_method_map = {1: ['classic'],
                           2: ['gurobi', 'clarke_wright'],
                           3: ['clarkeWright_grid', 'sa_joint_grid']}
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
        for m in method_list:
            for i in instance_list:
                p = scenario_class_map[scenario](instance=i,
                                                include_tare=scenario_tare_map[scenario],
                                                include_build=scenario_build_map[scenario])
                if scenario == 1:
                    s = time.time()
                    sol_value = p.calculate_co2()
                    e = time.time()
                    meta = {'runtime': e - s,
                            'obj_val_g': sol_value,
                            'include_tare': scenario_tare_map[scenario],
                            'include_build': scenario_build_map[scenario],}
                elif scenario == 2:
                    results_fpath = f"results/scenario2/truckTare_100/{m}_instance_{i}.csv"
                    try:
                        meta, _ = p.read_solution(results_fpath)
                    except pd.errors.EmptyDataError:
                        continue
                elif scenario == 3:
                    results_fpath= f"results/scenario3/truckTare_100_levelLoop_500/{m}_instance_{i}.csv"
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
        df.to_csv(f'{results_dir}/scenario_comparison.csv', index=False)