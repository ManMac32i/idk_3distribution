import gurobipy as gp
from gurobipy import GRB
import pandas as pd

from ...helpers.co2_calculation import get_co2


def solve_gurobi(problem,
                 time_limit=600,
                 gap_limit=0.01,
                 verbose=False):
    """Solve scenario 2 exactly with a single-commodity-flow MILP (Gurobi).

    Args:
        problem: Problem2 instance (uses its clients, capacity, distance matrix,
            include_tare and include_build).
        time_limit: Gurobi time limit in seconds.
        gap_limit: relative MIP gap at which Gurobi stops (0.01 = 1 %).
        verbose: if True, show the Gurobi log.

    Returns:
        (solution, meta):
        - solution: DataFrame with columns i, j, q (one row per arc used, q = load in tonnes),
          or None if Gurobi found no solution.
        - meta: dict of metadata written at the top of the results CSV.
    """
    node_labels = list(range(len(problem.clients) + 1))  # define node labels (depot is 0, clients are 1,...,n)
    client_labels = list(range(1, len(problem.clients) + 1))  # define client labels (1,2,...,n)
    demands = [0] + [c.demand/1000 for c in problem.clients]  # define demands in tonnes (0 for depot, positive for clients)
    distance_matrix = problem.compute_distance_matrix()  # distance matrix (km)
    capacity = problem.capacity / 1000  # truck capacity in tonnes, from the instance file

    # CO2 (g) of each arc, split in the two parts of get_co2:
    # - load_emissions[i, j]: g of CO2 per tonne of goods carried on arc (i, j)
    # - tare_build_emissions[i, j]: g of CO2 of using arc (i, j) whatever the load:
    #   empty truck weight (if include_tare) + building emissions per km (if include_build)
    load_emissions = {(i, j): get_co2(distance_matrix[i, j], 1000, "truck",
                                      include_tare=False,
                                      include_build=False)
                      for i in node_labels for j in node_labels if i != j}
    tare_build_emissions = {(i, j): get_co2(distance_matrix[i, j], 0, "truck",
                                            problem.include_tare,
                                            problem.include_build)
                            for i in node_labels for j in node_labels if i != j}

    ######## Define model #########

    m = gp.Model(f"FCVRP_{len(node_labels)}")

    ######## Define variables #########

    a = m.addVars(node_labels, node_labels, vtype=GRB.BINARY, name="a")  # indicator of arc being used
    q = m.addVars(node_labels, node_labels, vtype=GRB.CONTINUOUS, name="q")  # quantity of goods transported on arc

    ######## Define objective #########

    # total g of CO2 = goods transported + (empty truck weight + building emissions) on every arc used
    m.setObjective(gp.quicksum(load_emissions[i, j] * q[i, j]
                               + tare_build_emissions[i, j] * a[i, j] for i, j in load_emissions),
                   GRB.MINIMIZE)

    ######## Define constraints #########

    m.addConstrs((q[i,i] == 0 for i in node_labels),
                 name="no_self_loops_q")

    m.addConstrs((a[i,i] == 0 for i in node_labels),
                 name="no_self_loops_a")

    m.addConstrs((q[i,j] <= capacity * a[i,j] for i in node_labels for j in node_labels if i != j),
                 name="quantity_arc_relation")

    m.addConstrs((gp.quicksum(a[i,j] for j in node_labels) == 1 for i in client_labels),
                 name="each_client_served_once")

    m.addConstr((gp.quicksum(a[0,j] for j in node_labels) >= 1),
                name="depot_leaves_at_least_once")

    m.addConstrs((gp.quicksum(a[i,j] for j in node_labels) == gp.quicksum(a[j,i] for j in node_labels) for i in node_labels),
                 name="arc_flow_conservation")

    # each client keeps exactly its demand: goods in - goods out >= demand (also eliminates subtours)
    m.addConstrs((gp.quicksum(q[j,i] for j in node_labels) - gp.quicksum(q[i,j] for j in node_labels) >= demands[i] for i in client_labels),
                 name="goods_flow_conservation")

    # Add optional constraints to speed up solving

    # m.addConstrs((a[i,j] + a[j,i] <= 1 for i in client_labels for j in client_labels if i != j),
    #              name="only_one_direction")

    ######## Specify solver parameters if needed #########

    m.Params.TimeLimit = time_limit        # seconds
    m.Params.MIPGap = gap_limit            # relative gap at which Gurobi stops

    if not verbose:
        m.Params.OutputFlag = 0

    ######## Solve #########

    m.optimize()

    if m.status == GRB.OPTIMAL:
        print("Optimal solution found.")
    elif m.status == GRB.TIME_LIMIT:
        print("Time limit reached.")
    elif m.status == GRB.INFEASIBLE:
        print("Model is infeasible.")

    if m.SolCount == 0:
        print("No solution found.")
        solution = None
    else:
        a_val = m.getAttr('X', a)
        q_val = m.getAttr('X', q)

        solution = [[k[0], k[1], round(q_val[k], 2)] for k in a_val.keys() if a_val[k] > 0.5]
        solution = pd.DataFrame(solution, columns=['i', 'j', 'q'])

    found = solution is not None
    meta = {
        "instance":   problem.instance,
        "status":     m.Status,                       # 2 = OPTIMAL, 9 = TIME_LIMIT, 3 = INFEASIBLE
        "time_limit": m.Params.TimeLimit,             # preset parameter
        "gap_limit":  m.Params.MIPGap,                # preset parameter
        "runtime":    round(m.Runtime, 2),            # actual execution time
        "obj_val_g":  round(m.ObjVal, 2) if found else None,
        "obj_bound":  round(m.ObjBound, 2) if found else None,
        "mip_gap":    round(m.MIPGap, 4) if found else None,  # obtained optimality gap
    }
    return solution, meta
