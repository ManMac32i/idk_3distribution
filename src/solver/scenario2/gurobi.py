import re

import gurobipy as gp
from gurobipy import GRB
import pandas as pd

from ...helpers.co2_calculation import get_co2


def solve_gurobi(problem,
                 time_limit=600,
                 gap_limit=0.01,
                 seed=None,
                 threads=None,
                 add_optional_cuts=False,
                 verbose=False):
    """Solve scenario 2 exactly with a single-commodity-flow MILP (Gurobi).

    Args:
        problem: Problem2 instance (uses its clients, capacity, distance matrix,
            include_tare and include_build).
        time_limit: Gurobi time limit in seconds.
        gap_limit: relative MIP gap at which Gurobi stops (0.01 = 1 %).
        seed: Gurobi Seed parameter (None = Gurobi default, 0). Changes the search path
            without changing the model: useful to measure performance variability.
        threads: number of threads used by Gurobi (None = Gurobi default, 0 = all cores).
        add_optional_cuts: if True, add the optional constraints a[i,j] + a[j,i] <= 1
            between clients. They remove no integer solution, they only strengthen
            the LP relaxation.
        verbose: if True, show the Gurobi log.

    Returns:
        (solution, meta, log_summary):
        - solution: DataFrame with columns i, j, q (one row per arc used, q = load in tonnes),
          or None if Gurobi found no solution.
        - meta: dict of metadata written at the top of the results CSV.
        - log_summary: dict with the essential information of the Gurobi log
          (model size before/after presolve, root node bounds, nodes, time, bounds, gap).
          It is read from the log while Gurobi runs, so it costs no extra presolve.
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

    # Optional constraints to speed up solving: no 2-cycle between two clients.
    # Integer solutions never contain one (goods_flow_conservation forbids it), so they only cut fractional LP solutions.
    # i < j: the constraint for (i, j) is the same as for (j, i), add it once
    if add_optional_cuts:
        m.addConstrs((a[i,j] + a[j,i] <= 1 for i in client_labels for j in client_labels if i < j),
                     name="only_one_direction")

    ######## Specify solver parameters if needed #########

    m.Params.TimeLimit = time_limit        # seconds
    m.Params.MIPGap = gap_limit            # relative gap at which Gurobi stops
    if seed is not None:
        m.Params.Seed = seed
    if threads is not None:
        m.Params.Threads = threads         # None = Gurobi default (0 = all cores)

    if not verbose:
        # LogToConsole (not OutputFlag) = 0: nothing printed, but the log messages still reach the callback
        m.Params.LogToConsole = 0

    ######## Solve #########

    log_info = {}  # filled by the callback while Gurobi runs
    m.optimize(_log_callback(log_info))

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
        "instance":          problem.instance,
        "include_tare":      problem.include_tare,
        "include_build":     problem.include_build,
        "add_optional_cuts": add_optional_cuts,
        "status":            m.Status,                # 2 = OPTIMAL, 9 = TIME_LIMIT, 3 = INFEASIBLE
        "time_limit":        m.Params.TimeLimit,      # preset parameter
        "gap_limit":         m.Params.MIPGap,         # preset parameter
        "seed":              m.Params.Seed,           # value used by Gurobi (0 if seed is None)
        "threads":           m.Params.Threads,        # value used by Gurobi (0 = all cores, if threads is None)
        "runtime":           round(m.Runtime, 2),     # actual execution time
        "obj_val_g":         round(m.ObjVal, 2) if found else None,
        "obj_bound":         round(m.ObjBound, 2) if found else None,
        "mip_gap":           round(m.MIPGap, 4) if found else None,  # obtained optimality gap
    }
    log_summary = _build_log_summary(problem, m, log_info, add_optional_cuts)
    return solution, meta, log_summary


# Lines of the Gurobi log read by the callback (Gurobi 14 format), e.g.
#   Presolved: 1521 rows, 1953 columns, 6758 nonzeros
#   Variable types: 961 continuous, 992 integer (992 binary)   <- the one right after "Presolved:"
#   Root relaxation: objective 2.790202e+05, 917 iterations, 0.01 seconds (0.02 work units)
_PRESOLVED_RE = re.compile(r"Presolved: (\d+) rows, (\d+) columns, (\d+) nonzeros")
_BINARY_RE = re.compile(r"\((\d+) binary\)")
_ROOT_LP_RE = re.compile(r"Root relaxation: objective ([-+0-9.eE]+)")


def _log_callback(log_info):
    """Return a Gurobi callback that stores in log_info the information that is not a model attribute.

    - presolved_rows / presolved_cols / presolved_nonzeros / presolved_bin_vars: size of the
      presolved model, read from the log lines printed by the presolve of optimize itself
    - root_lp_bound: LP relaxation at the root, read from the "Root relaxation" log line
      (printed with 7 significant digits)
    - root_final_bound / root_time_s: bound and time at the last call at the root node,
      i.e. after the cut rounds, when branching starts
    """
    def callback(model, where):
        if where == GRB.Callback.MESSAGE:
            msg = model.cbGet(GRB.Callback.MSG_STRING)
            if (match := _PRESOLVED_RE.search(msg)):
                log_info["presolved_rows"], log_info["presolved_cols"], log_info["presolved_nonzeros"] = \
                    (int(x) for x in match.groups())
            elif "All rows and columns removed" in msg:  # presolve solved the whole model
                log_info.update(presolved_rows=0, presolved_cols=0, presolved_nonzeros=0, presolved_bin_vars=0)
            elif "presolved_rows" in log_info and "presolved_bin_vars" not in log_info \
                    and (match := _BINARY_RE.search(msg)):
                log_info["presolved_bin_vars"] = int(match.group(1))
            elif (match := _ROOT_LP_RE.search(msg)):
                log_info["root_lp_bound"] = float(match.group(1))
        elif where == GRB.Callback.MIPNODE \
                and model.cbGet(GRB.Callback.MIPNODE_NODCNT) == 0 \
                and model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.OPTIMAL:
            log_info["root_final_bound"] = model.cbGet(GRB.Callback.MIPNODE_OBJBND)
            log_info["root_time_s"] = model.cbGet(GRB.Callback.RUNTIME)
    return callback


def _build_log_summary(problem, m, log_info, add_optional_cuts):
    """Return a dict (one row of a log summary table) with the essential information
    of the Gurobi log of the solved model m. Missing information is stored as None."""

    def attr(name, digits=None):
        # Some attributes (e.g. ObjBound of an infeasible model) are not available: store None
        try:
            value = m.getAttr(name)
        except gp.GurobiError:
            return None
        return round(value, digits) if digits is not None else value

    def removed(original, presolved_key):
        presolved = log_info.get(presolved_key)
        return original - presolved if presolved is not None else None

    def rounded(key, digits=2):
        value = log_info.get(key)
        return round(value, digits) if value is not None else None

    has_sol = m.SolCount > 0

    return {
        "instance":           problem.instance,
        "n_clients":          len(problem.clients),
        "include_tare":       problem.include_tare,
        "include_build":      problem.include_build,
        "add_optional_cuts":  add_optional_cuts,
        # parameters
        "seed":               m.Params.Seed,
        "threads":            m.Params.Threads,                  # 0 = all available cores
        "time_limit":         m.Params.TimeLimit,
        "gap_limit":          m.Params.MIPGap,
        # original model
        "rows":               m.NumConstrs,
        "cols":               m.NumVars,
        "bin_vars":           m.NumBinVars,
        "nonzeros":           m.NumNZs,
        # after presolve (read from the log)
        "presolved_rows":     log_info.get("presolved_rows"),
        "presolved_cols":     log_info.get("presolved_cols"),
        "presolved_bin_vars": log_info.get("presolved_bin_vars"),
        "presolved_nonzeros": log_info.get("presolved_nonzeros"),
        "rows_removed":       removed(m.NumConstrs, "presolved_rows"),
        "cols_removed":       removed(m.NumVars, "presolved_cols"),
        # root node (read from the log / callback)
        "root_lp_bound":      log_info.get("root_lp_bound"),
        "root_final_bound":   rounded("root_final_bound"),
        "root_time_s":        rounded("root_time_s"),
        # search
        "status":             m.Status,                          # 2 = OPTIMAL, 9 = TIME_LIMIT, 3 = INFEASIBLE
        "runtime_s":          round(m.Runtime, 2),
        "work_units":         round(m.Work, 2),                  # machine-independent measure of time
        "nodes_explored":     int(m.NodeCount),
        "simplex_iterations": int(m.IterCount),
        "n_solutions":        m.SolCount,
        "obj_val_g":          attr("ObjVal", 2) if has_sol else None,
        "obj_bound":          attr("ObjBound", 2),
        "mip_gap":            attr("MIPGap", 4) if has_sol else None,
    }
