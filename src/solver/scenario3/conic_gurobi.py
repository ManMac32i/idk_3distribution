import math
import re

import gurobipy as gp
from gurobipy import GRB
import pandas as pd

from ...helpers.co2_calculation import get_co2, get_co2_roundtrip


# Parameters of the model (Table 1). e, W and beta are not here: they are inside get_co2.
KAPPA = {"car": 1.5, "bike": 0.1}  # capacity of the client vehicles in tonnes
D_BAR = 0.5  # bike rule: max demand in tonnes
R_BAR = 6  # bike rule: max round trip in km
PHI = 42  # refrigerator emissions in g of CO2 per tonne kept cold during one day
F = 0  # building emissions of a refrigerator in g of CO2 per day (extension, 0 in the base case)


def solve_gurobi(problem,
                 time_limit=600,
                 gap_limit=0.01,
                 seed=None,
                 threads=None,
                 add_optional_cuts=False,
                 verbose=False):
    """Solve scenario 3 exactly on a set of candidate sites with a MILP (Gurobi).

    Args:
        problem: Problem3 instance (uses its clients, candidates, capacity, distance matrix,
            include_tare and include_build). The distance matrix (km) must contain, in this
            order: the depot, the clients, the candidate sites.
        time_limit: Gurobi time limit in seconds.
        gap_limit: relative MIP gap at which Gurobi stops (0.01 = 1 %).
        seed: Gurobi Seed parameter (None = Gurobi default, 0). Changes the search path
            without changing the model: useful to measure performance variability.
        threads: number of threads used by Gurobi (None = Gurobi default, 0 = all cores).
        add_optional_cuts: if True, add the optional constraints a[u,v] + a[v,u] <= 1
            between refrigerators, and the minimum number of trucks leaving the depot.
            They remove no integer solution, they only strengthen the LP relaxation.
        verbose: if True, show the Gurobi log.

    Returns:
        (solution, meta, log_summary):
        - solution: DataFrame with columns mode, u, v, f, or None if Gurobi found no solution.
          mode = "truck": one row per arc used, from delivery point u to delivery point v
          (0 = depot, k = k-th candidate site), f = load in tonnes.
          mode = "car" or "bike": one row per client, u = client i, v = delivery point s
          where it collects its goods, f = its demand in tonnes.
        - meta: dict of metadata written at the top of the results CSV.
        - log_summary: dict with the essential information of the Gurobi log
          (model size before/after presolve, root node bounds, nodes, time, bounds, gap).
          It is read from the log while Gurobi runs, so it costs no extra presolve.
    """
    n = len(problem.clients)  # number of clients
    distance_matrix = problem.compute_distance_matrix()  # distance matrix (km): depot, clients, candidate sites
    N = list(range(1, n + 1))  # define client labels (1,2,...,n)
    K = [k for k in range(1, len(problem.candidates) + 1)
         if distance_matrix[0, n + k] > 0]  # define candidate site labels (1,2,...,p), a site at the depot is useless
    S = [0] + K  # define delivery point labels (depot is 0, candidate sites are 1,...,p)
    A = [(u, v) for u in S for v in S if u != v]  # define truck arcs
    d = {i: problem.clients[i - 1].demand/1000 for i in N}  # define demands in tonnes
    Q = problem.capacity / 1000  # truck capacity in tonnes, from the instance file

    # Distances (km). Delivery point s is row 0 (depot) or row n + s (candidate site) of the distance matrix
    row = {s: 0 if s == 0 else n + s for s in S}
    delta = {(i, s): distance_matrix[i, row[s]] for i in N for s in S}  # from client i to delivery point s
    w = {(u, v): distance_matrix[row[u], row[v]] for u, v in A}  # between delivery points u and v

    # CO2 (g) of each truck arc, split in the two parts of get_co2:
    # - load_emissions[u, v]: g of CO2 per tonne of goods carried on arc (u, v)
    # - tare_build_emissions[u, v]: g of CO2 of using arc (u, v) whatever the load:
    #   empty truck weight (if include_tare) + building emissions per km (if include_build)
    load_emissions = {(u, v): get_co2(w[u, v], 1000, "truck",
                                      include_tare=False,
                                      include_build=False)
                      for u, v in A}
    tare_build_emissions = {(u, v): get_co2(w[u, v], 0, "truck",
                                            problem.include_tare,
                                            problem.include_build)
                            for u, v in A}

    # Client trips, computed before solving because they only depend on data:
    # - mode[i, s]: bike if demand <= D_BAR and round trip <= R_BAR, otherwise car
    # - r[i, s]: number of round trips (the inner round avoids 3.0000000001 -> 4)
    # - c[i, s]: g of CO2 of the r[i, s] round trips, empty on the way out and loaded on the way back
    mode = {(i, s): "bike" if d[i] <= D_BAR and 2 * delta[i, s] <= R_BAR else "car" for i in N for s in S}
    r = {(i, s): math.ceil(round(d[i] / KAPPA[mode[i, s]], 9)) for i in N for s in S}
    c = {(i, s): r[i, s] * get_co2_roundtrip(delta[i, s], 1000 * d[i] / r[i, s], mode[i, s],
                                             problem.include_tare,
                                             problem.include_build)
         for i in N for s in S}

    ######## Define model #########

    m = gp.Model(f"Scenario3_{n}_{len(K)}")

    ######## Define variables #########

    y = m.addVars(K, vtype=GRB.BINARY, name="y")  # indicator of refrigerator being opened
    x = m.addVars(N, S, vtype=GRB.BINARY, name="x")  # indicator of client i collecting its goods at s
    a = m.addVars(A, vtype=GRB.BINARY, name="a")  # indicator of arc being used
    f = m.addVars(A, vtype=GRB.CONTINUOUS, name="f")  # quantity of goods transported on arc

    # goods delivered to each refrigerator (linear expression, not a variable)
    D = {k: gp.quicksum(d[i] * x[i,k] for i in N) for k in K}

    ######## Define objective #########

    # total g of CO2 = client trips
    #                  + goods transported + (empty truck weight + building emissions) on every arc used
    #                  + refrigerators (goods kept cold + building emissions)
    m.setObjective(gp.quicksum(c[i, s] * x[i, s] for i in N for s in S)
                   + gp.quicksum(load_emissions[u, v] * f[u, v]
                                 + tare_build_emissions[u, v] * a[u, v] for u, v in A)
                   + gp.quicksum(PHI * D[k] + F * y[k] for k in K),
                   GRB.MINIMIZE)

    ######## Define constraints #########

    m.addConstrs((gp.quicksum(x[i,s] for s in S) == 1 for i in N),
                 name="each_client_served_once")

    m.addConstrs((x[i,k] <= y[k] for i in N for k in K),
                 name="only_open_refrigerators")

    m.addConstrs((y[k] <= gp.quicksum(x[i,k] for i in N) for k in K),
                 name="no_useless_refrigerators")

    # if t is open, client i uses a delivery point at least as close as t (the depot is always open: y[0] = 1)
    # 1e-9: two points at the same distance stay equal in spite of rounding errors
    m.addConstrs((gp.quicksum(x[i,s] for s in S if delta[i,s] <= delta[i,t] + 1e-9) >= (1 if t == 0 else y[t])
                  for i in N for t in S),
                 name="nearest_delivery_point")

    m.addConstrs((gp.quicksum(a[k,v] for v in S if v != k) == y[k] for k in K),
                 name="truck_leaves_open_refrigerator")

    m.addConstrs((gp.quicksum(a[v,k] for v in S if v != k) == y[k] for k in K),
                 name="truck_enters_open_refrigerator")

    m.addConstr((gp.quicksum(a[0,v] for v in K) == gp.quicksum(a[v,0] for v in K)),
                name="depot_flow_conservation")

    m.addConstrs((f[u,v] <= Q * a[u,v] for u, v in A),
                 name="quantity_arc_relation")

    # each refrigerator keeps exactly the goods of its clients: goods in - goods out = D (also eliminates subtours)
    m.addConstrs((gp.quicksum(f[u,k] for u in S if u != k) - gp.quicksum(f[k,v] for v in S if v != k) == D[k] for k in K),
                 name="goods_flow_conservation")

    m.addConstrs((f[k,0] == 0 for k in K),
                 name="trucks_come_back_empty")

    # Optional constraints to speed up solving: no 2-cycle between two refrigerators, and enough trucks for all the goods.
    # Integer solutions always respect them (goods_flow_conservation), so they only cut fractional LP solutions.
    # u < v: the constraint for (u, v) is the same as for (v, u), add it once
    if add_optional_cuts:
        m.addConstrs((a[u,v] + a[v,u] <= 1 for u in K for v in K if u < v),
                     name="only_one_direction")

        m.addConstr((Q * gp.quicksum(a[0,v] for v in K) >= gp.quicksum(D[k] for k in K)),
                    name="minimum_number_of_trucks")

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
        y_val = m.getAttr('X', y)
        x_val = m.getAttr('X', x)
        a_val = m.getAttr('X', a)
        f_val = m.getAttr('X', f)

        # truck arcs first, then one row per client
        solution = [["truck", k[0], k[1], round(f_val[k], 3)] for k in a_val.keys() if a_val[k] > 0.5]
        solution += [[mode[k], k[0], k[1], round(d[k[0]], 3)] for k in x_val.keys() if x_val[k] > 0.5]
        solution = pd.DataFrame(solution, columns=['mode', 'u', 'v', 'f'])

    found = solution is not None
    meta = {
        "instance":          problem.instance,
        "n_candidates":      len(K),                  # candidate sites (without a site at the depot)
        "n_refrigerators":   sum(y_val[k] > 0.5 for k in K) if found else None,  # refrigerators opened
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
    log_summary = _build_log_summary(problem, len(K), m, log_info, add_optional_cuts)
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


def _build_log_summary(problem, n_candidates, m, log_info, add_optional_cuts):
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
        "n_candidates":       n_candidates,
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
