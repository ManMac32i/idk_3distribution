# Solution methods of scenario 2 (one module per method).
# Each method is a function that receives the Problem2 instance and returns the solution
# as a DataFrame of arcs (i, j, q in tonnes) plus a dict of metadata, so that
# Problem2.save_solution_csv and Problem2.plot_trips_scenario2 work for every method.
# A method may return more after these two (e.g. gurobi.solve_gurobi also returns a log summary).
from .gurobi import solve_gurobi
from .simulated_annealing import solve_sa
from .clarke_wright import solve_clarke_wright
