# Solution methods of scenario 3 (one module per method, one owner per module).
# Problem3 (src/solver/problem3.py) calls them and keeps the common code.
# Candidate sites (grid / k-means) return a numpy array (k, 2) in hm and feed both location-routing methods.
from .conic_gurobi import solve_conic
from .candidates_kmeans import kmeans_candidates
from .candidates_grid import grid_candidates
from .location_routing_gurobi import solve_location_routing_gurobi
from .location_routing_metaheuristic import (assign_closest_refrigerator, apply_clarke_wright_modified,
                                             calculate_emissions, get_arcs_from_routes)
