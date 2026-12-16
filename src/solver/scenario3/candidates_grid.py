# Scenario 3: candidate refrigerator sites from a grid.
# The bounding box of the clients is split into cells and cell gives one candidate, the center.
# Same output as candidates_kmeans.kmeans_candidates, so both can feed location_routing_gurobi and location_routing_metaheuristic.
import numpy as np
from ...helpers.configuration import HM_PER_KM

def grid_candidates(problem, size_km = 3):
    """Return one candidate refrigerator site per non-empty grid cell.

    Every refrigerator is the centre of every cell of a square grid over the instance.
    The bounding box of all points (depot and clients) is split into cells of side size_km.

    Returns:
        numpy array of shape (k, 2), coordinates in hm (like problem.coords_hm).
    """

    cell = size_km * HM_PER_KM                  # cell side in hm
    xmin, ymin = problem.coords_hm.min(axis=0)  # real minimum (negative in instances 07-10)
    xmax, ymax = problem.coords_hm.max(axis=0)

    points = []
    x = xmin + cell / 2                         # centre of the first column
    while x - cell / 2 < xmax:                  # the column still starts inside the box
        y = ymin + cell / 2                     # centre of the first row
        while y - cell / 2 < ymax:
            points.append((x, y))
            y += cell
        x += cell

    return np.array(points)