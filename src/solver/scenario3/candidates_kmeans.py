# Scenario 3: candidate refrigerator sites by k-means on the client coordinates.
# Same output as candidates_grid.grid_candidates, so both can feed location_routing_gurobi and location_routing_metaheuristic.
#
# Steps:
#   1. k_UB: smallest k such that every client is at most 3 km (bike radius) from its centroid.
#   2. k*:   elbow of the k-means inertia curve for k = 1..k_UB (kneedle method).
#   3. list_k = {k*, k_UB} + quantiles of the intervals [1, k*] and [k*, k_UB].
#   4. Run k-means for each k and keep all the centroids.
#   5. Add extra sites to try to modify centroids to cover some clients by bike: 
#      points on the 3 km circle of each client that is too far from its centroid, 
#      and intersections of the 3 km circles of two clients.
import numpy as np
from sklearn.cluster import KMeans

from ...helpers.configuration import HM_PER_KM, BIKE_MAX_ROUND_TRIP, BIKE_MAX_DEMAND

# a client can bike to a refrigerator at most this far away (round trip <= 6 km)
BIKE_RADIUS_HM = BIKE_MAX_ROUND_TRIP / 2 * HM_PER_KM     # 30 hm


def kmeans_candidates(problem, quantiles_low=(0.5,), quantiles_high=(0.5,), weighted=False, add_additional=True,
                      only_bike_clients=True, n_init=5, seed=0):
    """Return candidate refrigerator sites from k-means on the client coordinates.

    Args:
        problem: Problem / Problem3 instance.
        quantiles_low: positions in [0, 1] of extra k in the interval [1, k*]
                       (0.5 = midpoint, (0.25, 0.5, 0.75) = quartiles, () = none).
        quantiles_high: the same for the interval [k*, k_UB].
        weighted: weight each client by its demand in k-means (centroid = demand-weighted mean).
        add_additional: add the extra sites on the 3 km circles (see add_additional_refrigerators).
        only_bike_clients: draw the 3 km circles only for clients that can bike (demand <= 500 kg).
        n_init: k-means restarts per k (the best inertia is kept).
        seed: random seed, so the candidates are reproducible.
        verbose: print k_UB, k* and list_k.

    Returns:
        numpy array of shape (k, 2), coordinates in hm (like problem.coords_hm).
        The depot is NOT included (it is added when the candidates are used, like the grid).
    """
    clients = problem.coords_hm[1:]                       # node 0 is the depot
    demands = problem.demands_kg[1:]
    weights = demands if weighted else np.ones(len(clients))

    # decide the set of k
    k_ub = upper_bound_k(clients, weights, n_init, seed)
    k_star = elbow_k(clients, weights, k_ub, n_init, seed)
    list_k = {k_star, k_ub}
    list_k.update(k_from_quantiles(1, k_star, quantiles_low))
    list_k.update(k_from_quantiles(k_star, k_ub, quantiles_high))
    list_k = sorted(list_k)

    refrigerators = []
    for k in list_k:
        centroids, labels, _ = run_kmeans(clients, k, weights, n_init, seed)
        refrigerators.append(centroids)
        if add_additional:
            bike = demands <= BIKE_MAX_DEMAND if only_bike_clients else np.ones(len(clients), bool)
            refrigerators.append(add_additional_refrigerators(clients, centroids, labels, bike))

    candidates = remove_duplicates(np.vstack(refrigerators))

    return candidates


def add_additional_refrigerators(clients, centroids, labels, bike, radius=BIKE_RADIUS_HM):
    """Extra sites as in the drawing (blue points), cluster by cluster.

    For every client farther than `radius` from its centroid:
      - the point of its circle on the segment client -> centroid
        (the closest point to the centroid from which the client can still bike);
    for every pair of such clients of the same cluster whose circles intersect:
      - the intersection point closer to the centroid (both clients can bike to it).
    Only clients with bike[i] == True get a circle.

    Returns:
        numpy array (m, 2) in hm (possibly empty).
    """
    new = []
    for c, centre in enumerate(centroids):
        members = clients[(labels == c) & bike]
        dist = np.linalg.norm(members - centre, axis=1)
        far = members[dist > radius]                       # clients the centroid does not cover by bike

        # 1) projection on the circle: client + radius * unit vector towards the centroid
        for p in far:
            v = centre - p
            new.append(p + radius * v / np.linalg.norm(v))

        # 2) intersection of two circles, the one closer to the centroid
        for i in range(len(far)):
            for j in range(i + 1, len(far)):
                points = circle_intersections(far[i], far[j], radius)
                if points:
                    new.append(min(points, key=lambda q: np.linalg.norm(q - centre)))

    return np.array(new).reshape(-1, 2)


def circle_intersections(p1, p2, r):
    """Intersection points of two circles of the same radius r (0, 1 or 2 points)."""
    d = np.linalg.norm(p2 - p1)
    if d == 0 or d > 2 * r:
        return []
    mid = (p1 + p2) / 2
    h = np.sqrt(r ** 2 - (d / 2) ** 2)                     # half the chord
    normal = np.array([-(p2 - p1)[1], (p2 - p1)[0]]) / d   # unit vector perpendicular to p1 -> p2
    return [mid + h * normal, mid - h * normal]


# ---------------------------------------------------------------- choice of k

def covers_by_bike(clients, centroids, labels, radius=BIKE_RADIUS_HM):
    """True if every client is at most `radius` from its centroid."""
    return bool(np.all(np.linalg.norm(clients - centroids[labels], axis=1) <= radius))


def upper_bound_k(clients, weights, n_init, seed, radius=BIKE_RADIUS_HM):
    """k_UB: smallest k such that every client is within `radius` (3 km) of its centroid.

    With k_UB refrigerators every client already has one within bike distance, so more
    refrigerators mostly add building / cooling emissions. Found by doubling k and then
    bisection (coverage is almost monotone in k, not exactly: k-means is a heuristic).
    """
    n = len(clients)

    def ok(k):
        centroids, labels, _ = run_kmeans(clients, k, weights, n_init, seed)
        return covers_by_bike(clients, centroids, labels, radius)

    if ok(1):
        return 1
    lo, hi = 1, 2                                          # ok(lo) is False
    while hi < n and not ok(hi):
        lo, hi = hi, min(2 * hi, n)
    while hi - lo > 1:                                     # ok(hi) is True, ok(lo) is False
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi

def k_from_quantiles(k_min, k_max, quantiles):
    """Values of k at the given quantiles of the interval [k_min, k_max].

    k = k_min + q * (k_max - k_min), rounded (half up). E.g. k_min = 3, k_max = 11 and
    quantiles (0.25, 0.5, 0.75) give {5, 7, 9}. Repeated values are removed.
    """
    return {int(np.floor(k_min + q * (k_max - k_min) + 0.5)) for q in quantiles if 0 <= q <= 1}


def elbow_k(clients, weights, k_max, n_init, seed, max_points=30):
    """k*: elbow of the inertia curve for k = 1..k_max (kneedle method).

    Both axes are scaled to [0, 1]; the elbow is the k whose point is farthest below
    the straight line joining the first and last points of the curve.
    """
    if k_max <= 2:
        return k_max
    ks = np.unique(np.linspace(1, k_max, min(k_max, max_points)).round().astype(int))
    inertia = np.array([run_kmeans(clients, k, weights, n_init, seed)[2] for k in ks])

    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (inertia - inertia.min()) / (inertia.max() - inertia.min())
    return int(ks[np.argmax((1 - x) - y)])                 # line from (0, 1) to (1, 0)


# ---------------------------------------------------------------- k-means

def run_kmeans(points, k, weights, n_init, seed):
    """k-means of scikit-learn (k-means++ initialisation, n_init restarts, best inertia kept).

    weights are passed as sample_weight, so with weighted=True each centroid is the
    demand-weighted mean of its clients and the inertia is weighted too.

    Returns:
        (centroids (k, 2), labels (n,), inertia).
    """
    km = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed)
    km.fit(points, sample_weight=weights)
    return km.cluster_centers_, km.labels_, float(km.inertia_)


def remove_duplicates(points, tol_hm=1.0):
    """Merge candidates closer than tol_hm (100 m by default), keeping the first one."""
    kept = []
    for p in points:
        if all(np.linalg.norm(p - q) >= tol_hm for q in kept):
            kept.append(p)
    return np.array(kept).reshape(-1, 2)