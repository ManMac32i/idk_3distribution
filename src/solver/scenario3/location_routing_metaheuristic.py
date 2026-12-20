# Scenario 3: location-routing problem solved with a metaheuristic.
# Same problem and inputs as location_routing_gurobi, for instances too large for the exact model.
import numpy as np
from scipy.spatial.distance import cdist
from itertools import product

from src.helpers import HM_PER_KM, FRIDGE_EMISIONS, BIKE_MAX_DEMAND, BIKE_MAX_ROUND_TRIP, CAPACITIES
from src.helpers.co2_calculation import get_co2, get_co2_roundtrip


def solve_location_routing_metaheuristic(problem, candidates):
    """Open refrigerators among the candidates and route the trucks (metaheuristic).

    Args:
        problem: Problem3 instance.
        candidates: numpy array (k, 2) of candidate sites in hm (from candidates_grid or candidates_kmeans).

    Returns:
        (solution | None, meta dict), like the other solution methods.
    """
    raise NotImplementedError

def calculate_emissions(problem: "Problem3",
                        candidates_coords: np.ndarray,
                        assigned_refrigerators: np.ndarray,
                        routing_solution: np.ndarray):
    """
    Given:
    - a scenario3 instance
    - a 2d array of potential refrigerator coordinates
    - a 1d array of length n_clients with the assigned refrigerator label for each client
    - a routing solution for the truck, with columns i, j, q
    Return total CO2 emissions (routing car + routing truck + building truck + refrigerators)
    given
    """
    if candidates_coords is None or assigned_refrigerators is None:
        raise ValueError("invalid solution!")

    client_coords = problem.coords_hm[1:]
    client_demands = problem.demands_kg[1:]

    clients_refrigerator_distances = cdist(client_coords, candidates_coords) / HM_PER_KM # matrix n_clients x n_possible_refrigerators
    client_distance_assigned_refrigerators = clients_refrigerator_distances[np.arange(len(client_coords)), assigned_refrigerators]

    clients_using_car = np.argwhere((client_distance_assigned_refrigerators > BIKE_MAX_ROUND_TRIP / 2) | (client_demands > BIKE_MAX_DEMAND)).flatten()
    distances_by_car = client_distance_assigned_refrigerators[clients_using_car]
    demands_by_car = client_demands[clients_using_car]
    trips_by_car = np.ceil(demands_by_car / CAPACITIES['car'])
    # building emissions are defined only for the truck (VEHICLE_LIFESPAN), so the car never includes them
    car_emissions = sum(trips_by_car[i] * get_co2_roundtrip(distances_by_car[i],
                                                             demands_by_car[i] / trips_by_car[i],
                                                             vehicle="car",
                                                             include_tare=problem.include_tare,
                                                             include_build=False)
                        for i in range(len(demands_by_car)))

    refr_distance_matrix = cdist(candidates_coords, candidates_coords) / HM_PER_KM
    truck_emissions = sum(get_co2(refr_distance_matrix[int(i),int(j)],
                                  q,
                                  vehicle="truck",
                                  include_tare=problem.include_tare,
                                  include_build=problem.include_build)
                          for i,j,q in routing_solution)

    # Note: for now considering all deliveries done in one day!
    # Todo: add day parameter
    refrigerator_emissions = FRIDGE_EMISIONS * client_demands.sum() / 1000

    return car_emissions + truck_emissions + refrigerator_emissions

def assign_closest_refrigerator(problem: "Problem3", candidates_coords):
    """
    Given:
    - a scenario3 instance
    - a 2d array of potential refrigerator coordinates
    Return
    - assigned_refrigeratods: 1d array of length n_clients with the assigned refrigerator label for each client
    - refrigerators_demand: 1d array of length candidates_coords, with the demand of the corresponding refrigerator
    """

    client_coords = problem.coords_hm[1:]
    client_demands = problem.demands_kg[1:]

    sorted_clients = np.argsort(client_demands, descending=True)
    client_demands = client_demands[sorted_clients]
    client_coords = client_coords[sorted_clients]

    clients_refrigerator_distances = cdist(client_coords, candidates_coords) / HM_PER_KM

    assigned_refrigerators = []
    refrigerators_demand = np.zeros(len(candidates_coords))
    for c in range(len(client_demands)):
        is_refrigerator_feasible = (client_demands[c] + refrigerators_demand) <= problem.capacity
        is_refrigerator_feasible[0] = True  # going to the depot is always feasible
        feasible_refrigerators = np.argwhere(is_refrigerator_feasible).flatten()
        distances_to_feasible_refrigerators = clients_refrigerator_distances[c][is_refrigerator_feasible]

        assigned_refrigerator = feasible_refrigerators[np.argmin(distances_to_feasible_refrigerators)]

        assigned_refrigerators.append(assigned_refrigerator)
        refrigerators_demand[assigned_refrigerator] += client_demands[c]

    assigned_refrigerators = np.array(assigned_refrigerators)

    initial_order = np.argsort(sorted_clients)
    assigned_refrigerators = assigned_refrigerators[initial_order]

    return assigned_refrigerators, refrigerators_demand

def get_flower_routes(refrigerators_demand: np.ndarray):
    """
    Given:
    - refrigerators_demand: 1d array of length candidates_coords, with the demand of the corresponding refrigerator
    Return:
    """
    # the depot (label 0) is not a refrigerator: its clients need no truck route
    assigned_refrigerators_unique = [int(r) for r in np.nonzero(refrigerators_demand)[0] if r != 0]
    assigned_refrigerators_demands = list(refrigerators_demand[assigned_refrigerators_unique])

    # a route is the list of the refrigerators it visits, without the depot: [5] is depot -> 5 -> depot
    routes = [[assigned_refrigerators_unique[i]] for i in range(len(assigned_refrigerators_unique))]
    qties = [[assigned_refrigerators_demands[i], 0] for i in range(len(assigned_refrigerators_unique))]

    return routes, qties

def get_route_plot_format(routes, qties):
    out = []
    for route, route_qties in zip(routes, qties):
        route = [0] + route + [0]  # the truck leaves from and comes back to the depot
        for i, arrival_point in enumerate(route[1:]):
            departure_point = route[i]
            qty = route_qties[i]
            out.append([departure_point, arrival_point, qty])
    out = np.asarray(out)
    return out

def get_truck_emissions(candidates_coords, route, qties):
    departure_points = candidates_coords[route[:-1]]
    arrival_points = candidates_coords[route[1:]]
    arcs_length = np.linalg.norm(departure_points - arrival_points, axis=1) / HM_PER_KM
    emissions = sum(get_co2(distance,
                            qty,
                            vehicle="truck",
                            include_tare=True,
                            include_build=True)
                          for distance, qty in zip(arcs_length, qties))
    return emissions

def apply_clarke_wright_modified(candidates_coords,
                                 refrigerators_demand,
                                 truck_capacity,
                                 include_tare,
                                 include_build):
    routes, qties = get_flower_routes(refrigerators_demand)
    if not routes:  # every client goes to the depot: no truck route
        return np.empty((0, 3))
    # km between every pair of candidates, computed once (row/column 0 = depot)
    distance_matrix = cdist(candidates_coords, candidates_coords) / HM_PER_KM
    route_demands, route_lengths = get_flower_info(distance_matrix, routes, refrigerators_demand)

    # savings[i, j] = saving of appending route j after route i (-inf if the merge is not allowed)
    savings = get_flower_savings(routes,
                                 route_demands,
                                 route_lengths,
                                 distance_matrix,
                                 truck_capacity,
                                 include_tare,
                                 include_build)

    while True:
        # best merge among the current routes
        tail_route_label, head_route_label = map(int, np.unravel_index(np.argmax(savings), savings.shape))
        if savings[tail_route_label, head_route_label] <= 0:  # no merge reduces the emissions anymore
            break
        tail = routes[tail_route_label][-1]
        head = routes[head_route_label][0]

        routes[tail_route_label] = routes[tail_route_label] + routes[head_route_label]
        qties[tail_route_label] = list(np.array(qties[tail_route_label][:-1] + route_demands[head_route_label])) + qties[head_route_label]
        route_demands[tail_route_label] += route_demands[head_route_label]
        # the arcs tail -> depot and depot -> head are replaced by the arc tail -> head
        route_lengths[tail_route_label] += (route_lengths[head_route_label] -
                                            distance_matrix[0, head] -
                                            distance_matrix[0, tail] +
                                            distance_matrix[tail, head]
                                            )
        # the head route is now part of the tail route: it can't be merged anymore
        routes[head_route_label] = []
        savings[head_route_label, :] = -np.inf
        savings[:, head_route_label] = -np.inf

        # the merged route has a new tail, demand and length: recompute its row and column
        update_savings(tail_route_label,
                       savings,
                       routes,
                       route_demands,
                       route_lengths,
                       distance_matrix,
                       truck_capacity,
                       include_tare,
                       include_build)

    # keep only the routes not emptied by a merge
    qties = [q for r, q in zip(routes, qties) if r]
    routes = [r for r in routes if r]

    out = get_route_plot_format(routes, qties)
    return out


def get_flower_info(distance_matrix, flower_routes, refrigerators_demand):
    route_demands = []
    route_lengths = []

    for route in flower_routes:
        route_demands.append(np.sum(refrigerators_demand[route]))
        full_route = [0] + route + [0]  # with the depot at both ends
        route_lengths.append(np.sum(distance_matrix[full_route[:-1], full_route[1:]]))

    route_demands = np.asarray(route_demands)
    route_lengths = np.asarray(route_lengths)

    return route_demands, route_lengths

def compute_route_saving(depot_head_distance,
                         depot_tail_distance,
                         tail_head_distance,
                         route_demand,
                         route_length,
                         include_tare,
                         include_build):
    def get_co2_truck(distance, qty, include_tare, include_build):
        return get_co2(distance, qty, "truck", include_tare, include_build)

    # arcs added or removed by the merge: whole cost (load + tare and building if the problem includes them)
    # extra load carried on the arcs of the tail route: load only (tare and building are already counted)
    return (get_co2_truck(depot_head_distance, route_demand, include_tare, include_build) +
            get_co2_truck(depot_tail_distance, 0, include_tare, include_build) +
            get_co2_truck(depot_tail_distance, route_demand, include_tare=False, include_build=False) -
            get_co2_truck(tail_head_distance, route_demand, include_tare, include_build) -
            get_co2_truck(route_length, route_demand, include_tare=False, include_build=False)
            )

def get_merge_saving(tail_route_label,
                     head_route_label,
                     routes,
                     route_demands,
                     route_lengths,
                     distance_matrix,
                     truck_capacity,
                     include_tare,
                     include_build):
    """
    Saving (g of CO2) of appending route head_route_label after route tail_route_label.
    -inf if the merge is not allowed: same route, route emptied by a previous merge, or truck capacity exceeded.
    """
    if (tail_route_label == head_route_label
            or not routes[tail_route_label]
            or not routes[head_route_label]
            or route_demands[tail_route_label] + route_demands[head_route_label] > truck_capacity):
        return -np.inf
    tail = routes[tail_route_label][-1]
    head = routes[head_route_label][0]
    return compute_route_saving(distance_matrix[0, head],
                                distance_matrix[0, tail],
                                distance_matrix[tail, head],
                                route_demands[head_route_label],
                                route_lengths[tail_route_label],
                                include_tare,
                                include_build)

def get_flower_savings(flower_routes,
                       route_demands,
                       route_lengths,
                       distance_matrix,
                       truck_capacity,
                       include_tare,
                       include_build):
    """Matrix n_routes x n_routes: savings[i, j] = saving of appending route j after route i (-inf if not allowed)."""
    n_routes = len(flower_routes)
    savings = np.full((n_routes, n_routes), -np.inf)
    for tail_route_label, head_route_label in product(range(n_routes), range(n_routes)):
        savings[tail_route_label, head_route_label] = get_merge_saving(tail_route_label,
                                                                       head_route_label,
                                                                       flower_routes,
                                                                       route_demands,
                                                                       route_lengths,
                                                                       distance_matrix,
                                                                       truck_capacity,
                                                                       include_tare,
                                                                       include_build)
    return savings

def update_savings(merged_route_label,
                   savings,
                   routes,
                   route_demands,
                   route_lengths,
                   distance_matrix,
                   truck_capacity,
                   include_tare,
                   include_build):
    """
    Recompute, in place, the savings of the route just merged: its row (merged route followed by another one)
    and its column (another route followed by the merged route). The other savings don't change.
    """
    for other_route_label in range(len(routes)):
        savings[merged_route_label, other_route_label] = get_merge_saving(merged_route_label,
                                                                          other_route_label,
                                                                          routes,
                                                                          route_demands,
                                                                          route_lengths,
                                                                          distance_matrix,
                                                                          truck_capacity,
                                                                          include_tare,
                                                                          include_build)
        savings[other_route_label, merged_route_label] = get_merge_saving(other_route_label,
                                                                          merged_route_label,
                                                                          routes,
                                                                          route_demands,
                                                                          route_lengths,
                                                                          distance_matrix,
                                                                          truck_capacity,
                                                                          include_tare,
                                                                          include_build)

if __name__ == "__main__":
    # run from the repository root with: python -m src.solver.scenario3.location_routing_metaheuristic
    from src import Problem3
    from src.helpers.data_getter import INSTANCES_DIR

    candidates_coords = np.loadtxt(INSTANCES_DIR / "candidates" / "01_grid20.csv", delimiter=",")
    problem = Problem3(instance=1, include_tare=True, include_build=True)

    assigned_refrigerators, refrigerators_demand = assign_closest_refrigerator(problem, candidates_coords)

    truck_routing_solution = apply_clarke_wright_modified(candidates_coords, refrigerators_demand,
                                                          truck_capacity=problem.capacity,
                                                          include_tare=problem.include_tare,
                                                          include_build=problem.include_build)