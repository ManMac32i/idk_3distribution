# Scenario 3: location-routing problem solved with a metaheuristic.
# Same problem and inputs as location_routing_gurobi, for instances too large for the exact model.
import numpy as np
from scipy.spatial.distance import cdist
from itertools import product

from src.helpers import HM_PER_KM, FRIDGE_EMISIONS, BIKE_MAX_DEMAND, BIKE_MAX_ROUND_TRIP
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
    car_emissions = sum(get_co2_roundtrip(distances_by_car[i],
                                          demands_by_car[i],
                                          vehicle="car",
                                          include_tare=False,
                                          include_build=False)
                        for i in range(len(demands_by_car)))

    refr_distance_matrix = cdist(candidates_coords, candidates_coords) / HM_PER_KM
    truck_emissions = sum(get_co2(refr_distance_matrix[int(i),int(j)],
                                  q,
                                  vehicle="truck",
                                  include_tare=True,
                                  include_build=True)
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

    routes = [[0, assigned_refrigerators_unique[i], 0] for i in range(len(assigned_refrigerators_unique))]
    qties = [[assigned_refrigerators_demands[i], 0] for i in range(len(assigned_refrigerators_unique))]

    return routes, qties

def get_route_plot_format(routes, qties):
    out = []
    for route, route_qties in zip(routes, qties):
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

def apply_clarke_wright_modified(candidates_coords, refrigerators_demand, truck_capacity):
    flower_routes, flower_qties = get_flower_routes(refrigerators_demand)
    if not flower_routes:  # every client goes to the depot: no truck route
        return np.empty((0, 3))
    (route_demands,
     route_heads,
     route_tails,
     route_lengths,
     depot_head_distances,
     depot_tail_distances,
     tail_head_distances) = get_flower_info(candidates_coords, flower_routes, refrigerators_demand)

    savings = get_flower_savings(flower_routes,
                                 route_demands,
                                 route_lengths,
                                 depot_head_distances,
                                 depot_tail_distances,
                                 tail_head_distances,
                                 truck_capacity)

    labels_sort_decreasing = savings[:, 2].argsort(descending=True)
    ind_to_drop = []
    savings_to_skip = set()
    for l in labels_sort_decreasing:
        if l in savings_to_skip:
            continue
        tail, head, saving = savings[l]
        tail_route_label = np.argwhere(route_tails == tail)[0, 0]
        head_route_label = np.argwhere(route_heads == head)[0, 0]
        ind_to_drop.append(head_route_label)

        flower_routes[tail_route_label] = flower_routes[tail_route_label][:-1] + flower_routes[head_route_label][1:]
        flower_qties[tail_route_label] = list(np.array(flower_qties[tail_route_label][:-1] + route_demands[head_route_label])) + flower_qties[head_route_label]
        route_demands[tail_route_label] += route_demands[head_route_label]
        route_tails[tail_route_label] = route_tails[head_route_label]
        route_lengths[tail_route_label] += (route_lengths[head_route_label] -
                                            depot_head_distances[head_route_label] -
                                            depot_tail_distances[tail_route_label] +
                                            tail_head_distances[tail_route_label,head_route_label]
                                            )
        # the merged route now ends where the head route ended: update the distances that depend
        # on its tail (only after the length update above, which needs the old ones)
        depot_tail_distances[tail_route_label] = depot_tail_distances[head_route_label]
        tail_head_distances[tail_route_label, :] = tail_head_distances[head_route_label, :]
        # the head route no longer exists: it must not be found by np.argwhere(route_heads/route_tails == ...)
        route_heads[head_route_label] = -1
        route_tails[head_route_label] = -1

        savings, new_savings_to_skip = update_savings(l,
                                                      int(tail),
                                                      int(head),
                                                      tail_route_label,
                                                      head_route_label,
                                                      savings,
                                                      route_demands,
                                                      route_heads,
                                                      route_tails,
                                                      route_lengths,
                                                      depot_head_distances,
                                                      depot_tail_distances,
                                                      tail_head_distances,
                                                      truck_capacity)
        savings_to_skip = savings_to_skip | new_savings_to_skip

    to_drop = set(ind_to_drop)
    routes = [r for i, r in enumerate(flower_routes) if i not in to_drop]
    qties = [q for i, q in enumerate(flower_qties) if i not in to_drop]

    out = get_route_plot_format(routes, qties)
    return out


def get_flower_info(candidates_coords, flower_routes, refrigerators_demand):
    route_demands = []
    route_heads = []
    route_tails = []
    route_lengths = []

    for route in flower_routes:
        route_demands.append(np.sum(refrigerators_demand[route[1:-1]]))
        route_heads.append(route[1])
        route_tails.append(route[-2])
        route_lengths.append(np.sum(np.linalg.norm(candidates_coords[route[:-1], :] - candidates_coords[route[1:], :], axis=1)) / HM_PER_KM)

    route_demands = np.asarray(route_demands)
    route_heads = np.asarray(route_heads)
    route_tails = np.asarray(route_tails)
    route_lengths = np.asarray(route_lengths)

    depot_head_distances = np.linalg.norm([candidates_coords[0]] - candidates_coords[route_heads], axis=1) / HM_PER_KM
    depot_tail_distances = np.linalg.norm([candidates_coords[0]] - candidates_coords[route_tails], axis=1) / HM_PER_KM
    tail_head_distances = cdist(candidates_coords[route_tails], candidates_coords[route_heads]) / HM_PER_KM

    return (route_demands,
            route_heads,
            route_tails,
            route_lengths,
            depot_head_distances,
            depot_tail_distances,
            tail_head_distances)

def compute_route_saving(depot_head_distance,
                         depot_tail_distance,
                         tail_head_distance,
                         route_demand,
                         route_length):
    def get_co2_truck(distance, qty, include_tare, include_build):
        return get_co2(distance, qty, "truck", include_tare, include_build)

    return (get_co2_truck(depot_head_distance, route_demand, include_tare=True, include_build=True) +
            get_co2_truck(depot_tail_distance, 0, include_tare=True, include_build=True) +
            get_co2_truck(depot_tail_distance, route_demand, include_tare=False, include_build=False) -
            get_co2_truck(tail_head_distance, route_demand, include_tare=True, include_build=True) -
            get_co2_truck(route_length, route_demand, include_tare=False, include_build=False)
            )

def get_flower_savings(flower_routes,
                       route_demands,
                       route_lengths,
                       depot_head_distances,
                       depot_tail_distances,
                       tail_head_distance,
                       truck_capacity):

    n_routes = len(flower_routes)
    savings = []
    for tail_route_label, head_route_label in product(range(n_routes), range(n_routes)):
        tail = flower_routes[tail_route_label][-2]
        head = flower_routes[head_route_label][1]
        if tail_route_label == head_route_label or route_demands[tail_route_label] + route_demands[head_route_label] > truck_capacity:
            continue
        else:
            saving = compute_route_saving(depot_head_distances[head_route_label],
                                          depot_tail_distances[tail_route_label],
                                          tail_head_distance[tail_route_label, head_route_label],
                                          route_demands[head_route_label],
                                          route_lengths[tail_route_label])
            if saving > 0:
                savings.append([tail, head, saving])

    return np.array(savings).reshape(-1, 3)  # shape (0, 3) when no merge is possible

def update_savings(label,
                   tail,
                   head,
                   tail_route_label,
                   head_route_label,
                   savings,
                   route_demands,
                   route_heads,
                   route_tails,
                   route_lengths,
                   depot_head_distances,
                   depot_tail_distances,
                   tail_head_distance,
                   truck_capacity):
    savings_to_skip = set(np.flatnonzero(savings[:, 0] == tail)) | set(np.flatnonzero(savings[:, 1] == head))

    # the merged route is tail_route_label (head_route_label has been invalidated): its tail is the old tail of the head route
    merge_tail_r_ind = np.argwhere(savings[:, 0] == route_tails[tail_route_label]).flatten()
    merge_head_s_ind = np.argwhere(savings[:, 1] == route_heads[tail_route_label]).flatten()
    merge_indices = np.concatenate((merge_tail_r_ind, merge_head_s_ind))
    merge_tails = np.concatenate((np.full(len(merge_tail_r_ind), route_tails[tail_route_label]), savings[merge_head_s_ind, 0]))
    merge_heads = np.concatenate((savings[merge_tail_r_ind, 1], np.full(len(merge_head_s_ind), route_heads[tail_route_label])))

    for merge_ind, tail_tmp, head_tmp in zip(merge_indices, merge_tails, merge_heads):
        tail_routes = np.flatnonzero(route_tails == tail_tmp)
        head_routes = np.flatnonzero(route_heads == head_tmp)
        # old saving whose tail or head is no longer an end of a route (merged before): it can't be used anymore
        if len(tail_routes) == 0 or len(head_routes) == 0:
            savings_to_skip.add(int(merge_ind))
            continue
        tail_route_label_tmp = tail_routes[0]
        head_route_label_tmp = head_routes[0]
        if tail_route_label_tmp == head_route_label_tmp or route_demands[tail_route_label_tmp] + route_demands[head_route_label_tmp] > truck_capacity:
            savings_to_skip.add(int(merge_ind))
            continue
        saving_tmp = compute_route_saving(depot_head_distances[head_route_label_tmp],
                                          depot_tail_distances[tail_route_label_tmp],
                                          tail_head_distance[tail_route_label_tmp, head_route_label_tmp],
                                          route_demands[head_route_label_tmp],
                                          route_lengths[tail_route_label_tmp])
        if saving_tmp > 0:
            savings[merge_ind] = [tail_tmp, head_tmp, saving_tmp]
        else:
            savings_to_skip.add(int(merge_ind))

    return savings, savings_to_skip

if __name__ == "__main__":
    # run from the repository root with: python -m src.solver.scenario3.location_routing_metaheuristic
    from src import Problem3
    from src.helpers.data_getter import INSTANCES_DIR

    candidates_coords = np.loadtxt(INSTANCES_DIR / "candidates" / "01_grid20.csv", delimiter=",")
    problem = Problem3(instance=1, include_tare=True, include_build=True)

    assigned_refrigerators, refrigerators_demand = assign_closest_refrigerator(problem, candidates_coords)

    truck_routing_solution = apply_clarke_wright_modified(candidates_coords, refrigerators_demand, truck_capacity=problem.capacity)