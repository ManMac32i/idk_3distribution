# Scenario 3: location-routing problem solved with a metaheuristic.
# Same problem and inputs as location_routing_gurobi, for instances too large for the exact model.
import numpy as np
from scipy.spatial.distance import cdist

from src import Problem3
from src.helpers import HM_PER_KM, CAPACITIES, FRIDGE_EMISIONS, BIKE_MAX_DEMAND, BIKE_MAX_ROUND_TRIP
from src.helpers.co2_calculation import get_co2, get_co2_roundtrip

candidates_coords = np.loadtxt("/Users/gaia/Desktop/GitHub/idk_3distribution/instances/candidates/01_grid20.csv", delimiter=",")

def solve_location_routing_metaheuristic(problem, candidates):
    """Open refrigerators among the candidates and route the trucks (metaheuristic).

    Args:
        problem: Problem3 instance.
        candidates: numpy array (k, 2) of candidate sites in hm (from candidates_grid or candidates_kmeans).

    Returns:
        (solution | None, meta dict), like the other solution methods.
    """
    raise NotImplementedError

def calculate_emissions(problem: Problem3,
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
    refrigerator_emissions = FRIDGE_EMISIONS * len(np.unique(assigned_refrigerators))

    return car_emissions + truck_emissions + refrigerator_emissions

def assign_closest_refrigerator(problem: Problem3, candidates_coords):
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
        is_refrigerator_feasible = (client_demands[c] + refrigerators_demand) <= CAPACITIES["truck"]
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
        2d array in the form i, j, q, corresponding to flower routes: each refrigerator served independently and directly from the depot
    """
    assigned_refrigerators_unique = list(np.nonzero(refrigerators_demand)[0])
    assigned_refrigerators_demands = list(refrigerators_demand[refrigerators_demand > 0])

    routes_from_depot = np.array([list(np.zeros_like(assigned_refrigerators_unique)),
                          assigned_refrigerators_unique,
                          assigned_refrigerators_demands])
    routes_back = np.array([routes_from_depot[1,:], routes_from_depot[0,:], np.zeros_like(routes_from_depot[1,:])])
    initial_routes = np.concatenate((routes_from_depot.T, routes_back.T), axis=0)

    return initial_routes


if __name__ == "__main__":
    problem = Problem3(instance=1, include_tare=True, include_build=True)

    assigned_refrigerators, refrigerators_demand = assign_closest_refrigerator(problem, candidates_coords)

    initial_routes = get_flower_routes(refrigerators_demand)

    emissions = calculate_emissions(problem, candidates_coords, assigned_refrigerators, initial_routes)

    print('a')