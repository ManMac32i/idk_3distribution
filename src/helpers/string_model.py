import pandas as pd


def string_to_routes(S):
    # [0, 3, 1, 0, 0, 2, 0] -> [[0, 3, 1, 0], [0, 2, 0]]
    # consecutive zeros (0, 0) are unused trucks and give no route
    routes = []
    current_route = [0]
    for v in S[1:]:
        if v == 0:
            if len(current_route) > 1:  # the trip visited at least one client
                routes.append(current_route + [0])
            current_route = [0]
        else:
            current_route.append(v)
    return routes

def string_to_arcs(problem, S):
    """Arcs of a string solution in the common format of scenario 2.

    Returns:
        DataFrame with columns i, j, q: one row per arc used, q = load on the arc in tonnes
        (the truck leaves the depot full and the load decreases after each delivery).
    """
    arcs = []
    for r in string_to_routes(S):
        load = sum(problem.demands_kg[node] for node in r)
        for a, b in zip(r[:-1], r[1:]):
            arcs.append([a, b, round(load / 1000, 2)])
            load -= problem.demands_kg[b]
    return pd.DataFrame(arcs, columns=['i', 'j', 'q'])

if __name__=='__main__':
    routes = string_to_routes([0, 3, 1, 0, 0, 2, 0])
    print(routes)
