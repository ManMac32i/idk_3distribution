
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

if __name__=='__main__':
    routes = string_to_routes([0, 3, 1, 0, 0, 2, 0])
    print(routes)
