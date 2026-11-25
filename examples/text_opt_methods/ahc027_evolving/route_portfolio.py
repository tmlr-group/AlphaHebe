"""Standalone ahc027 solver that scores a bounded set of legal closed walks."""

import itertools
import sys

ROUTE_POLICY = {"variants": [], "shortcut_windows": []}

DIRECTIONS = "RDLU"
DFS_ORDERS = tuple("".join(order) for order in itertools.permutations(DIRECTIONS))


def passages(n, horizontal, vertical):
    graph = []
    for i in range(n):
        for j in range(n):
            cell = i * n + j
            graph.append(
                (
                    cell + 1 if j + 1 < n and vertical[i][j] == 48 else -1,
                    cell + n if i + 1 < n and horizontal[i][j] == 48 else -1,
                    cell - 1 if j > 0 and vertical[i][j - 1] == 48 else -1,
                    cell - n if i > 0 and horizontal[i - 1][j] == 48 else -1,
                )
            )
    return graph


def ordered_passages(graph, dirt, order, priority):
    indices = [DIRECTIONS.index(direction) for direction in order]
    neighbors = [[edges[k] for k in indices if edges[k] >= 0] for edges in graph]
    if priority != "fixed":
        ranking = dirt if priority.startswith("dirt_") else [len(edges) for edges in neighbors]
        for edges in neighbors:
            edges.sort(key=ranking.__getitem__, reverse=priority.endswith("_desc"))
    return neighbors


def tour(neighbors, root, mode):
    seen = bytearray(len(neighbors))
    seen[root] = 1
    if mode == "bfs":
        children = [[] for _ in neighbors]
        queue = [root]
        for cell in queue:
            for target in neighbors[cell]:
                if not seen[target]:
                    seen[target] = 1
                    children[cell].append(target)
                    queue.append(target)
        neighbors = children
        seen = bytearray(len(neighbors))

    route = [root]

    def traverse(cell):
        seen[cell] = 1
        for target in neighbors[cell]:
            if not seen[target]:
                route.append(target)
                traverse(target)
                route.append(cell)

    traverse(root)
    return route


def dirt_numerator(route, dirt):
    """Sum weighted triangular visit gaps over one cycle, including wraparound."""
    length = len(route) - 1
    first = [-1] * len(dirt)
    last = [-1] * len(dirt)
    total = 0
    for step, cell in enumerate(route[:-1]):
        if last[cell] >= 0:
            gap = step - last[cell]
            total += dirt[cell] * gap * (gap - 1) // 2
        else:
            first[cell] = step
        last[cell] = step
    for cell, cost in enumerate(dirt):
        gap = length + first[cell] - last[cell]
        total += cost * gap * (gap - 1) // 2
    return total


def shortcut(route, graph, window):
    """Replace a subwalk with one legal edge when every removed visit is redundant."""
    counts = [0] * len(graph)
    for cell in route[:-1]:
        counts[cell] += 1
    shortened = [route[0]]
    start = 0
    end = len(route) - 1
    while start < end:
        for target in range(min(start + window, end), start + 1, -1):
            if route[target] not in graph[route[start]]:
                continue
            removed = route[start + 1 : target]
            for cell in removed:
                counts[cell] -= 1
            if all(counts[cell] > 0 for cell in removed):
                break
            for cell in removed:
                counts[cell] += 1
        else:
            target = start + 1
        shortened.append(route[target])
        start = target
    return shortened


def best_walk(n, graph, dirt, policy):
    roots = {
        "origin": 0,
        "center": (n // 2) * n + n // 2,
        "far_corner": n * n - 1,
        "top_right": n - 1,
        "bottom_left": (n - 1) * n,
        "dirtiest": max(range(len(dirt)), key=dirt.__getitem__),
        "cleanest": min(range(len(dirt)), key=dirt.__getitem__),
    }
    best = None
    best_cost = 0

    def consider(route):
        nonlocal best, best_cost
        cost = dirt_numerator(route, dirt)
        if best is None or cost * (len(best) - 1) < best_cost * (len(route) - 1):
            best, best_cost = route, cost

    variants = [("dfs", "origin", order, "fixed") for order in DFS_ORDERS]
    variants.extend(policy["variants"])
    for mode, root, order, priority in variants:
        neighbors = ordered_passages(graph, dirt, order, priority)
        consider(tour(neighbors, roots[root], mode))
    for window in policy["shortcut_windows"]:
        consider(shortcut(best, graph, window))
    return best


def main():
    data = sys.stdin.buffer.read().split()
    n = int(data[0])
    graph = passages(n, data[1:n], data[n : 2 * n])
    dirt = list(map(int, data[2 * n :]))
    sys.setrecursionlimit(10_000)
    route = best_walk(n, graph, dirt, ROUTE_POLICY)[:-1]
    origin = route.index(0)
    route = route[origin:] + route[:origin] + [0]
    moves = {1: "R", n: "D", -1: "L", -n: "U"}
    print("".join(moves[b - a] for a, b in zip(route, route[1:], strict=False)))


if __name__ == "__main__":
    main()
