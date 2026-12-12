"""Grid planning interfaces for the CMPE 185 project."""

from __future__ import annotations

from math import hypot


def reconstruct_path(came_from: dict, current: tuple[int, int]) -> list[tuple[int, int]]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar(
    occupancy_grid,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    """Plan a collision-free path using A* on an inflated occupancy grid."""

    if not occupancy_grid.in_bounds(*start):
        return []

    if not occupancy_grid.in_bounds(*goal):
        return []

    if occupancy_grid.occupied(*start):
        return []

    if occupancy_grid.occupied(*goal):
        return []

    # 8-connected grid: cardinal moves plus diagonals.
    motions = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 2**0.5),
        (-1, 1, 2**0.5),
        (1, -1, 2**0.5),
        (1, 1, 2**0.5),
    ]

    def heuristic(cell: tuple[int, int]) -> float:
        row_error = abs(cell[0] - goal[0])
        col_error = abs(cell[1] - goal[1])
        diagonal_steps = min(row_error, col_error)
        straight_steps = max(row_error, col_error) - diagonal_steps
        return diagonal_steps * (2**0.5) + straight_steps

    import heapq

    open_set = []
    heapq.heappush(open_set, (heuristic(start), 0.0, start))

    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    cost_so_far = {start: 0.0}

    while open_set:
        _, current_cost, current = heapq.heappop(open_set)

        if current == goal:
            return reconstruct_path(came_from, current)

        # Ignore stale priority-queue entries.
        if current_cost > cost_so_far[current]:
            continue

        for row_delta, col_delta, move_cost in motions:
            neighbor = (
                current[0] + row_delta,
                current[1] + col_delta,
            )

            if not occupancy_grid.in_bounds(*neighbor):
                continue

            if occupancy_grid.occupied(*neighbor):
                continue

            # Prevent diagonal corner cutting.
            if row_delta != 0 and col_delta != 0:
                side_a = (
                    current[0] + row_delta,
                    current[1],
                )
                side_b = (
                    current[0],
                    current[1] + col_delta,
                )

                if (
                    occupancy_grid.occupied(*side_a)
                    or occupancy_grid.occupied(*side_b)
                ):
                    continue

            new_cost = current_cost + move_cost

            if new_cost < cost_so_far.get(neighbor, float("inf")):
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                priority = new_cost + heuristic(neighbor)
                heapq.heappush(
                    open_set,
                    (priority, new_cost, neighbor),
                )

    return []
    """Plan a collision-free grid path.

    STUDENT TODO: implement A* using the pseudocode in
    `docs/astar_pseudocode.md`. Use the inflated map, reject diagonal corner
    cutting, and return an empty list when no path exists.
    """
   # _ = occupancy_grid, start, goal
    #raise NotImplementedError("Students implement A* in planning.py")
    


def simplify_world_path(path: list[tuple[float, float]], minimum_spacing: float = 0.15) -> list[tuple[float, float]]:
    """Remove waypoints that are much closer than the controller needs."""
    if not path:
        return []
    simplified = [path[0]]
    for point in path[1:-1]:
        if hypot(point[0] - simplified[-1][0], point[1] - simplified[-1][1]) >= minimum_spacing:
            simplified.append(point)
    if len(path) > 1:
        simplified.append(path[-1])
    return simplified

