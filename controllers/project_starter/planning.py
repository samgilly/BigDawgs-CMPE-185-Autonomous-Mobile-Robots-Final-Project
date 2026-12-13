"""Grid planning interfaces for the CMPE 185 project."""

from __future__ import annotations

import heapq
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
    


class DStarLitePlanner:
    """Incremental 8-connected D* Lite planner.

    The planner keeps its ``g``/``rhs`` values between calls. When a new
    inflated occupancy grid is supplied, changed cells and their nearby
    predecessors are repaired before the next path is extracted. A* remains
    available as the controller's fallback planner.
    """

    _INF = float("inf")
    _SQRT_TWO = 2**0.5

    def __init__(self) -> None:
        self.grid = None
        self._grid_signature: tuple[tuple[int, ...], ...] | None = None
        self._goal: tuple[int, int] | None = None
        self._start: tuple[int, int] | None = None
        self._km = 0.0
        self._g: dict[tuple[int, int], float] = {}
        self._rhs: dict[tuple[int, int], float] = {}
        self._open: list[tuple[float, float, int, tuple[int, int]]] = []
        self._counter = 0
        self.last_expansions = 0

    @staticmethod
    def _octile_distance(
        first: tuple[int, int],
        second: tuple[int, int],
    ) -> float:
        row_error = abs(first[0] - second[0])
        col_error = abs(first[1] - second[1])
        diagonal_steps = min(row_error, col_error)
        straight_steps = max(row_error, col_error) - diagonal_steps
        return diagonal_steps * DStarLitePlanner._SQRT_TWO + straight_steps

    def _heuristic(self, cell: tuple[int, int]) -> float:
        if self._start is None:
            return 0.0
        return self._octile_distance(self._start, cell)

    def _neighbors(self, cell: tuple[int, int]):
        """Yield all geometric neighbors, including blocked ones."""
        if self.grid is None:
            return
        row, col = cell
        for row_delta in (-1, 0, 1):
            for col_delta in (-1, 0, 1):
                if row_delta == 0 and col_delta == 0:
                    continue
                neighbor = (row + row_delta, col + col_delta)
                if self.grid.in_bounds(*neighbor):
                    yield neighbor

    def _edge_cost(
        self,
        first: tuple[int, int],
        second: tuple[int, int],
    ) -> float:
        """Return the directed cost from ``first`` to ``second``."""
        if self.grid is None:
            return self._INF
        if not self.grid.in_bounds(*first) or not self.grid.in_bounds(*second):
            return self._INF
        if self.grid.occupied(*first) or self.grid.occupied(*second):
            return self._INF

        row_delta = second[0] - first[0]
        col_delta = second[1] - first[1]
        if row_delta != 0 and col_delta != 0:
            side_a = (first[0] + row_delta, first[1])
            side_b = (first[0], first[1] + col_delta)
            if self.grid.occupied(*side_a) or self.grid.occupied(*side_b):
                return self._INF
            return self._SQRT_TWO
        return 1.0

    def _g_value(self, cell: tuple[int, int]) -> float:
        return self._g.get(cell, self._INF)

    def _rhs_value(self, cell: tuple[int, int]) -> float:
        return self._rhs.get(cell, self._INF)

    def _calculate_key(self, cell: tuple[int, int]) -> tuple[float, float]:
        best_known = min(self._g_value(cell), self._rhs_value(cell))
        return (
            best_known + self._heuristic(cell) + self._km,
            best_known,
        )

    @staticmethod
    def _key_is_less(
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> bool:
        epsilon = 1e-9
        if first[0] < second[0] - epsilon:
            return True
        if abs(first[0] - second[0]) <= epsilon:
            return first[1] < second[1] - epsilon
        return False

    @staticmethod
    def _keys_match(
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> bool:
        return (
            abs(first[0] - second[0]) <= 1e-9
            and abs(first[1] - second[1]) <= 1e-9
        )

    def _push_open(self, cell: tuple[int, int]) -> None:
        key = self._calculate_key(cell)
        self._counter += 1
        heapq.heappush(
            self._open,
            (key[0], key[1], self._counter, cell),
        )

    def _peek_open(self) -> tuple[tuple[float, float], tuple[int, int] | None]:
        """Return the current queue minimum, discarding stale entries."""
        while self._open:
            key_one, key_two, _, cell = self._open[0]
            queued_key = (key_one, key_two)
            current_key = self._calculate_key(cell)
            if self._g_value(cell) == self._rhs_value(cell):
                heapq.heappop(self._open)
                continue
            if not self._keys_match(queued_key, current_key):
                # A changed start position shifts every key by a different
                # heuristic amount. Re-key the still-inconsistent vertex
                # instead of throwing away the only queued copy.
                heapq.heappop(self._open)
                self._push_open(cell)
                continue
            return queued_key, cell
        return (self._INF, self._INF), None

    def _pop_open(self) -> tuple[tuple[float, float], tuple[int, int]]:
        key_one, key_two, _, cell = heapq.heappop(self._open)
        return (key_one, key_two), cell

    def _update_vertex(self, cell: tuple[int, int]) -> None:
        if self._goal is None:
            return

        if cell != self._goal:
            successor_values = (
                self._edge_cost(cell, neighbor) + self._g_value(neighbor)
                for neighbor in self._neighbors(cell)
            )
            self._rhs[cell] = min(successor_values, default=self._INF)

        if self._g_value(cell) != self._rhs_value(cell):
            self._push_open(cell)

    def _initialize(
        self,
        occupancy_grid,
        start: tuple[int, int],
        goal: tuple[int, int],
    ) -> None:
        self.grid = occupancy_grid
        self._grid_signature = tuple(tuple(row) for row in occupancy_grid.cells)
        self._goal = goal
        self._start = start
        self._km = 0.0
        self._g = {}
        self._rhs = {goal: 0.0}
        self._open = []
        self._counter = 0
        self._push_open(goal)

    def _update_changed_cells(self, occupancy_grid) -> None:
        new_signature = tuple(tuple(row) for row in occupancy_grid.cells)
        if self._grid_signature == new_signature:
            return

        old_signature = self._grid_signature or ()
        changed: set[tuple[int, int]] = set()
        for row in range(occupancy_grid.height):
            for col in range(occupancy_grid.width):
                old_value = (
                    old_signature[row][col]
                    if row < len(old_signature)
                    and col < len(old_signature[row])
                    else None
                )
                if old_value != new_signature[row][col]:
                    changed.add((row, col))

        self.grid = occupancy_grid
        self._grid_signature = new_signature

        # A changed cell affects its own rhs, nearby predecessors, and the
        # diagonal corner-cutting checks around it. The two-cell neighborhood
        # is conservative and remains small for a LiDAR update.
        affected: set[tuple[int, int]] = set(changed)
        for row, col in changed:
            for row_delta in (-2, -1, 0, 1, 2):
                for col_delta in (-2, -1, 0, 1, 2):
                    candidate = (row + row_delta, col + col_delta)
                    if occupancy_grid.in_bounds(*candidate):
                        affected.add(candidate)

        for cell in affected:
            self._update_vertex(cell)

    def _compute_shortest_path(self) -> None:
        if self._start is None or self.grid is None:
            return

        self.last_expansions = 0
        expansion_limit = max(1000, self.grid.width * self.grid.height * 20)

        while True:
            top_key, top_cell = self._peek_open()
            start_key = self._calculate_key(self._start)
            if (
                not self._key_is_less(top_key, start_key)
                and self._rhs_value(self._start) == self._g_value(self._start)
            ):
                return
            if top_cell is None or self.last_expansions >= expansion_limit:
                return

            old_key, cell = self._pop_open()
            new_key = self._calculate_key(cell)
            if self._key_is_less(old_key, new_key):
                self._push_open(cell)
            elif self._g_value(cell) > self._rhs_value(cell):
                self._g[cell] = self._rhs_value(cell)
                for predecessor in self._neighbors(cell):
                    self._update_vertex(predecessor)
            else:
                self._g[cell] = self._INF
                self._update_vertex(cell)
                for predecessor in self._neighbors(cell):
                    self._update_vertex(predecessor)
            self.last_expansions += 1

    def _extract_path(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
    ) -> list[tuple[int, int]]:
        if self._g_value(start) == self._INF or self.grid is None:
            return []

        path = [start]
        current = start
        visited = {start}
        max_path_length = self.grid.width * self.grid.height + 1

        while current != goal and len(path) <= max_path_length:
            candidates = []
            for neighbor in self._neighbors(current):
                edge_cost = self._edge_cost(current, neighbor)
                if edge_cost == self._INF:
                    continue
                total = edge_cost + self._g_value(neighbor)
                if total == self._INF:
                    continue
                candidates.append(
                    (
                        total,
                        self._octile_distance(neighbor, goal),
                        neighbor,
                    )
                )

            if not candidates:
                return []

            _, _, next_cell = min(candidates)
            if next_cell in visited:
                return []
            path.append(next_cell)
            visited.add(next_cell)
            current = next_cell

        return path if current == goal else []

    def plan(
        self,
        occupancy_grid,
        start: tuple[int, int],
        goal: tuple[int, int],
    ) -> list[tuple[int, int]]:
        """Return a path, repairing the previous search when the map changes."""
        if not occupancy_grid.in_bounds(*start):
            return []
        if not occupancy_grid.in_bounds(*goal):
            return []
        if occupancy_grid.occupied(*start) or occupancy_grid.occupied(*goal):
            return []

        needs_initialize = (
            self.grid is None
            or self._goal != goal
            or self._start is None
        )
        if needs_initialize:
            self._initialize(occupancy_grid, start, goal)
        else:
            previous_start = self._start
            self._update_changed_cells(occupancy_grid)
            self._km += self._octile_distance(previous_start, start)
            self._start = start

        self._compute_shortest_path()
        return self._extract_path(start, goal)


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

