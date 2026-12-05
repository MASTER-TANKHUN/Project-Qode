"""Deterministic, independent small-case oracles for the seed PQR corpus.

These are deliberately simple brute-force/reference implementations.  They do
not reuse candidate algorithms and stay at small sizes, making them suitable
for feedback and disjoint shadow/admission checks.  They establish correctness
against the artifact contract; they do not claim provenance from a missing
upstream problem statement.
"""

from __future__ import annotations

import collections
import functools
import itertools
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Callable

from .artifact import canonical_json, sha256_bytes


ORACLE_VERSION = "pqr-seed-oracles/1"


@dataclass(frozen=True)
class GeneratedCase:
    problem_id: str
    split: str
    io_mode: str
    payload: dict[str, Any]
    expected: Any
    validator: str = "exact"

    @property
    def input_sha256(self) -> str:
        return sha256_bytes(canonical_json(self.payload))

    @property
    def case_id(self) -> str:
        return f"{self.split}-{self.input_sha256[:16]}"

    def public_descriptor(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "input_sha256": self.input_sha256,
            "validator": self.validator,
        }


def _norm(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def _case(
    problem_id: str, split: str, *, stdin: str | None = None,
    args: list[Any] | None = None, expected: Any, validator: str = "exact",
) -> GeneratedCase:
    if (stdin is None) == (args is None):
        raise ValueError("exactly one of stdin or args is required")
    return GeneratedCase(
        problem_id=problem_id,
        split=split,
        io_mode="FUNCTION" if args is not None else "STDIN_STDOUT",
        payload={"args": args} if args is not None else {"stdin": stdin},
        expected=expected,
        validator=validator,
    )


def _minimum_covering_window(value: str) -> int:
    need = set(value)
    best = len(value)
    for left in range(len(value)):
        seen: set[str] = set()
        for right in range(left, len(value)):
            seen.add(value[right])
            if seen == need:
                best = min(best, right - left + 1)
                break
    return best


def _window_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    alphabet = "AaBbCcDd"
    for index in range(count):
        n = 1 + rng.randrange(1, 28)
        chars = alphabet[: 1 + rng.randrange(1, len(alphabet))]
        value = "".join(rng.choice(chars) for _ in range(n))
        out.append(_case("P-AD00AD02", split, args=[value], expected=_minimum_covering_window(value)))
    return out


def _tree_level_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(1, 40)
        arr = [rng.randint(-30, 30) for _ in range(n)]
        expected: list[list[int]] = []
        start, width = 0, 1
        while start < n:
            end = min(n, start + width)
            expected.append(sorted(arr[start:end]))
            start, width = end, width * 2
        out.append(_case("P-72BADCB5", split, args=[arr, n], expected=expected))
    return out


def _gcd_sum(n: int, k: int) -> int:
    total = 0
    for values in itertools.product(range(1, k + 1), repeat=n):
        g = 0
        for value in values:
            g = math.gcd(g, value)
        total += g
    return total % 1_000_000_007


def _gcd_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(2, 5)
        k = rng.randint(1, 6)
        out.append(_case("P-0D384C20", split, stdin=f"{n} {k}\n", expected=str(_gcd_sum(n, k))))
    return out


def _leader_answer(value: str) -> int:
    return min(
        sum(value[pos] == "W" for pos in range(leader))
        + sum(value[pos] == "E" for pos in range(leader + 1, len(value)))
        for leader in range(len(value))
    )


def _leader_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(2, 60)
        value = "".join(rng.choice("EW") for _ in range(n))
        out.append(_case("P-3918DA65", split, stdin=f"{n}\n{value}\n", expected=str(_leader_answer(value))))
    return out


def _jump_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(1, 35)
        move_count = rng.randint(8, 45)
        initial = [rng.randint(1, n) for _ in range(n)]
        powers = initial[:]
        operations: list[tuple[int, ...]] = []
        expected: list[str] = []
        for operation_index in range(move_count):
            query = operation_index == move_count - 1 or rng.random() >= 0.38
            position = rng.randrange(n)
            if query:
                operations.append((1, position + 1))
                jumps = 0
                while position < n:
                    last = position
                    position += powers[position]
                    jumps += 1
                expected.append(f"{last + 1} {jumps}")
            else:
                power = rng.randint(1, n)
                operations.append((0, position + 1, power))
                powers[position] = power
        lines = [f"{n} {move_count}", " ".join(map(str, initial))]
        lines.extend(" ".join(map(str, operation)) for operation in operations)
        out.append(_case(
            "P-B024A891", split, stdin="\n".join(lines) + "\n",
            expected="\n".join(expected),
        ))
    return out


def _merge_minimum(values: list[int]) -> int:
    start = tuple(values)
    seen = {start}
    queue = collections.deque([start])
    best = len(start)
    while queue:
        state = queue.popleft()
        best = min(best, len(state))
        for pos in range(len(state) - 1):
            if state[pos] != state[pos + 1]:
                continue
            nxt = state[:pos] + (state[pos] + 1,) + state[pos + 2:]
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return best


def _merge_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(1, 10)
        values = [rng.randint(1, 5) for _ in range(n)]
        stdin = f"{n}\n{' '.join(map(str, values))}\n"
        out.append(_case("P-9F311F7A", split, stdin=stdin, expected=str(_merge_minimum(values))))
    return out


def _boxes_answer(candies: list[int], colors: str, start: int, target: int) -> int:
    best = 10**9

    def search(last: int, total: int, cost: int, used: int) -> None:
        nonlocal best
        if total >= target:
            best = min(best, cost)
            return
        if cost >= best:
            return
        for pos in range(len(candies)):
            if used & (1 << pos):
                continue
            if last >= 0 and (candies[pos] <= candies[last] or colors[pos] == colors[last]):
                continue
            origin = start if last < 0 else last
            search(pos, total + candies[pos], cost + abs(pos - origin), used | (1 << pos))

    search(-1, 0, 0, 0)
    return -1 if best == 10**9 else best


def _box_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(1, 8)
        start = rng.randrange(n)
        candies = [rng.randint(1, 10) for _ in range(n)]
        colors = "".join(rng.choice("RGB") for _ in range(n))
        target = rng.randint(1, 30)
        stdin = (
            f"{n} {start + 1} {target}\n"
            f"{' '.join(map(str, candies))}\n{colors}\n"
        )
        out.append(_case(
            "P-F6E6E293", split, stdin=stdin,
            expected=str(_boxes_answer(candies, colors, start, target)),
        ))
    return out


def _diameter_values(
    n: int, edges: list[tuple[int, int, int, int]], samples: int,
) -> list[int]:
    graph: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
    for left, right, a, b in edges:
        graph[left].append((right, a, b))
        graph[right].append((left, a, b))
    coefficients: list[tuple[int, int]] = [(0, 0)]
    for source in range(n):
        stack = [(source, -1, 0, 0)]
        while stack:
            node, parent, a_sum, b_sum = stack.pop()
            if node > source:
                coefficients.append((a_sum, b_sum))
            for nxt, a, b in graph[node]:
                if nxt != parent:
                    stack.append((nxt, node, a_sum + a, b_sum + b))
    return [max(a * time + b for a, b in coefficients) for time in range(samples)]


def _diameter_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(1, 15)
        samples = rng.randint(1, 20)
        edges: list[tuple[int, int, int, int]] = []
        for node in range(1, n):
            edges.append((rng.randrange(node), node, rng.randint(0, 10), rng.randint(0, 30)))
        lines = [f"{n} {samples}"]
        lines.extend(f"{u + 1} {v + 1} {a} {b}" for u, v, a, b in edges)
        expected = " ".join(map(str, _diameter_values(n, edges, samples)))
        out.append(_case("P-DF8C72A7", split, stdin="\n".join(lines) + "\n", expected=expected))
    return out


def _valid_edge_assignment(
    n: int, edges: list[tuple[int, int]], assignment: list[int],
) -> bool:
    if len(assignment) != len(edges) or any(color <= 0 for color in assignment):
        return False
    incident = [set() for _ in range(n)]
    for edge_index, (left, right) in enumerate(edges):
        incident[left].add(assignment[edge_index])
        incident[right].add(assignment[edge_index])
    return all(len(colors) <= 2 for colors in incident)


def _edge_coloring_optimum(n: int, edges: list[tuple[int, int]]) -> int:
    edge_count = len(edges)
    assignment = [0] * edge_count
    incident = [set() for _ in range(n)]
    sizes: list[int] = []
    best = edge_count

    def search(index: int, color_count: int) -> None:
        nonlocal best
        if index == edge_count:
            best = min(best, max(sizes, default=0))
            return
        left, right = edges[index]
        for color in range(color_count + 1):
            is_new = color == color_count
            if is_new:
                sizes.append(0)
            if color not in incident[left] and len(incident[left]) == 2:
                if is_new:
                    sizes.pop()
                continue
            if color not in incident[right] and len(incident[right]) == 2:
                if is_new:
                    sizes.pop()
                continue
            if sizes[color] + 1 >= best:
                if is_new:
                    sizes.pop()
                continue
            added_left = color not in incident[left]
            added_right = color not in incident[right]
            incident[left].add(color)
            incident[right].add(color)
            sizes[color] += 1
            assignment[index] = color
            search(index + 1, color_count + int(is_new))
            sizes[color] -= 1
            if added_left:
                incident[left].remove(color)
            if added_right:
                incident[right].remove(color)
            if is_new:
                sizes.pop()

    search(0, 0)
    return best


def _edge_coloring_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(2, 8)
        edges = [(rng.randrange(node), node) for node in range(1, n)]
        optimum = _edge_coloring_optimum(n, edges)
        lines = ["1", str(n)]
        lines.extend(f"{left + 1} {right + 1}" for left, right in edges)
        expected = {"n": n, "edges": edges, "optimum": optimum}
        out.append(_case(
            "P-5D765F10", split, stdin="\n".join(lines) + "\n",
            expected=expected, validator="tree_edge_coloring",
        ))
    return out


def _shortest_path(adjacency: list[set[int]], source: int, target: int) -> int | None:
    distance = [-1] * len(adjacency)
    distance[source] = 0
    queue = collections.deque([source])
    while queue:
        node = queue.popleft()
        for nxt in adjacency[node]:
            if distance[nxt] < 0:
                distance[nxt] = distance[node] + 1
                queue.append(nxt)
    return None if distance[target] < 0 else distance[target]


def _complement_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(2, 35)
        source, target = rng.sample(range(n), 2)
        rows: list[tuple[str, list[int]]] = []
        adjacency: list[set[int]] = []
        for _node in range(n):
            complement = rng.random() < 0.5
            listed = sorted(value for value in range(n) if rng.random() < 0.22)
            rows.append(("C" if complement else "N", listed))
            adjacency.append(set(range(n)) - set(listed) if complement else set(listed))
        answer = _shortest_path(adjacency, source, target)
        lines = [f"{n} {source} {target}"]
        for kind, listed in rows:
            suffix = "" if not listed else " " + " ".join(map(str, listed))
            lines.append(f"{kind} {len(listed)}{suffix}")
        expected = "impossible" if answer is None else str(answer)
        out.append(_case("P-2B2FBD4A", split, stdin="\n".join(lines) + "\n", expected=expected))
    return out


def _ideal_path_fixed_point(
    n: int, edges: list[tuple[int, int]], source: int, target: int, k: int,
) -> int:
    """Reference oracle for the lexicographically minimal walk problem.

    This intentionally uses a direct monotone fixed point rather than the
    candidate's queue/pointer implementation.  A vertex is well-founded only
    when its smallest well-founded successor is smaller than every reachable
    successor that is not well-founded; otherwise a lower branch can keep
    improving the prefix indefinitely (typically through a cycle).
    """

    adjacency: list[list[int]] = [[] for _ in range(n)]
    reverse: list[list[int]] = [[] for _ in range(n)]
    for left, right in edges:
        adjacency[left].append(right)
        reverse[right].append(left)
    for row in adjacency:
        row.sort()

    reachable = [False] * n
    reachable[target] = True
    queue = collections.deque([target])
    while queue:
        node = queue.popleft()
        for predecessor in reverse[node]:
            if not reachable[predecessor]:
                reachable[predecessor] = True
                queue.append(predecessor)

    well_founded = [False] * n
    well_founded[target] = True
    changed = True
    while changed:
        changed = False
        for node in range(n):
            if not reachable[node] or well_founded[node]:
                continue
            good = [nxt for nxt in adjacency[node] if well_founded[nxt]]
            if not good:
                continue
            bad = [
                nxt for nxt in adjacency[node]
                if reachable[nxt] and not well_founded[nxt]
            ]
            if min(good) < (min(bad) if bad else n + 1):
                well_founded[node] = True
                changed = True

    if not well_founded[source]:
        return -1
    node = source
    for _ in range(k - 1):
        if node == target:
            return -1
        choices = [nxt for nxt in adjacency[node] if well_founded[nxt]]
        if not choices:
            return -1
        node = min(choices)
    return node + 1


def _ideal_path_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(2, 9)
        edges: list[tuple[int, int]] = []
        for left in range(n):
            for right in range(n):
                if left != right and rng.random() < 0.28:
                    edges.append((left, right))

        # Keep the random distribution broad while guaranteeing that the
        # oracle sees cyclic instances regularly instead of only DAGs.
        if n >= 3 and rng.random() < 0.65:
            cycle = list(range(rng.randint(2, n)))
            rng.shuffle(cycle)
            for index, left in enumerate(cycle):
                right = cycle[(index + 1) % len(cycle)]
                if (left, right) not in edges:
                    edges.append((left, right))

        source, target = rng.sample(range(n), 2)
        k = rng.randint(1, min(14, n + 4))
        lines = [f"{n} {len(edges)} 1"]
        lines.extend(f"{left + 1} {right + 1}" for left, right in edges)
        lines.append(f"{source + 1} {target + 1} {k}")
        expected = str(_ideal_path_fixed_point(n, edges, source, target, k))
        out.append(_case(
            "P-AC389AD3", split, stdin="\n".join(lines) + "\n", expected=expected,
        ))
    return out


def _guard_towers_bruteforce(points: list[tuple[int, int]]) -> tuple[int, int]:
    """Enumerate every two-coloring for an independent tiny-instance oracle."""

    n = len(points)
    distances = [[0] * n for _ in range(n)]
    for left in range(n):
        x_left, y_left = points[left]
        for right in range(left):
            x_right, y_right = points[right]
            distance = abs(x_left - x_right) + abs(y_left - y_right)
            distances[left][right] = distance
            distances[right][left] = distance

    best = None
    ways = 0
    for mask in range(1 << n):
        diameter = 0
        for left in range(n):
            for right in range(left):
                if ((mask >> left) & 1) == ((mask >> right) & 1):
                    diameter = max(diameter, distances[left][right])
        if best is None or diameter < best:
            best = diameter
            ways = 1
        elif diameter == best:
            ways += 1
    return int(best), ways


def _guard_tower_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(2, 8)
        chosen: set[tuple[int, int]] = set()
        while len(chosen) < n:
            chosen.add((rng.randint(0, 20), rng.randint(0, 20)))
        points = list(chosen)
        best, ways = _guard_towers_bruteforce(points)
        stdin = "\n".join([str(n)] + [f"{x} {y}" for x, y in points]) + "\n"
        out.append(_case(
            "P-96DA7C3D", split, stdin=stdin,
            expected=f"{best}\n{ways}",
        ))
    return out


def _steady_gene_bruteforce(gene: str) -> int:
    letters = "ACGT"
    target = len(gene) // 4
    total = [gene.count(letter) for letter in letters]
    if max(total) <= target:
        return 0
    best = len(gene)
    for left in range(len(gene)):
        inside = [0, 0, 0, 0]
        for right in range(left, len(gene)):
            inside[letters.index(gene[right])] += 1
            if all(total[index] - inside[index] <= target for index in range(4)):
                best = min(best, right - left + 1)
    return best


def _steady_gene_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    letters = "ACGT"
    for _ in range(count):
        n = 4 * rng.randint(1, 5)
        gene = "".join(rng.choice(letters) for _ in range(n))
        out.append(_case(
            "P-8B1671A1", split, args=[gene],
            expected=_steady_gene_bruteforce(gene),
        ))
    return out


def _bomb_minimum_bruteforce(
    positions: list[int], health: list[int], distance: int, damage: int,
) -> int:
    """Exhaustive small-instance interval DP, independent of the greedy oracle."""

    n = len(positions)
    demand = [(value + damage - 1) // damage for value in health]
    reach = []
    for left in range(n):
        right = left
        while right + 1 < n and positions[right + 1] - positions[left] <= 2 * distance:
            right += 1
        reach.append(right)
    cap = max(demand, default=0)

    @functools.lru_cache(maxsize=None)
    def search(index: int, covered: tuple[int, ...]) -> int:
        if index == n:
            return 0
        required = max(0, demand[index] - covered[index])
        best = cap * n + 1
        for bombs in range(required, cap + 1):
            updated = list(covered)
            for point in range(index, reach[index] + 1):
                updated[point] = min(demand[point], updated[point] + bombs)
            candidate = bombs + search(index + 1, tuple(updated))
            if candidate < best:
                best = candidate
        return best

    return search(0, (0,) * n)


def _bomb_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(2, 8)
        positions = sorted(rng.sample(range(0, 31), n))
        distance = rng.randint(0, 8)
        damage = rng.randint(1, 4)
        health = [rng.randint(1, 8) for _ in range(n)]
        lines = [f"{n} {distance} {damage}"]
        lines.extend(f"{x} {h}" for x, h in zip(positions, health))
        expected = _bomb_minimum_bruteforce(positions, health, distance, damage)
        out.append(_case(
            "P-C500941E", split, stdin="\n".join(lines) + "\n",
            expected=str(expected),
        ))
    return out


def _journey_distance_average(grid: list[str]) -> float:
    """All-pairs BFS oracle for tiny obstacle grids.

    The production solution uses the special non-attacking-obstacle structure,
    while this oracle deliberately computes every shortest path directly.
    """

    n = len(grid)
    m = len(grid[0])
    empty = [
        (row, col)
        for row in range(n)
        for col in range(m)
        if grid[row][col] == "."
    ]
    total = 0
    for source_row, source_col in empty:
        distances = [[-1] * m for _ in range(n)]
        distances[source_row][source_col] = 0
        queue = collections.deque([(source_row, source_col)])
        while queue:
            row, col = queue.popleft()
            for next_row, next_col in (
                (row - 1, col), (row + 1, col),
                (row, col - 1), (row, col + 1),
            ):
                if not (0 <= next_row < n and 0 <= next_col < m):
                    continue
                if grid[next_row][next_col] == "X":
                    continue
                if distances[next_row][next_col] != -1:
                    continue
                distances[next_row][next_col] = distances[row][col] + 1
                queue.append((next_row, next_col))
        for target_row, target_col in empty:
            distance = distances[target_row][target_col]
            if distance < 0:
                raise AssertionError("valid journey oracle grid must be connected")
            total += distance
    return total / (len(empty) * len(empty))


def _journey_valid_obstacles(n: int, m: int, obstacles: set[tuple[int, int]]) -> bool:
    rows: set[int] = set()
    columns: set[int] = set()
    for row, column in obstacles:
        if row in rows or column in columns:
            return False
        rows.add(row)
        columns.add(column)
    return all(
        not (abs(left_row - right_row) <= 1 and abs(left_col - right_col) <= 1)
        for (left_row, left_col), (right_row, right_col)
        in itertools.combinations(obstacles, 2)
    )


def _journey_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        kind = rng.randrange(5)
        n = rng.randint(2, 6)
        m = rng.randint(2, 6)
        obstacles: set[tuple[int, int]]

        if kind == 0:
            obstacles = set()
        elif kind == 1:
            obstacles = {(rng.randrange(n), rng.randrange(m))}
        elif kind == 2 and m >= 4:
            row = rng.randrange(n - 1)
            left = rng.randrange(1, m - 2)
            right = rng.randrange(left + 2, m)
            obstacles = {(row, left), (row + 1, right)}
        elif kind == 3 and n >= 4:
            column = rng.randrange(m - 1)
            top = rng.randrange(1, n - 2)
            bottom = rng.randrange(top + 2, n)
            obstacles = {(top, column), (bottom, column + 1)}
        else:
            obstacles = set()
            target = rng.randrange(min(4, n, m) + 1)
            cells = [(row, col) for row in range(n) for col in range(m)]
            for _attempt in range(200):
                candidate = set(rng.sample(cells, target))
                if _journey_valid_obstacles(n, m, candidate):
                    obstacles = candidate
                    break
            else:
                # The empty grid is always a valid fallback, and keeps the
                # generator total even if a future size distribution changes.
                obstacles = set()

        if not _journey_valid_obstacles(n, m, obstacles):
            raise AssertionError("journey generator produced invalid obstacles")
        grid = [
            "".join("X" if (row, col) in obstacles else "." for col in range(m))
            for row in range(n)
        ]
        expected = _journey_distance_average(grid)
        stdin = "\n".join([f"{n} {m}", *grid]) + "\n"
        out.append(_case(
            "P-40F1A6DF", split, stdin=stdin,
            expected=f"{expected:.12f}", validator="float",
        ))
    return out


def _fencing_perimeter_bruteforce(
    points: list[tuple[int, int]], slope: int,
) -> float:
    """Enumerate projection bounds for a tiny fixed-orientation rectangle."""

    along = [x + slope * y for x, y in points]
    across = [y - slope * x for x, y in points]
    along_choices = sorted(set(along))
    across_choices = sorted(set(across))
    best = math.inf
    for left in along_choices:
        for right in along_choices:
            if left > right or any(value < left or value > right for value in along):
                continue
            for bottom in across_choices:
                for top in across_choices:
                    if bottom > top:
                        continue
                    if any(value < bottom or value > top for value in across):
                        continue
                    perimeter = 2 * (right - left + top - bottom) / math.sqrt(
                        1 + slope * slope
                    )
                    best = min(best, perimeter)
    return best


def _fencing_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    slopes = (-1000, -3, -1, 0, 1, 4, 1000)
    for _ in range(count):
        n = rng.randint(2, 8)
        slope = rng.choice(slopes) if rng.random() < 0.45 else rng.randint(-8, 8)
        points = [
            (rng.randint(-30, 30), rng.randint(-30, 30))
            for _ in range(n)
        ]
        expected = _fencing_perimeter_bruteforce(points, slope)
        lines = [f"{n} {slope}"]
        lines.extend(f"{x} {y}" for x, y in points)
        out.append(_case(
            "P-6ADDA80C", split, stdin="\n".join(lines) + "\n",
            expected=f"{expected:.15f}", validator="float",
        ))
    return out


def _unicyclic_diameter_after_removal(
    n: int, edges: list[tuple[int, int, int]], removed: int,
) -> int | None:
    infinity = 10**30
    distances = [[infinity] * n for _ in range(n)]
    for vertex in range(n):
        distances[vertex][vertex] = 0
    for index, (left, right, weight) in enumerate(edges):
        if index == removed:
            continue
        distances[left][right] = weight
        distances[right][left] = weight
    for middle in range(n):
        for left in range(n):
            via_middle = distances[left][middle]
            if via_middle >= infinity:
                continue
            for right in range(n):
                candidate = via_middle + distances[middle][right]
                if candidate < distances[left][right]:
                    distances[left][right] = candidate
    if any(distances[left][right] >= infinity for left in range(n) for right in range(n)):
        return None
    return max(distances[left][right] for left in range(n) for right in range(n))


def _unicyclic_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(3, 8)
        edges: list[tuple[int, int, int]] = []
        used: set[tuple[int, int]] = set()
        for vertex in range(1, n):
            parent = rng.randrange(vertex)
            pair = (min(parent, vertex), max(parent, vertex))
            used.add(pair)
            edges.append((pair[0], pair[1], rng.randint(1, 25)))
        non_edges = [
            (left, right)
            for left in range(n)
            for right in range(left + 1, n)
            if (left, right) not in used
        ]
        left, right = rng.choice(non_edges)
        edges.append((left, right, rng.randint(1, 25)))
        rng.shuffle(edges)
        candidates = [
            _unicyclic_diameter_after_removal(n, edges, removed)
            for removed in range(n)
        ]
        feasible = [value for value in candidates if value is not None]
        if not feasible:
            raise AssertionError("unicyclic generator must have a removable cycle edge")
        lines = [str(n)]
        lines.extend(f"{left + 1} {right + 1} {weight}" for left, right, weight in edges)
        out.append(_case(
            "P-9AD5847D", split, stdin="\n".join(lines) + "\n",
            expected=str(min(feasible)),
        ))
    return out


def _tetragon_exists(points: list[tuple[int, int]]) -> bool:
    """Exact feasibility check for three equal-side midpoints."""

    for first, second, third in itertools.permutations(points):
        qx = second[0] - first[0]
        qy = second[1] - first[1]
        rx = third[0] - second[0]
        ry = third[1] - second[1]
        sx = rx - qx
        sy = ry - qy
        q_norm = qx * qx + qy * qy
        s_norm = sx * sx + sy * sy
        determinant = qx * sy - qy * sx
        if determinant == 0:
            continue

        numerator_x = q_norm * sy + qy * s_norm
        numerator_y = -(qx * s_norm + q_norm * sx)
        denominator = 2 * determinant

        def scaled(point: tuple[int, int]) -> tuple[int, int]:
            return point[0] * denominator, point[1] * denominator

        first_scaled = scaled(first)
        q_scaled = (qx * denominator, qy * denominator)
        r_scaled = rx * denominator, ry * denominator
        vertices = [
            (first_scaled[0] - numerator_x, first_scaled[1] - numerator_y),
            (first_scaled[0] + numerator_x, first_scaled[1] + numerator_y),
            (first_scaled[0] + 2 * q_scaled[0] - numerator_x,
             first_scaled[1] + 2 * q_scaled[1] - numerator_y),
            (first_scaled[0] + 2 * r_scaled[0] + numerator_x,
             first_scaled[1] + 2 * r_scaled[1] + numerator_y),
        ]

        turns = []
        for index in range(4):
            left = vertices[index]
            middle = vertices[(index + 1) % 4]
            right = vertices[(index + 2) % 4]
            ux = middle[0] - left[0]
            uy = middle[1] - left[1]
            vx = right[0] - middle[0]
            vy = right[1] - middle[1]
            turns.append(ux * vy - uy * vx)
        if not (all(value > 0 for value in turns) or all(value < 0 for value in turns)):
            continue

        side_norms = []
        for index in range(3):
            left = vertices[index]
            right = vertices[index + 1]
            side_norms.append((right[0] - left[0]) ** 2 + (right[1] - left[1]) ** 2)
        if side_norms[0] == side_norms[1] == side_norms[2]:
            return True
    return False


def _tetragon_cases(split: str, count: int, rng: random.Random) -> list[GeneratedCase]:
    out = []
    valid_template = [(0, 1), (1, 0), (2, 2)]
    for _ in range(count):
        choice = rng.random()
        if choice < 0.2:
            shift_x = rng.randrange(0, 9)
            shift_y = rng.randrange(0, 9)
            points = [(x + shift_x, y + shift_y) for x, y in valid_template]
        elif choice < 0.4:
            base = rng.randrange(0, 8)
            points = [(base, base), (base + 1, base + 1), (base + 2, base + 2)]
        else:
            all_points = [(x, y) for x in range(11) for y in range(11)]
            points = rng.sample(all_points, 3)
        exists = _tetragon_exists(points)
        line = "1\n" + " ".join(str(value) for point in points for value in point) + "\n"
        case = _case(
            "P-455F9408", split, stdin=line,
            expected={"exists": exists}, validator="tetragon",
        )
        case.payload["points"] = points
        out.append(case)
    return out


def _tree_exchange_cases(
    split: str, count: int, rng: random.Random,
) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(2, 8)

        def random_tree() -> list[tuple[int, int]]:
            edges = [(vertex, rng.randrange(1, vertex)) for vertex in range(2, n + 1)]
            rng.shuffle(edges)
            return edges

        edges1 = random_tree()
        edges2 = random_tree()
        lines = [str(n)]
        lines.extend(f"{left} {right}" for left, right in edges1)
        lines.extend(f"{left} {right}" for left, right in edges2)
        case = _case(
            "P-7B2931DA", split, stdin="\n".join(lines) + "\n",
            expected={"n": n, "optimum": n - 1}, validator="tree_exchange",
        )
        case.payload["n"] = n
        case.payload["edges1"] = edges1
        case.payload["edges2"] = edges2
        out.append(case)
    return out


def _sequence_prefix_bruteforce(pairs: list[tuple[int, int]]) -> int:
    """Enumerate reachable labelled states for a tiny sequence.

    Each move has cost equal to the change in the potential
    ``sum(a_i * b_i)``, so after reachability is enumerated the cheapest
    distinct state is just the minimum potential difference.
    """

    initial = tuple(a for a, _ in pairs)
    weights = [b for _, b in pairs]
    low = min(initial)
    high = max(initial) + len(pairs) + 1
    queue = collections.deque([initial])
    reached = {initial}
    while queue:
        state = queue.popleft()
        counts = collections.Counter(state)
        for index, value in enumerate(state):
            if counts[value] >= 2 and value < high:
                next_state = list(state)
                next_state[index] += 1
                next_state = tuple(next_state)
                if next_state not in reached:
                    reached.add(next_state)
                    queue.append(next_state)
            if value > low and counts.get(value - 1, 0):
                next_state = list(state)
                next_state[index] -= 1
                next_state = tuple(next_state)
                if next_state not in reached:
                    reached.add(next_state)
                    queue.append(next_state)

    initial_potential = sum(value * weight for value, weight in pairs)
    best = math.inf
    for state in reached:
        if len(set(state)) != len(state):
            continue
        potential = sum(value * weight for value, weight in zip(state, weights))
        best = min(best, potential - initial_potential)
    if best is math.inf:
        raise AssertionError("every sequence must have a reachable distinct state")
    return int(best)


def _sequence_optimization_cases(
    split: str, count: int, rng: random.Random,
) -> list[GeneratedCase]:
    out = []
    for _ in range(count):
        n = rng.randint(1, 5)
        weights = rng.sample(range(1, n + 1), n)
        pairs = [(rng.randint(1, 5), weights[index]) for index in range(n)]
        expected = [
            str(_sequence_prefix_bruteforce(pairs[:length]))
            for length in range(1, n + 1)
        ]
        lines = [str(n)]
        lines.extend(f"{a} {b}" for a, b in pairs)
        out.append(_case(
            "P-955B11FC", split, stdin="\n".join(lines) + "\n",
            expected="\n".join(expected),
        ))
    return out


_GENERATORS: dict[str, Callable[[str, int, random.Random], list[GeneratedCase]]] = {
    "P-AD00AD02": _window_cases,
    "P-72BADCB5": _tree_level_cases,
    "P-0D384C20": _gcd_cases,
    "P-3918DA65": _leader_cases,
    "P-B024A891": _jump_cases,
    "P-9F311F7A": _merge_cases,
    "P-F6E6E293": _box_cases,
    "P-DF8C72A7": _diameter_cases,
    "P-5D765F10": _edge_coloring_cases,
    "P-2B2FBD4A": _complement_cases,
    "P-AC389AD3": _ideal_path_cases,
    "P-96DA7C3D": _guard_tower_cases,
    "P-8B1671A1": _steady_gene_cases,
    "P-C500941E": _bomb_cases,
    "P-40F1A6DF": _journey_cases,
    "P-6ADDA80C": _fencing_cases,
    "P-9AD5847D": _unicyclic_cases,
    "P-955B11FC": _sequence_optimization_cases,
    "P-455F9408": _tetragon_cases,
    "P-7B2931DA": _tree_exchange_cases,
}


def supported_problem_ids() -> frozenset[str]:
    return frozenset(_GENERATORS)


def generate_cases(
    problem_id: str, split: str, *, count: int, seed: int,
    exclude_input_sha256: set[str] | frozenset[str] | None = None,
) -> list[GeneratedCase]:
    if split not in {"feedback", "admission"}:
        raise ValueError("split must be feedback or admission")
    if count < 1:
        raise ValueError("count must be positive")
    try:
        generator = _GENERATORS[problem_id]
    except KeyError as exc:
        raise KeyError(f"no independent oracle for {problem_id}") from exc
    rng = random.Random(f"{ORACLE_VERSION}:{problem_id}:{split}:{seed}")
    cases: list[GeneratedCase] = []
    seen: set[str] = set(exclude_input_sha256 or ())
    attempts = 0
    while len(cases) < count and attempts < count * 50:
        attempts += 1
        for case in generator(split, 1, rng):
            if case.input_sha256 not in seen:
                seen.add(case.input_sha256)
                cases.append(case)
    if len(cases) != count:
        raise RuntimeError(
            f"oracle could produce only {len(cases)}/{count} unique cases for "
            f"{problem_id}/{split}"
        )
    return cases


def validate_output(case: GeneratedCase, stdout: str) -> tuple[bool, Any]:
    if case.validator == "exact":
        if case.io_mode == "FUNCTION":
            try:
                actual = json.loads(stdout)
            except json.JSONDecodeError:
                return False, {"parse_error": "function output is not JSON"}
            return actual == case.expected, actual
        actual = _norm(stdout)
        return actual == _norm(str(case.expected)), actual

    if case.validator == "float":
        try:
            actual = float(stdout.strip())
            expected = float(case.expected)
        except (TypeError, ValueError):
            return False, {"parse_error": "non-numeric floating-point output"}
        if not math.isfinite(actual):
            return False, actual
        tolerance = 1e-7 * max(1.0, abs(expected))
        return abs(actual - expected) <= tolerance, actual

    if case.validator == "tree_edge_coloring":
        lines = [line.strip() for line in stdout.strip().splitlines() if line.strip()]
        if len(lines) != 2:
            return False, {"parse_error": "expected exactly two non-empty output lines"}
        try:
            reported = int(lines[0])
            assignment = list(map(int, lines[1].split()))
        except ValueError:
            return False, {"parse_error": "non-integer tree-coloring output"}
        expected = case.expected
        valid = _valid_edge_assignment(expected["n"], [tuple(edge) for edge in expected["edges"]], assignment)
        largest = max(collections.Counter(assignment).values(), default=0)
        accepted = valid and reported == expected["optimum"] and largest == reported
        return accepted, {
            "reported_optimum": reported,
            "largest_company": largest,
            "assignment_valid": valid,
        }

    if case.validator == "tetragon":
        tokens = stdout.split()
        expected_exists = bool(case.expected["exists"])
        if not tokens:
            return False, {"parse_error": "empty tetragon output"}
        verdict = tokens[0].upper()
        if verdict == "NO":
            return (not expected_exists and len(tokens) == 1), {"reported": "NO"}
        if verdict != "YES":
            return False, {"parse_error": "expected YES or NO"}
        if not expected_exists:
            return False, {"reported": "YES", "expected_exists": False}
        if len(tokens) != 9:
            return False, {"parse_error": "YES requires eight vertex coordinates"}
        try:
            coordinates = [float(token) for token in tokens[1:]]
        except ValueError:
            return False, {"parse_error": "non-numeric vertex coordinate"}
        if not all(math.isfinite(value) for value in coordinates):
            return False, {"parse_error": "non-finite vertex coordinate"}

        vertices = [
            (coordinates[2 * index], coordinates[2 * index + 1])
            for index in range(4)
        ]
        turns = []
        for index in range(4):
            left = vertices[index]
            middle = vertices[(index + 1) % 4]
            right = vertices[(index + 2) % 4]
            ux = middle[0] - left[0]
            uy = middle[1] - left[1]
            vx = right[0] - middle[0]
            vy = right[1] - middle[1]
            turns.append(ux * vy - uy * vx)
        turn_tolerance = 1e-8
        convex = (
            all(value > turn_tolerance for value in turns)
            or all(value < -turn_tolerance for value in turns)
        )
        if not convex:
            return False, {"reported": "YES", "convex": False}

        side_lengths = []
        for index in range(4):
            left = vertices[index]
            right = vertices[(index + 1) % 4]
            side_lengths.append(math.hypot(right[0] - left[0], right[1] - left[1]))
        scale = max(1.0, max(side_lengths))
        equal = all(
            abs(side_lengths[index] - side_lengths[0]) <= 1e-6 * scale
            for index in (1, 2)
        )
        if not equal:
            return False, {"reported": "YES", "equal_sides": False}

        point_values = case.payload["points"]
        given = [(float(point[0]), float(point[1])) for point in point_values]
        midpoint_tolerance = 2e-6
        matched = False
        for order in itertools.permutations(given):
            if all(
                math.hypot(
                    (vertices[index][0] + vertices[(index + 1) % 4][0]) / 2 - order[index][0],
                    (vertices[index][1] + vertices[(index + 1) % 4][1]) / 2 - order[index][1],
                ) <= midpoint_tolerance
                for index in range(3)
            ):
                matched = True
                break
        if not matched:
            return False, {"reported": "YES", "midpoints_match": False}
        return True, {"reported": "YES", "convex": True, "equal_sides": True}

    if case.validator == "tree_exchange":
        tokens = stdout.split()
        n = int(case.payload["n"])
        expected_edges = n - 1
        if not tokens:
            return False, {"parse_error": "empty tree-exchange output"}
        try:
            reported = int(tokens[0])
        except ValueError:
            return False, {"parse_error": "non-integer matching size"}
        if reported != expected_edges:
            return False, {
                "reported_matching_size": reported,
                "expected_matching_size": expected_edges,
            }
        if len(tokens) != 1 + 4 * reported:
            return False, {"parse_error": "wrong number of matching endpoint tokens"}

        def edge_key(left: int, right: int) -> tuple[int, int]:
            return (left, right) if left < right else (right, left)

        first = {edge_key(*edge) for edge in case.payload["edges1"]}
        second = {edge_key(*edge) for edge in case.payload["edges2"]}
        used_first: set[tuple[int, int]] = set()
        used_second: set[tuple[int, int]] = set()

        def exchange_is_tree(
            removed: tuple[int, int], added: tuple[int, int],
        ) -> bool:
            parent = list(range(n + 1))

            def find(vertex: int) -> int:
                while parent[vertex] != vertex:
                    parent[vertex] = parent[parent[vertex]]
                    vertex = parent[vertex]
                return vertex

            def join(left: int, right: int) -> None:
                left_root = find(left)
                right_root = find(right)
                if left_root != right_root:
                    parent[left_root] = right_root

            for edge in case.payload["edges1"]:
                if edge_key(*edge) != removed:
                    join(edge[0], edge[1])
            join(added[0], added[1])
            root = find(1)
            return all(find(vertex) == root for vertex in range(2, n + 1))

        for index in range(reported):
            offset = 1 + 4 * index
            try:
                removed = edge_key(int(tokens[offset]), int(tokens[offset + 1]))
                added = edge_key(int(tokens[offset + 2]), int(tokens[offset + 3]))
            except ValueError:
                return False, {"parse_error": "non-integer matching endpoint"}
            if removed not in first or added not in second:
                return False, {"invalid_edge_pair": [removed, added]}
            if removed in used_first or added in used_second:
                return False, {"duplicate_edge_pair": [removed, added]}
            if not exchange_is_tree(removed, added):
                return False, {"incompatible_edge_pair": [removed, added]}
            used_first.add(removed)
            used_second.add(added)
        return True, {
            "reported_matching_size": reported,
            "all_edges_distinct": True,
            "all_exchanges_valid": True,
        }

    raise ValueError(f"unknown validator {case.validator!r}")
