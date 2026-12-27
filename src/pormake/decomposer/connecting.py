"""Try to keep the bonds through a disordered part when a choice cut the net.

Only a choice that left no periodic part needs this second guess. Look for paths
between the atoms just outside each region, including paths to another copy
of the same atom. Prefer ordinary bond lengths. Every addition must obey the
same exclusions and neighbor limits as the integer program.
"""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from heapq import heappop, heappush

from .bonding import find_bonds
from .elements import HYDROGEN, is_metal
from .graph import HOME, BondGraph, Cell, Copy, add, subtract
from .positions import Positions
from .puzzle import Puzzle
from .selection import PartialSelection

# The second guess tries paths from each boundary atom. Bound its work even
# if the whole crystal is one disordered region.
_MAX_REGION = 256
# Between a single bond and an aromatic one, in units of the covalent radii.
_BOND = 0.95
# Cost of one step, comparable to a bond off by 0.1 angstrom.
_STEP = 0.005

type _Edge = tuple[float, int, Cell]
type _Path = tuple[float, tuple[int, ...], int, int, Cell]


def repeats(positions: Positions) -> bool:
    """Check the actual bonds, including the rules for metal atoms."""
    atoms = positions.kept
    if not atoms.any():
        return False
    bonds = find_bonds(
        positions.numbers[atoms],
        positions.fractional[atoms] @ positions.cell,
        positions.cell,
    )
    graph = BondGraph(int(atoms.sum()), bonds.ends, bonds.images)
    return any(piece.rank for piece in graph.whole)


class _Paths:
    """Possible paths through one region, numbered as in its puzzle."""

    def __init__(self, positions: Positions, region: Sequence[int]) -> None:
        self.positions = positions
        self.region = region
        puzzle = Puzzle(positions, region)
        self.selection = PartialSelection(puzzle.problem)
        self.inside: defaultdict[int, list[_Edge]] = defaultdict(list)
        self.entry: defaultdict[int, list[_Edge]] = defaultdict(list)
        self.exit: defaultdict[int, list[_Edge]] = defaultdict(list)
        for k, i in enumerate(region):
            for j, image, distance, ratio in positions.near[i]:
                if not positions.kept[j] or positions.numbers[j] == HYDROGEN:
                    continue
                kind, _ = positions.relation(i, j, distance, ratio)
                match kind:
                    case "excluded" | "apart":
                        continue
                    case "bonded":
                        cost = round((ratio - _BOND) ** 2, 5) + _STEP
                if j in puzzle.index:
                    self.inside[k].append((cost, puzzle.index[j], image))
                else:
                    self.exit[k].append((cost, j, image))
                    if positions.numbers[i] != HYDROGEN:
                        self.entry[j].append((cost, k, subtract(HOME, image)))

    def _paths_from(self, start: int) -> Iterator[_Path]:
        """Visit each position once, by its cheapest compatible path."""
        queue: list[tuple[float, tuple[int, ...], Cell]] = []
        for cost, k, cell in self.entry[start]:
            heappush(queue, (cost, (k,), cell))
        seen: set[int] = set()
        while queue:
            length, path, cell = heappop(queue)
            k = path[-1]
            if k in seen or not self.selection.fits(k, set(path[:-1])):
                continue
            seen.add(k)
            for cost, j, step in self.exit[k]:
                end = add(cell, step)
                if j != start or end != HOME:
                    yield round(length + cost, 5), path, start, j, end
            for cost, j, step in self.inside[k]:
                if j not in seen:
                    heappush(
                        queue, (length + cost, (*path, j), add(cell, step))
                    )

    def _join(self) -> set[int]:
        """Join metals and branch points first, before short side branches."""
        metal = {
            i: int(is_metal(self.positions.numbers[i])) for i in self.entry
        }
        degree = {i: len(self.positions.partners(i, ())) for i in self.entry}

        def order(candidate: _Path) -> tuple[int, int, _Path]:
            _, _, i, j, _ = candidate
            return -metal[i] - metal[j], -degree[i] - degree[j], candidate

        chosen: set[int] = set()
        # Each piece has an origin and the image of every atom reached
        # from there. Two paths to different images make a period.
        part: dict[int, Copy] = {i: (i, HOME) for i in self.entry}
        paths = (path for i in self.entry for path in self._paths_from(i))
        for _, path, i, j, end in sorted(paths, key=order):
            a, here = part[i]
            b, there = part[j]
            shift = subtract(add(here, end), there)
            if a == b and shift == HOME:
                continue
            trial = chosen.copy()
            for k in path:
                if k not in trial and not self.selection.fits(k, trial):
                    break
                trial.add(k)
            else:
                chosen = trial
                if a != b:
                    for atom, (origin, cell) in part.items():
                        if origin == b:
                            part[atom] = a, add(cell, shift)
        return chosen

    def choose(self) -> set[int]:
        """Complete a set of paths, growing out from the bonded atoms."""
        chosen = self._join()
        numbers = self.positions.numbers

        def order(k: int) -> tuple[bool, bool, float, int]:
            n = numbers[self.region[k]]
            bonds = [c for c, j, _ in self.inside[k] if j in chosen]
            bonds.extend(c for c, _, _ in self.exit[k])
            return is_metal(n), bool(bonds), -sum(bonds), -k

        hydrogen = {
            k for k, i in enumerate(self.region) if numbers[i] == HYDROGEN
        }
        left = set(range(len(self.region))) - chosen - hydrogen
        while left:
            k = max(left, key=order)
            left.remove(k)
            if self.selection.fits(k, chosen):
                chosen.add(k)
        # A hydrogen cannot extend a path. Its position in the order
        # depends only on the heavy atoms, which are now settled.
        for k in sorted(hydrogen, key=order, reverse=True):
            if self.selection.fits(k, chosen):
                chosen.add(k)
        self.selection.finish(chosen)
        return {self.region[k] for k in chosen}


def connect(positions: Positions, region: Sequence[int]) -> set[int] | None:
    """Return a selection through which the atoms around it can be joined."""
    if sum(positions.numbers[i] != HYDROGEN for i in region) > _MAX_REGION:
        return None
    paths = _Paths(positions, region)
    # Each entrance can reach at most this many exits. Bound the number
    # of paths to sort even if many positions touch the same boundary atom.
    if sum(map(len, paths.entry.values())) > _MAX_REGION:
        return None
    return paths.choose()
