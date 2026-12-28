"""Find out how copies of a three-dimensional framework fit into each other.

Copies are related by fractions of the net, or every second one is inverted and lies
where there is most room.
"""

import itertools
import math
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from ..assembly.contacts import CLASH_FRACTION
from ..assembly.framework import Framework, check_framework
from ..assembly.owners import find_owners, find_translations
from ..nets.periodic_graph import lattice_basis, reduce_modulo
from ..nets.topology import Topology
from .pieces import DIRECTIONS, SAME_LAYER, find_pieces
from .surroundings import SAME_ROOM, Surroundings, centered, simplest

# Slots of a net are equivalent by translation if they match within this fraction
# of the shortest edge. Scaling and turning blocks deforms a net a little.
SAME_NET = 0.1

# The same (angstrom) once every slot lies in the middle of its neighbors, which
# takes the deformation away.
SAME_EVEN_NET = 0.01

# The net describes a relaxed framework if no cell vector has changed by more.
MAX_CELL_CHANGE = 0.15

# Translations compared at most for one number of copies.
_MAX_TRANSLATIONS = 200_000

# Points at which the space that one copy fills is measured.
_N_POINTS = 20_000

# For the search of inverted copies: how many families of translations are tried,
# points of the first grid, places kept after a comparison with so many atoms,
# places from which a better one is looked for, and pairs of atoms regarded there.
_N_FAMILIES = 3
_N_GRID = 5000
_PLACES_KEPT = {12: 1500, 48: 80}
_N_STARTS = 8
_N_PAIRS = 300


class Nets:
    """Copies of a three-dimensional framework and the room between them.

    Raises
    ------
    ValueError
        If the framework does not repeat in three directions.
    """

    def __init__(self, framework: Framework) -> None:
        check_framework(framework)
        owners = find_owners(framework)
        found = [p.periodicity for p in find_pieces(framework, owners)]
        # Molecules in the pores go along with their framework.
        periodicity = max(found, default=0)
        if periodicity != 3 or not set(found) <= {0, 3}:
            advice = {
                2: "Use stack_layers() to arrange them.",
                3: "It contains layers or rods in addition to its net.",
            }.get(periodicity, "")
            raise ValueError(
                "only frameworks that repeat in three directions can "
                "interpenetrate here, but this one repeats "
                f"{DIRECTIONS[periodicity]}. {advice}".strip()
            )
        self.framework = framework
        self.cell = framework.atoms.cell.array
        self.around = Surroundings(
            framework.atoms.numbers, framework.atoms.positions, self.cell
        )

    @cached_property
    def lattice(self) -> tuple[NDArray[np.int64], int]:
        """Translations of the net, which can be finer than the cell.

        Neighboring nodes of MOF-5 are mirror images, so its atoms repeat after
        two nodes, but its net after one. Copies are related by fractions of the
        net.

        Returns
        -------
        basis : numpy.ndarray of int, shape (3, 3)
            Its vectors times ``denominator``, in fractions of the cell.
        denominator : int
        """
        labels, placements, known = self._sites()
        # Without a net, half of the cell is a guess that suits MOF-5 and other
        # frameworks in which every second node is turned.
        rows = [(np.eye(3, dtype=int), 1 if known else 2)]
        for _, partners, images in itertools.chain.from_iterable(
            find_translations(
                labels, points, labels, points, self.cell, tolerance
            )
            for points, tolerance in placements
        ):
            # Repeating the translation leads back to the first site, some cells
            # away. This tells its exact value.
            site, total, order = 0, np.zeros(3, dtype=int), 0
            while order == 0 or site != 0:
                total += images[site]
                site, order = partners[site], order + 1
            rows.append((total[np.newaxis], order))
        denominator = math.lcm(*(order for _, order in rows))
        vectors = [row * (denominator // order) for row, order in rows]
        return lattice_basis(np.vstack(vectors)), denominator

    def _sites(
        self,
    ) -> tuple[
        NDArray[np.int64], list[tuple[NDArray[np.float64], float]], bool
    ]:
        """Return what tells the translations: the net, or else the atoms.

        Returns
        -------
        labels : numpy.ndarray of int
        placements : list of (points, tolerance)
            See :func:`find_translations`. Each may tell some that the others
            do not.
        known : bool
            Whether these are the slots of the net.
        """
        net: Topology | None = self.framework.info.get("topology")
        if net is not None and net.periodicity == 3:
            change = np.linalg.inv(self.cell) @ net.atoms.cell.array
            # Turning the whole crystal is no change of its cell.
            stretches = np.linalg.svd(change, compute_uv=False)
            if np.abs(stretches - 1).max() < MAX_CELL_CHANGE:
                degrees = np.array([len(n) for n in net.neighbor_list])
                # An edge has two ends, and so has a node with two neighbors.
                degrees[net.edge_indices] = 0
                fractions = net.atoms.get_scaled_positions(wrap=False)
                even = fractions + _steps_to_even(net) @ np.linalg.inv(
                    net.atoms.cell.array
                )
                shortest = min(map(net.get_edge_length, net.edge_indices))
                placements = [
                    (fractions @ self.cell, SAME_NET * shortest),
                    (even @ self.cell, SAME_EVEN_NET),
                ]
                return degrees, placements, True
        atoms = self.framework.atoms
        return atoms.numbers, [(atoms.positions, SAME_LAYER)], False

    def largest(self, limit: int) -> tuple[int, bool, float]:
        """Return the largest number of copies with room, at most ``limit``.

        Returns
        -------
        copies : int
        inverted : bool
            Whether every second one has to be inverted. This is tried only if
            no other copies have room. Then two are the most, for of three,
            two are related by a translation.
        room : float
            The most that so many copies can have.
        """
        for copies in range(min(limit, self._most()), 1, -1):
            if self._translations(copies, any_one=True) is not None:
                found = self.arrange(copies, inverted=False)
                assert found is not None
                return copies, False, found[1]
        if limit > 1 and (found := self.arrange(2, inverted=True)) is not None:
            return 2, True, found[1]
        return 1, False, math.inf

    def _most(self) -> int:
        """Return a number of copies that certainly has no more room.

        Copies have room if spheres around their atoms do not overlap. So each
        takes up its own part of the cell.
        """
        volume = abs(np.linalg.det(self.cell))
        points = self._grid((volume / _N_POINTS) ** (1 / 3)) @ self.cell
        ratios = self.around.ratios(points, np.zeros(len(points)))
        filled = np.mean(ratios < CLASH_FRACTION)
        # The points are too few to know this volume exactly.
        return int(1.05 / max(filled, 1e-3))

    def _grid(self, spacing: float) -> NDArray[np.float64]:
        """Return fractional coordinates of evenly spaced points."""
        lengths = np.linalg.norm(self.cell, axis=1)
        counts = np.maximum(np.ceil(lengths / spacing).astype(int), 1)
        axes = [np.arange(n) / n for n in counts]
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)

    def room(self, shifts: NDArray[np.float64], inverted: bool) -> float:
        """Return the room between copies at given fractional positions."""
        rooms = [np.inf]
        for (i, first), (j, second) in itertools.combinations(
            enumerate(shifts), 2
        ):
            # Two inverted copies are related like two others.
            sign = -1 if inverted and (i + j) % 2 else 1
            vector = second - first if j % 2 or sign > 0 else first - second
            # The inverted one of a mixed pair is measured from the other.
            rooms.append(
                self.around.room((vector @ self.cell)[None], None, sign)[0]
            )
        return float(min(rooms))

    def arrange(
        self, copies: int, inverted: bool
    ) -> tuple[NDArray[np.float64], float] | None:
        """Find the positions of copies with the most room.

        Returns
        -------
        shifts : numpy.ndarray of shape (copies, 3)
            Fractional, the first one 0.
        room : float
            ``None`` instead of both if there is no room.
        """
        # Without this, a slip of the finger asks for more copies than fit into
        # the memory of any computer.
        if copies > self._most():
            return None
        if not inverted:
            found = self._translations(copies)
            if found is None:
                return None
            vectors, rooms = found
            best = np.flatnonzero(rooms >= rooms.max() - SAME_ROOM)
            chosen = best[simplest(vectors[best])]
            vector = centered(vectors[chosen])
            return np.arange(copies)[:, None] * vector, float(rooms[chosen])
        return self._arrange_inverted(copies)

    def _translations(
        self, copies: int, any_one: bool = False, wanted: int = 1
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Compare all translations that relate ``copies`` nets in a circle.

        Parameters
        ----------
        copies : int
            Number of nets.
        any_one : bool, optional
            Whether it is enough to find one that has room.
        wanted : int, optional
            How many of the best to find, besides others that are as good.

        Returns
        -------
        vectors : numpy.ndarray of shape (n, 3)
            Fractional translations that have room.
        rooms : numpy.ndarray of shape (n,)
            ``None`` instead of both if there are none.
        """
        fine, denominator = self.lattice
        if copies**3 * denominator**3 > _MAX_TRANSLATIONS * round(
            abs(np.linalg.det(fine))
        ):
            fine, denominator = np.eye(3, dtype=int), 1
        # Numbers count steps along a copies-th of the vectors of the net. The
        # cell is a lattice in these terms.
        scale = denominator * copies
        cell = np.rint(scale * np.linalg.inv(fine)).astype(int)
        basis = lattice_basis(cell)
        sizes = basis.diagonal()
        numbers = np.stack(
            np.meshgrid(*map(np.arange, sizes), indexing="ij"), -1
        ).reshape(-1, 3)
        strides = np.array([sizes[1] * sizes[2], sizes[2], 1])

        def index(steps: NDArray[np.int64]) -> NDArray[np.int64]:
            """Return the row of steps in ``numbers``, whatever the cell."""
            rows: NDArray[np.int64] = reduce_modulo(steps, basis)[0] @ strides
            return rows

        vectors = numbers @ fine / scale
        multiples = np.array([index(k * numbers) for k in range(1, copies)])
        opposite = index(-numbers)
        # A translation and its opposite leave the same room.
        single = np.arange(len(numbers)) <= opposite

        # Upper bounds from a few atoms sort out most of the translations.
        bounds = np.full(len(numbers), np.inf)
        bounds[0] = 0.0
        exact = np.zeros(len(numbers), dtype=bool)
        exact[0] = True

        def measure(
            rows: NDArray[np.int64], atoms: NDArray[np.int64] | None = None
        ) -> None:
            """Compare atoms of copies moved by some of the vectors."""
            rooms = self.around.room(vectors[rows] @ self.cell, atoms)
            bounds[rows] = np.minimum(bounds[rows], rooms)
            bounds[opposite[rows]] = bounds[rows]
            if atoms is None:
                exact[rows] = exact[opposite[rows]] = True

        for sample in self.around.samples():
            alive = bounds[multiples].min(axis=0) >= CLASH_FRACTION
            needed = np.zeros(len(numbers), dtype=bool)
            needed[multiples[:, alive]] = True
            measure(
                np.flatnonzero((needed | needed[opposite]) & single), sample
            )

        while True:
            rooms = bounds[multiples].min(axis=0)
            known = exact[multiples].all(axis=0)
            good = known & (rooms >= CLASH_FRACTION)
            if any_one and good.any():
                break
            limit = CLASH_FRACTION
            if np.count_nonzero(good) >= wanted:
                limit = np.sort(rooms[good])[-wanted] - SAME_ROOM
            left = np.flatnonzero(
                ~known & (rooms >= max(limit, CLASH_FRACTION))
            )
            if not len(left):
                break
            # The most promising ones first; they may rule out the others.
            left = left[np.argsort(-rooms[left], kind="stable")[:8]]
            rows = np.unique(multiples[:, left])
            rows = np.unique(np.minimum(rows, opposite[rows]))
            measure(rows[~exact[rows]])
        if not good.any():
            return None
        return vectors[good], rooms[good]

    def _arrange_inverted(
        self, copies: int
    ) -> tuple[NDArray[np.float64], float] | None:
        """Find the positions if every second copy is inverted."""
        n_even, n_odd = (copies + 1) // 2, copies // 2
        families = [(np.zeros(3), np.inf)]
        if n_even > 1:
            found = self._translations(n_even, wanted=_N_FAMILIES)
            if found is None:
                return None
            vectors, rooms = found
            # Going the other way round, or in larger steps, gives the same nets.
            families, seen = [], []
            order = np.lexsort(
                [np.abs(centered(vectors)).sum(1).round(6), -rooms.round(3)]
            )
            for k in order[: 20 * _N_FAMILIES]:
                nets = np.arange(n_even)[:, None] * vectors[k]
                nets = {tuple(row) for row in np.mod(nets.round(6), 1).tolist()}
                if nets in seen or len(families) == _N_FAMILIES:
                    continue
                seen.append(nets)
                families.append((centered(vectors[k]), rooms[k]))
        results = []
        for step, room in families:
            between = np.arange(1 - n_even, n_odd)[:, None] * step
            for place, own in self._inverted_places(between):
                results.append((min(room, own), step, place))
        if not results:
            return None
        rooms = np.array([entry[0] for entry in results])
        if rooms.max() < CLASH_FRACTION:
            return None
        best = np.flatnonzero(rooms >= rooms.max() - SAME_ROOM)
        # Families come in a fixed order.
        step = results[best[0]][1]
        same = [k for k in best if results[k][1] is step]
        chosen = same[simplest([results[k][2] for k in same])]
        place = centered(results[chosen][2])
        shifts = np.array(
            [k // 2 * step + (place if k % 2 else 0) for k in range(copies)]
        )
        return shifts, float(rooms[chosen])

    def _inverted_places(
        self, between: NDArray[np.float64]
    ) -> list[tuple[NDArray[np.float64], float]]:
        """Search the best positions of an inverted copy.

        Parameters
        ----------
        between : numpy.ndarray of shape (m, 3)
            Fractional shifts between straight and inverted copies, besides the
            position that is looked for.

        Returns
        -------
        list of (numpy.ndarray, float)
            Fractional positions, each better than those around it, and the room.
        """
        volume = abs(np.linalg.det(self.cell))
        spacing = max(0.8, (volume / _N_GRID) ** (1 / 3))
        places = self._grid(spacing)
        # The best place can be this much better than the nearest grid point.
        smallest = 2 * self.around.radii.min()
        slack = spacing * math.sqrt(3) / 2 / smallest

        def measure(
            places: NDArray[np.float64], atoms: NDArray[np.int64] | None = None
        ) -> NDArray[np.float64]:
            rooms: NDArray[np.float64] = np.array(
                [
                    self.around.room((places + step) @ self.cell, atoms, -1)
                    for step in between
                ]
            ).min(axis=0)
            return rooms

        needed = CLASH_FRACTION - slack
        for sample in self.around.samples():
            for step in between:
                shifts = (places + step) @ self.cell
                rooms = self.around.room(shifts, sample, -1, needed)
                places = places[rooms >= needed]
                if not len(places):
                    return []
            # A bound from a few atoms is rough, but it finds places in every gap.
            kept = _PLACES_KEPT.get(len(sample), len(places))
            if len(places) > kept:
                rooms = measure(places, sample).round(3)
                places = places[np.argsort(-rooms, kind="stable")[:kept]]
        rooms = measure(places)
        places, rooms = places[rooms >= needed], rooms[rooms >= needed]
        starts: list[NDArray[np.float64]] = []
        for k in np.argsort(-rooms.round(3), kind="stable"):
            offsets = centered(places[k] - np.reshape(starts, (-1, 3)))
            apart = np.linalg.norm(offsets @ self.cell, axis=1)
            if len(starts) < _N_STARTS and (apart > 2 * spacing).all():
                starts.append(places[k])
        return [self._climb(start, between) for start in starts]

    def _climb(
        self, place: NDArray[np.float64], between: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float]:
        """Move an inverted copy until it has the most room nearby."""
        own = -self.around.positions
        radii = np.tile(self.around.radii, len(between))
        corners = ((between @ self.cell)[:, None] + own).reshape(-1, 3)
        position = place @ self.cell
        room = float(self.around.ratios(corners + position, radii).min())
        stride = 0.4
        # Usually, less than 20 steps are enough. The limit is on the work and not
        # on the time, so that every computer gives the same result.
        for _ in range(40):
            # Atoms with more room than this cannot get in the way of this step.
            limit = room + 2 * math.sqrt(3) * stride / (2 * radii.min())
            vectors, sums = self.around.pushes(corners + position, radii, limit)
            distances = np.linalg.norm(vectors, axis=1)
            nearest = np.argsort(distances / sums, kind="stable")[:_N_PAIRS]
            vectors, sums = vectors[nearest], sums[nearest]
            distances = distances[nearest]
            # A copy may start right on top of the framework.
            units = vectors / np.maximum(distances, 1e-9)[:, None]
            # Distances grow at least as much as this linear estimate says.
            solution = linprog(
                [0, 0, 0, -1],
                A_ub=np.column_stack(
                    [-units / sums[:, None], np.ones(len(sums))]
                ),
                b_ub=distances / sums,
                bounds=[(-stride, stride)] * 3 + [(0, None)],
            )
            if solution.success and solution.x is not None:
                moved = position + solution.x[:3]
                now = float(self.around.ratios(corners + moved, radii).min())
                if now > room + SAME_ROOM / 20:
                    position, room = moved, now
                    continue
            if stride > 1e-3:
                stride /= 4
            else:
                break
        return position @ np.linalg.inv(self.cell), room


def _steps_to_even(net: Topology) -> NDArray[np.float64]:
    """Return the steps that move every slot to the middle of its neighbors.

    Blocks can move the nodes of a net so far that its translations no longer
    show. In the middle of their neighbors, the slots lie where the bonds alone
    put them, whatever the blocks did.

    Returns
    -------
    numpy.ndarray of shape (n_slots, 3)
        In angstrom. Each connected part of the net stays where it is on average.
    """
    counts = [len(neighbors) for neighbors in net.neighbor_list]
    starts = np.repeat(np.arange(net.n_slots), counts)
    around = [n for neighbors in net.neighbor_list for n in neighbors]
    stops = np.array([n.index for n in around])
    pulls = np.zeros((net.n_slots, 3))
    np.add.at(pulls, starts, [n.distance_vector for n in around])
    joined = coo_matrix((np.ones(len(starts)), (starts, stops)))
    n_parts, parts = connected_components(joined, directed=False)
    # The neighbors leave open where a part is as a whole, so its first slot is held.
    held = np.zeros(net.n_slots)
    held[np.unique(parts, return_index=True)[1]] = 1.0
    laplacian = diags([np.array(counts) + held], [0]) - joined
    steps: NDArray[np.float64] = splu(laplacian.tocsc()).solve(pulls)
    for part in range(n_parts):
        steps[parts == part] -= steps[parts == part].mean(axis=0)
    return steps


def explain_no_room(nets: Nets, copies: int, inverted: bool) -> str:
    """Say that copies overlap and how many would not."""
    most, is_inverted, _ = nets.largest(20)
    text = f"there is no room for {copies} copies of this framework"
    if inverted:
        text += " if every second one is inverted"
    if most > 1:
        text += f". The largest number that fits is {most}"
        if is_inverted:
            text += ", with the second one inverted (inverted=True)"
        elif inverted:
            text += ", without inversion"
        text += "."
    else:
        text += ", nor for any other number, inverted or not."
    return (
        f"{text} Longer linkers often make more room, and shift=(x, y, z) puts the "
        "copies where you want them even if they overlap."
    )
