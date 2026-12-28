"""Turn linkers alike that the symmetry of a net makes equivalent.

The joints and the atoms close by say which twist suits a linker, see
:mod:`pormake.assembly.twist`. Often many twists suit it, above all between single
atoms, which have no plane to align with. If each linker then took one on its
own, those that the net does not tell apart would come out different, and the
result would be less regular than any crystal of these blocks.

This module starts from the operations that map the net and the placed nodes
onto themselves. Under a group of them, the twist of one linker determines
those of all its images, so only one angle for each set of equivalent linkers
is left to choose. A linker is seldom as symmetric as its place: a flat ring
cannot lie on a fourfold axis. Then the operations that would map the linker
onto another position of itself have to go, and what remains are the
subgroups, which are tried one after the other from the largest to smaller
ones. In this way 2-methylimidazolate in the net of sodalite (Im-3m) ends up
in the arrangement of ZIF-8 (I-43m).

Where even the subgroups leave linkers of several sets that the net does not
tell apart, these still get the same surroundings if possible: each lies like
an image of the others, although no operation maps the whole structure so.

A linker with two different ends has a direction as well. The images of one
linker decide that of the others in the same way.
"""

import itertools
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology
from .choice import nearly
from .edge_ends import Blocks, filled
from .group_elements import is_closed
from .linker_images import SCAN_STEP, LinkerImages, LinkerSet, LinkerStates
from .linker_states import (
    SAME_ATOM,
    SAME_SHAPE,
    SAME_TWIST,
    Linkers,
    angle_between,
)
from .net_symmetry import NetSymmetry, symmetry_of
from .twist import CLASH_WEIGHT, SAME_ENERGY

# Atoms may overlap more by this fraction for linkers to be alike. Around a
# single atom some overlap cannot be avoided, and a part of it says nothing.
MAX_EXCESS = 0.2

# How many twists are tried for linkers of different sets, in how many of the
# groups with the same number of sets, and how often each twist is chosen again
# with regard to the others.
MAX_COMMON_TWISTS = 8
MAX_ALIKE = 3
MAX_SWEEPS = 4

# The search ends when so many distances were calculated, which takes about two
# seconds. It has seen the largest groups by then.
MAX_DISTANCES = 30_000_000


def _nearly(energy: float, n: int) -> float:
    """Return up to which energy others of n linkers are the same.

    Different arrangements can be equally good for reasons of symmetry. Then
    rounding, which differs between computers, must not choose one of them.
    """
    return n * nearly(energy / n)


def _first_lowest(energies: ArrayLike, n: int) -> int:
    """Return the index of the first energy that is as low as any other."""
    energies = np.asarray(energies)
    return int(np.argmax(energies <= _nearly(energies.min(), n)))


class _Link(NamedTuple):
    """One way in which the state of a linker gives that of another one.

    Attributes
    ----------
    order : int
        The order of the ends of the first one.
    new, sense, shift
        The :class:`Step` to the other one.
    """

    order: int
    new: int
    sense: int
    shift: float


@dataclass(frozen=True, slots=True)
class Arrangement:
    """States of all linkers, and how regular they are.

    Attributes
    ----------
    orders, twists : numpy.ndarray of shape (n_linkers,)
        The state of every linker.
    energy : float
        Strain of the joints and overlap of atoms.
    n_kinds : int
        Number of linkers that differ in more than their place.
    n_sets : int
        Number of sets of linkers that the group does not map onto each other.
    n_operations : int
        Size of the group.
    n_given : int
        Number of linkers that differed before.
    """

    orders: NDArray[np.int64]
    twists: NDArray[np.float64]
    energy: float
    n_kinds: int
    n_sets: int
    n_operations: int
    n_given: int = 0

    @property
    def rank(self) -> tuple[int, int, bool]:
        """The most regular arrangements have the lowest value."""
        return (
            self.n_kinds,
            self.n_sets,
            # Without need, linkers keep the direction they were given.
            bool(self.orders.any()),
        )


class _Search:
    """Choose the states of the linkers for a given group.

    Parameters
    ----------
    images : LinkerImages
        What the operations do to the linkers.
    full : numpy.ndarray of int
        The operations of the largest group.
    given : numpy.ndarray of shape (n_linkers,)
        Good twists for the linkers one by one.
    """

    def __init__(
        self,
        images: LinkerImages,
        full: NDArray[np.int64],
        given: NDArray[np.float64],
    ) -> None:
        """Number the linkers that the net does not tell apart."""
        self.images, self.linkers, self.full = images, images.linkers, full
        self.given = given
        self.classes = images.images[full].min(axis=0)
        self.n_classes = len(np.unique(self.classes))

    def cost(
        self,
        one: LinkerSet,
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return what the state of a set costs, for each row of states."""
        n = one.members[0]
        partners = np.full(self.linkers.n, False)
        partners[one.members] = True
        return len(one.members) * (
            self.linkers.joint_energies(n, orders[:, n], twists[:, n])
            + CLASH_WEIGHT * self.linkers.overlaps(n, orders, twists, partners)
        )

    def energy(
        self,
        sets: list[LinkerSet],
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the energy of each row of states."""
        everyone = np.full(self.linkers.n, True)
        total = np.zeros(len(orders))
        for one in sets:
            n = one.members[0]
            total += len(one.members) * (
                self.linkers.joint_energies(n, orders[:, n], twists[:, n])
                + CLASH_WEIGHT
                * self.linkers.overlaps(n, orders, twists, everyone)
            )
        return total

    def energy_of(self, twists: NDArray[np.float64]) -> float:
        """Return the energy if no linker depends on another one."""
        linkers = self.linkers
        orders = np.zeros((1, linkers.n), dtype=int)
        everyone = np.full(linkers.n, True)
        total = sum(
            (
                linkers.joint_energies(n, orders[:, n], twists[None, n])
                + CLASH_WEIGHT
                * linkers.overlaps(n, orders, twists[None], everyone)
            )[0]
            for n in range(linkers.n)
        )
        return float(total)

    def _choose(
        self,
        one: LinkerSet,
        states: LinkerStates,
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> bool:
        """Give a set the best of some states. Return whether it changed."""
        tried_orders = np.tile(orders, (len(states.twists), 1))
        tried_twists = np.tile(twists, (len(states.twists), 1))
        for k, (order, twist) in enumerate(zip(*states, strict=True)):
            one.apply(order, twist, tried_orders[k], tried_twists[k])
        costs = self.cost(one, tried_orders, tried_twists)
        best = _first_lowest(costs, len(one.members))
        n = one.members[0]
        changed = (
            orders[n] != states.orders[best]
            or angle_between(twists[n], states.twists[best]) > 1e-3
        )
        orders[:], twists[:] = tried_orders[best], tried_twists[best]
        return bool(changed)

    def lowest_energy(self) -> float:
        """Return a limit below which no arrangement can be."""
        linkers = self.linkers
        grid = np.radians(np.arange(0, 360, SCAN_STEP))
        total = 0.0
        for n in range(linkers.n):
            twists = np.append(self.given[n], grid)
            total += min(
                linkers.joint_energies(n, np.full(len(twists), k), twists).min()
                for k in ((0, 1) if linkers.can_swap[n] else (0,))
            )
        return total

    def count_given_kinds(self) -> int:
        """Return how many kinds of linkers there are with the given twists."""
        images = self.images.images[self.full]
        kept = images[self.images.are_followed(self.full, self.given)]
        return len(np.unique(kept.min(axis=0)))

    def arrange(self, sets: list[LinkerSet], n_operations: int) -> Arrangement:
        """Return the best arrangement of sets that do not depend on others."""
        linkers = self.linkers
        orders, twists = np.zeros(linkers.n, dtype=int), np.zeros(linkers.n)
        turning: list[tuple[LinkerSet, LinkerStates]] = []
        for one in sets:
            n, states = one.members[0], one.states
            if one.is_free:
                # The best twist for the joints is known more exactly.
                states = LinkerStates(
                    np.append(0, states.orders),
                    np.append(self.given[n], states.twists),
                )
            best = _first_lowest(linkers.joint_energies(n, *states), 1)
            one.apply(states.orders[best], states.twists[best], orders, twists)
            if len(states.twists) > 1:
                turning.append((one, states))
        for _ in range(MAX_SWEEPS):
            changed = False
            for one, states in turning:
                before = orders[one.members[0]], twists[one.members[0]]
                self._choose(one, states, orders, twists)
                if one.is_free:
                    self._refine(one, orders, twists)
                n = one.members[0]
                changed |= before[0] != orders[n] or bool(
                    angle_between(before[1], twists[n]) > 1e-3
                )
            if (
                not changed
                or len(turning) == 1
                or linkers.n_distances > MAX_DISTANCES
            ):
                break
        (energy,) = self.energy(sets, orders[None], twists[None])
        return Arrangement(
            orders, twists, energy, len(sets), len(sets), n_operations
        )

    def _refine(
        self,
        one: LinkerSet,
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> None:
        """Improve the twist of a set in steps of one degree."""
        n = one.members[0]
        fine = np.radians(np.arange(1 - SCAN_STEP, SCAN_STEP))
        fine = fine[np.argsort(np.abs(fine), kind="stable")]
        states = LinkerStates(np.full(len(fine), orders[n]), twists[n] + fine)
        self._choose(one, states, orders, twists)

    def arrange_alike(
        self, sets: list[LinkerSet], arrangement: Arrangement
    ) -> Arrangement | None:
        """Give linkers of different sets the same surroundings.

        Each set takes a state that an operation of the whole net would give
        it, whether or not the others follow.
        """
        orders, twists = arrangement.orders.copy(), arrangement.twists.copy()
        for name in np.unique(self.classes):
            alike = [s for s in sets if self.classes[s.members[0]] == name]
            if len(alike) == 1 or self.linkers.is_still[name]:
                continue
            if not self._share_twist(name, sets, alike, orders, twists):
                return None
        (energy,) = self.energy(sets, orders[None], twists[None])
        return Arrangement(
            orders,
            twists,
            energy,
            self.n_classes,
            len(sets),
            arrangement.n_operations,
        )

    def _share_twist(
        self,
        name: int,
        sets: list[LinkerSet],
        alike: list[LinkerSet],
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> bool:
        """Find the best common state of sets that the net maps to each other.

        Returns whether there is any.
        """
        links = [self._links_to(name, one) for one in alike]
        if not all(links):
            return False
        candidates = _common_states(alike, links, orders, twists)
        best: (
            tuple[float, tuple[NDArray[np.int64], NDArray[np.float64]]] | None
        ) = None
        for candidate in candidates[:MAX_COMMON_TWISTS]:
            new, turned = orders.copy(), twists.copy()
            if not self._follow(name, alike, links, candidate, new, turned):
                continue
            (energy,) = self.energy(sets, new[None], turned[None])
            if best is None or _nearly(energy, len(orders)) < best[0]:
                best = energy, (new, turned)
        if best is None:
            return False
        orders[:], twists[:] = best[1]
        return True

    def _links_to(self, name: int, one: LinkerSet) -> list[_Link]:
        """Return how the state of a linker gives that of a set.

        Returns
        -------
        list of _Link
            One for every way in which the net maps linker ``name`` to the first
            one of the set.
        """
        images = self.images
        n = one.members[0]
        found: dict[tuple[int, int, int, int], _Link] = {}
        for g in self.full[images.images[self.full, name] == n]:
            for order in one.images:
                for new, sense, shift in images.step(g, name, order):
                    if new in one.images:
                        key = (
                            order,
                            new,
                            sense,
                            round(np.degrees(shift) / 8 + 0.2) % 45,
                        )
                        found.setdefault(key, _Link(order, new, sense, shift))
        return list(found.values())

    def _follow(
        self,
        name: int,
        alike: list[LinkerSet],
        links: list[list[_Link]],
        candidate: tuple[int, float],
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> bool:
        """Give sets the states that follow from a state of one linker.

        ``orders`` and ``twists`` are changed. Returns whether every set may
        have such a state.
        """
        order, twist = candidate
        for _ in range(2):
            for one, options in zip(alike, links, strict=True):
                fitting = [o for o in options if o.order == order]
                if not one.is_free and not self.linkers.is_straight[name]:
                    fitting = [
                        o
                        for o in fitting
                        if np.any(
                            (one.states.orders == o.new)
                            & (
                                angle_between(
                                    one.states.twists,
                                    o.sense * twist + o.shift,
                                )
                                < SAME_TWIST
                            )
                        )
                    ]
                if not fitting:
                    return False
                self._choose(
                    one,
                    LinkerStates(
                        np.array([o.new for o in fitting]),
                        np.array([o.sense * twist + o.shift for o in fitting]),
                    ),
                    orders,
                    twists,
                )
        return True


def _common_states(
    alike: list[LinkerSet],
    links: list[list[_Link]],
    orders: NDArray[np.int64],
    twists: NDArray[np.float64],
) -> list[tuple[int, float]]:
    """Return the states of one linker that give some set the state it has.

    What suits one of the sets may suit all. ``links`` holds for every set what
    :meth:`_Search._links_to` returns.
    """
    candidates: list[tuple[int, float]] = []
    for one, options in zip(alike, links, strict=True):
        n = one.members[0]
        order, _, sense, shift = next(
            (o for o in options if o.new == orders[n]), options[0]
        )
        candidate = order, float(sense * (twists[n] - shift))
        if not any(
            order == other and angle_between(candidate[1], twist) < SAME_TWIST
            for other, twist in candidates
        ):
            candidates.append(candidate)
    return candidates


def max_energy(energy: float, n: int) -> float:
    """Return the energy that regular linkers may have instead of another."""
    return energy * (1 + MAX_EXCESS) + SAME_ENERGY * n


def typed_by_blocks(topology: Topology, bbs: Blocks) -> Topology:
    """Return a net whose slots have the same type if their blocks may be equal.

    Which slots are equivalent is up to the source of a net. One that lists
    every node by itself gives each its own type, and hardly any operation is
    left. What the operations have to keep are the blocks. Whether two of the
    same atoms have the same shape is looked at later, when it is known how
    they lie: linkers of one kind can be listed from either end.

    Parameters
    ----------
    topology : Topology
        The net before scaling. It is not modified.
    bbs : list of BuildingBlock or None
        Blocks by slot.

    Returns
    -------
    Topology
        The same net with other types.
    """
    net = topology.copy()
    tags = np.empty(net.n_slots, dtype=int)
    for slots, sign in ((net.node_indices, 1), (net.edge_indices, -1)):
        types: dict[bytes | None, int] = {}
        for slot in slots:
            number = types.setdefault(_composition(bbs[slot]), len(types))
            # Those of edges are negative.
            tags[slot] = number if sign > 0 else -1 - number
    net.atoms.set_tags(tags)
    net.calculate_properties()
    return net


def _composition(bb: BuildingBlock | None) -> bytes | None:
    """Return what equal blocks have in common. Hydrogen does not count."""
    if bb is None:
        return None
    numbers = bb.atoms.numbers
    heavy: NDArray[np.int64] = numbers[numbers != 1]
    return np.sort(heavy).tobytes()


def arrange_linkers(
    topology: Topology,
    linkers: Linkers,
    bbs: Blocks,
    twists: NDArray[np.float64],
) -> Arrangement | None:
    """Arrange the linkers of a structure as regularly as their shape allows.

    Parameters
    ----------
    topology : Topology
        The net before scaling, see :func:`typed_by_blocks`.
    linkers : Linkers
        The linkers in the structure.
    bbs : list of BuildingBlock or None
        Blocks by slot. Those of the nodes are placed.
    twists : numpy.ndarray of shape (n_linkers,)
        Good twists for the linkers one by one.

    Returns
    -------
    Arrangement or None
        None if no linker can turn, if the nodes have no symmetry, if atoms
        overlap much more in every regular arrangement than with ``twists``, or
        if none is better than these.
    """
    if linkers.is_still.all():
        return None
    symmetry = symmetry_of(topology)
    if not symmetry.is_small:
        return None
    full, targets = _find_operations(topology, linkers, bbs, symmetry)
    if len(full) == 1 or not is_closed(symmetry.group, full):
        return None

    images = LinkerImages(linkers, targets, symmetry.turns)
    search = _Search(images, full, twists)
    if search.n_classes == linkers.n:
        return None
    given = search.energy_of(twists)
    n_given = search.count_given_kinds()
    tolerance = SAME_ENERGY * linkers.n
    if (
        n_given == search.n_classes
        and given <= search.lowest_energy() + tolerance
    ):
        return None
    best = _search_groups(search, symmetry.groups(full, linkers.slots), given)
    if (
        best is not None
        and n_given <= best.n_kinds
        and given <= best.energy + tolerance
    ):
        return None
    return best and replace(best, n_given=n_given)


def _find_operations(
    topology: Topology, linkers: Linkers, bbs: Blocks, symmetry: NetSymmetry
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return the operations of the net that the blocks have as well.

    Returns
    -------
    full : numpy.ndarray of int
        Their numbers.
    targets : numpy.ndarray of int, shape (n_operations, n_linkers)
        The linker that every operation of the net brings each one to, or -1 for
        an empty edge.
    """
    keeps = _keep_nodes(
        topology.node_indices,
        bbs,
        symmetry.images,
        symmetry.turns,
        symmetry.group.n_t,
    )
    # Edges can be empty, and edges of one type can have different linkers.
    numbers = np.full(topology.n_slots, -1)
    numbers[linkers.slots] = np.arange(linkers.n)
    targets = numbers[symmetry.images[:, linkers.slots]]
    keeps &= (targets >= 0).all(axis=1)
    keeps &= (linkers.kinds[targets] == linkers.kinds).all(axis=1)
    return np.flatnonzero(keeps), targets


def _search_groups(
    search: _Search, groups: Iterable[NDArray[np.int64]], least: float
) -> Arrangement | None:
    """Return the most regular arrangement that any group of operations gives.

    Parameters
    ----------
    search : _Search
        The linkers and how the net maps them.
    groups : iterable
        Operations of every group, as
        :meth:`~pormake.assembly.net_symmetry.NetSymmetry.groups` yields them.
    least : float
        Lowest energy that is known.

    Returns
    -------
    Arrangement or None
        None if all have too much energy.
    """
    linkers = search.linkers
    found: list[Arrangement] = []
    tried: set[tuple[tuple[object, ...], ...]] = set()
    best = None
    for _, level in itertools.groupby(groups, key=search.images.n_sets):
        tested = _arrange_in_groups(search, level, tried)
        found += [arrangement for arrangement, _ in tested]
        least = min([least, *(arrangement.energy for arrangement, _ in tested)])
        found += _make_alike(search, tested)
        best = _most_regular(found, max_energy(least, linkers.n))
        # Smaller groups only make more linkers differ.
        is_done = best is not None and best.n_kinds == search.n_classes
        if is_done or linkers.n_distances > MAX_DISTANCES:
            break
    return best


def _arrange_in_groups(
    search: _Search,
    groups: Iterable[NDArray[np.int64]],
    tried: set[tuple[tuple[object, ...], ...]],
) -> list[tuple[Arrangement, list[LinkerSet]]]:
    """Return an arrangement, and the sets of linkers in it, for each group.

    ``tried`` holds the keys of the sets that were arranged before. Those are
    left out, and new ones are added.
    """
    found = []
    for members in groups:
        if search.linkers.n_distances > MAX_DISTANCES:
            break
        sets = search.images.sets(members)
        if sets is None:
            continue
        key = tuple(one.key for one in sets)
        if key in tried:
            continue
        tried.add(key)
        found.append((search.arrange(sets, len(members)), sets))
    return found


def _make_alike(
    search: _Search, tested: list[tuple[Arrangement, list[LinkerSet]]]
) -> list[Arrangement]:
    """Return the best arrangements with all linkers of a type made alike."""
    remaining, found = list(tested), []
    for _ in range(min(MAX_ALIKE, len(remaining))):
        energies = [arrangement.energy for arrangement, _ in remaining]
        arrangement, sets = remaining.pop(
            _first_lowest(energies, search.linkers.n)
        )
        if (
            len(sets) > search.n_classes
            and search.linkers.n_distances <= MAX_DISTANCES
        ):
            alike = search.arrange_alike(sets, arrangement)
            if alike is not None:
                found.append(alike)
    return found


def _most_regular(
    arrangements: list[Arrangement], limit: float
) -> Arrangement | None:
    """Return the most regular arrangement up to an energy, or None.

    Those in which all linkers differ are not regular at all. If the linkers
    are alike in several of them, more operations are no reason to take a
    worse one.
    """
    good = [
        a
        for a in arrangements
        if a.energy <= _nearly(limit, len(a.twists))
        and a.n_kinds < len(a.twists)
    ]
    if not good:
        return None
    first = min(a.rank for a in good)
    good = [a for a in good if a.rank == first]
    n = len(good[0].twists)
    limit = _nearly(min(a.energy for a in good) + SAME_ENERGY * n, n)
    good = [a for a in good if a.energy <= limit]
    most = max(a.n_operations for a in good)
    good = [a for a in good if a.n_operations == most]
    return good[_first_lowest([a.energy for a in good], n)]


def _keep_nodes(
    nodes: NDArray[np.int64],
    bbs: Blocks,
    images: NDArray[np.integer],
    turns: NDArray[np.float64],
    n_translations: int,
) -> NDArray[np.bool_]:
    """Return which operations map the placed nodes onto each other.

    Operations that differ by a translation follow each other and turn blocks
    in the same way.
    """
    bodies: list[NDArray[np.float64]] = []
    kinds: list[int] = []
    for slot in nodes:
        block = filled(bbs, slot)
        numbers = block.atoms.numbers
        chosen = numbers > 1 if (numbers > 1).any() else numbers > 0
        # Atoms of different elements are never close.
        body = np.column_stack(
            [
                block.atoms.positions[chosen] - block.centroid,
                10.0 * numbers[chosen],
            ]
        )
        same = (
            kind
            for kind, other in enumerate(bodies)
            if body.shape == other.shape
            and (not len(body) or abs(body[0, 0] - other[0, 0]) <= 1e-4)
            and np.allclose(body, other, rtol=0, atol=1e-4)
        )
        kinds.append(next(same, len(bodies)))
        if kinds[-1] == len(bodies):
            bodies.append(body)
    if not sum(map(len, bodies)):
        return np.full(len(turns), True)
    kind_of = np.full(images.shape[1], -1)
    kind_of[nodes] = kinds
    trees = [cKDTree(body) for body in bodies]

    # Each block with each place it is brought to, and how it is turned.
    n, n_turns = len(bodies), len(turns) // n_translations
    first, turn, second = np.broadcast_arrays(
        np.array(kinds),
        (np.arange(len(turns)) // n_translations)[:, np.newaxis],
        kind_of[images[:, nodes]],
    )
    cases = np.ravel_multi_index((first, turn, second), (n, n_turns, n))
    # Most pairs of nodes are never images of one another. Store just
    # the comparisons the operations actually ask for.
    unique, indices = np.unique(cases, return_inverse=True)
    squares = np.zeros(len(unique))
    for i, case in enumerate(unique):
        one, turned, other = np.unravel_index(case, (n, n_turns, n))
        body = bodies[one].copy()
        body[:, :3] = body[:, :3] @ turns[turned * n_translations]
        if len(body) != len(bodies[other]):
            squares[i] = np.inf
        elif len(body):
            distances, _ = trees[other].query(
                body, distance_upper_bound=SAME_ATOM
            )
            squares[i] = np.sum(distances**2)
    n_atoms = sum(len(bodies[kind]) for kind in kinds)
    return (
        squares[indices.reshape(cases.shape)].sum(axis=1)
        < SAME_SHAPE**2 * n_atoms
    )
