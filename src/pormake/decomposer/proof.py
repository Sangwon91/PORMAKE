"""Prove a decomposition by building the crystal again.

There are three checks for every framework, each of which says something else:

``"parts"``
    The blocks are laid back into their places in the crystal. Every atom and every
    bond of the framework must be there exactly once. What remains is how much the
    copies of a unit differ, because one block stands for all of them. If this fails,
    the decomposition is wrong.
``"own net"``
    PORMAKE builds the framework from nothing but the blocks and the net, with the
    geometry of the net in the crystal as a start. A net has straight edges, so what a
    block does by turning out of the direction of its neighbors is lost.
``"ideal net"``
    The same on the net that this one is named after, in its regular geometry. This is
    what someone gets who builds the material from its description.

Atoms are compared one by one. Where a unit ends up in another place, the report says
how far it moved and turned.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .comparison import compare, composition_difference
from .errors import DecompositionError
from .matching import Colors, Shape, fit
from .rebuild import (
    as_periodic,
    build_again,
    crystal_of,
    fill_slots,
    with_single_edges,
)
from .rods import build_rods, shrink

# A framework is reproduced if no atom except hydrogen is farther than this
# (angstrom) from its place in the crystal.
REPRODUCED = 0.5

# Smaller movements (angstrom, degrees) of a unit are not worth mentioning.
_SMALL_SHIFT = 0.1
_SMALL_TURN = 3.0

# A unit whose atoms are farther (angstrom) from those they were paired with after
# it was moved as a whole has not kept its atoms in place.
_RIGID = 0.5

# Arrangements of rods and sheets that are compared with the crystal.
_MAX_ARRANGEMENTS = 24


@dataclass(frozen=True)
class Movement:
    """How far the copies of a unit are from their places in the crystal.

    Attributes
    ----------
    unit : str
        Name of the unit.
    shift : float
        Largest displacement of the center of a copy (angstrom).
    turn : float
        Largest angle by which a copy is turned (degrees).
    change : float
        Largest displacement of an atom that remains after moving and turning
        the copy as a whole (angstrom). Blocks are rigid, so a large value
        means that a copy turned so far that its atoms came to the places of
        others.
    """

    unit: str
    shift: float
    turn: float
    change: float

    @property
    def is_twist(self):
        """bool: Whether a linker turned without moving."""
        return (
            self.unit.startswith("linker")
            and self.turn > _SMALL_TURN
            and self.shift <= _SMALL_SHIFT
            and self.change <= _RIGID
        )

    def explain(self):
        """Return a sentence, or nothing if the unit stayed in its place."""
        found = []
        if self.shift > _SMALL_SHIFT:
            found.append(f"moved by up to {self.shift:.1f} Å")
        if self.change > _RIGID:
            found.append("turned so far that its atoms are in other places")
        elif self.turn > _SMALL_TURN:
            found.append(f"turned by up to {self.turn:.0f}°")
        return f"{self.unit} is {' and '.join(found)}." if found else ""


@dataclass(frozen=True, eq=False)
class Check:
    """The result of one check of one framework.

    Attributes
    ----------
    kind : str
        ``"parts"``, ``"own net"`` or ``"ideal net"``.
    net : str
        Name of the net that was used, empty for ``"parts"``.
    reason : str
        Why there is no result, empty if there is one.
    max_displacement, max_heavy_displacement, rms_displacement : float
        Distances between corresponding atoms (angstrom), of all atoms and of
        all but hydrogen. NaN without a result.
    cell_change : float
        Largest relative change of a length in the crystal.
    worst : tuple of (str, float)
        The atoms with the largest displacements, by their names in the file.
    movements : tuple of Movement
        What happened to each unit.
    framework : Framework or None
        The structure that was built.
    n_arrangements : int
        Number of arrangements of the blocks among which the best one was
        chosen. Rods and sheets often fit together in several ways.
    is_mirrored : bool
        Whether the structure is the mirror image of the crystal.
    """

    kind: str
    net: str = ""
    reason: str = ""
    max_displacement: float = np.nan
    max_heavy_displacement: float = np.nan
    rms_displacement: float = np.nan
    cell_change: float = np.nan
    worst: tuple = ()
    movements: tuple = ()
    framework: object = field(default=None, repr=False)
    n_arrangements: int = 1
    is_mirrored: bool = False

    @property
    def is_reproduced(self):
        """bool: Whether all atoms are close to their places."""
        return self.max_heavy_displacement <= REPRODUCED

    def explain(self):
        """Return the result in one or two sentences."""
        what = {
            "parts": "Blocks laid back into the crystal",
            "own net": "Built on the net of the crystal",
            "ideal net": f"Built on the ideal net {self.net}".rstrip(),
        }[self.kind]
        if self.reason:
            return f"{what}: no result, {self.reason}."
        text = (
            f"{what}: atoms are at most {self.max_displacement:.2f} Å from "
            f"their places ({self.max_heavy_displacement:.2f} Å without "
            f"hydrogen, {self.rms_displacement:.2f} Å root mean square)"
        )
        if self.kind == "parts":
            return text + "."
        text += f", lengths change by up to {100 * self.cell_change:.1f} %."
        if self.n_arrangements > 1:
            text += (
                f" This is the best of {self.n_arrangements} arrangements that "
                "the blocks allow."
            )
        if self.max_displacement > _SMALL_SHIFT:
            moved = [m.explain() for m in self.movements]
            text += "".join(f" {sentence}" for sentence in moved if sentence)
            if any(m.is_twist for m in self.movements):
                text += (
                    " How a linker is turned about its axis follows from "
                    "neither the blocks nor the net."
                )
        return text


@dataclass(frozen=True, eq=False)
class Proof:
    """The result of :meth:`Decomposition.verify`.

    Attributes
    ----------
    checks : list of list of Check
        The three checks of every framework.
    """

    checks: list

    def worst(self, kind):
        """Return the worst check of one kind among all frameworks.

        Parameters
        ----------
        kind : str
            ``"parts"``, ``"own net"`` or ``"ideal net"``.

        Returns
        -------
        Check
        """
        chosen = [c for checks in self.checks for c in checks if c.kind == kind]
        return max(
            chosen, key=lambda c: (bool(c.reason), c.max_heavy_displacement)
        )

    @property
    def is_complete(self):
        """bool: Whether the blocks hold every atom and bond exactly once."""
        return not self.worst("parts").reason

    @property
    def is_reproduced(self):
        """bool: Whether PORMAKE builds the crystal from blocks and net.

        ``False`` does not mean that the decomposition is wrong, see
        :attr:`is_complete`.
        """
        return self.is_complete and self.worst("own net").is_reproduced

    @property
    def max_displacement(self):
        """float: Largest displacement on the net of the crystal (angstrom)."""
        return self.worst("own net").max_displacement

    @property
    def cell_change(self):
        """float: Largest relative change of a length on that net."""
        return self.worst("own net").cell_change

    def __str__(self):
        """Return the checks in sentences, for all different frameworks."""
        lines = []
        for k, checks in enumerate(self.checks):
            texts = [check.explain() for check in checks]
            if len(self.checks) > 1:
                texts = [f"Framework {k + 1}. {text}" for text in texts]
            lines += texts
        return "\n".join(lines)

    def __repr__(self):
        """Return the main numbers."""
        own = self.worst("own net")
        if own.reason:
            return f"Proof: not rebuilt, {own.reason}"
        return (
            f"Proof: {'reproduced' if self.is_reproduced else 'differs'}, "
            f"largest displacement {self.max_displacement:.3f} Å, cell change "
            f"{100 * self.cell_change:.2f} %"
        )


def prove(crystal, frameworks):
    """Check all frameworks of a crystal.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    frameworks : list of FrameworkNet
        The frameworks with their nets and units.

    Returns
    -------
    Proof
        The result, which may be that something could not be checked.
    """
    return Proof(
        [
            [
                _check_parts(crystal, framework),
                _check_own_net(crystal, framework),
                _check_ideal_net(crystal, framework),
            ]
            for framework in frameworks
        ]
    )


def _check_parts(crystal, framework):
    """Lay the blocks back into their places and count atoms and bonds."""
    part, units = framework.network.part, framework.units
    graph, numbers = crystal.graph, crystal.atoms.numbers
    atoms, bonds, joints = Counter(), Counter(), Counter()
    worst = (0.0, None)
    heavy, squares = 0.0, []
    for fragment, (unit, member) in zip(part.fragments, units, strict=True):
        block = unit.block
        real = np.flatnonzero(block.atoms.numbers)
        owner = {
            int(k): int(i) for k, i in zip(real, member.atoms, strict=True)
        }
        if (numbers[member.atoms] != block.atoms.numbers[real]).any():
            return Check("parts", reason=f"{unit.name} has other elements")
        atoms.update(owner.values())
        points = dict(
            zip(
                block.connection_point_indices.tolist(),
                member.points.tolist(),
                strict=True,
            )
        )
        for pair in block.bonds.tolist():
            if point := [k for k in pair if k in points]:
                (inner,) = (k for k in pair if k not in points)
                end = fragment.ends[points[point[0]]]
                if graph.bonds[end.bond][end.side] != owner[inner]:
                    text = f"a connection point of {unit.name} is misplaced"
                    return Check("parts", reason=text)
                joints[end.bond] += 1
            else:
                bonds[tuple(sorted(owner[k] for k in pair))] += 1
        distances = member.distances[: len(real)]
        squares.append(distances**2)
        largest = int(np.argmax(distances))
        worst = max(
            worst,
            (float(distances[largest]), crystal.labels[member.atoms[largest]]),
            key=lambda entry: entry[0],
        )
        is_heavy = numbers[member.atoms] != 1
        heavy = max(heavy, float(distances[is_heavy].max(initial=0.0)))
    expected = Counter()
    for i in part.piece.cells:
        for j, _, bond in graph.neighbors[i]:
            if bond not in joints:
                expected[tuple(sorted((i, j)))] += 1
    # Each of these was met from both of its ends.
    expected = Counter({pair: n // 2 for pair, n in expected.items()})
    if atoms != Counter(part.piece.cells.keys()):
        return Check("parts", reason="atoms are missing or occur twice")
    if bonds != expected or set(joints.values()) - {2}:
        return Check("parts", reason="bonds are missing or occur twice")
    return Check(
        "parts",
        max_displacement=worst[0],
        max_heavy_displacement=heavy,
        rms_displacement=float(np.sqrt(np.concatenate(squares).mean())),
        cell_change=0.0,
        worst=((worst[1], worst[0]),) if worst[1] else (),
    )


def _check_own_net(crystal, framework):
    """Build the framework on its net as it is in the crystal."""
    if framework.has_rods:
        try:
            net = shrink(framework.network)
            built = build_rods(crystal, net, framework.units)
        except DecompositionError as error:
            return Check("own net", reason=str(error))
        return _judge("own net", "", crystal, framework, built)
    if framework.network.rank < 2:
        text = "it is a chain, and PORMAKE builds layers and frameworks only"
        return Check("own net", reason=text)
    return _check_net("own net", "", crystal, framework)


def _check_ideal_net(crystal, framework):
    """Build the framework on the net that its own is named after."""
    return _check_net("ideal net", framework.name or "", crystal, framework)


def _check_net(kind, name, crystal, framework):
    """Build the framework on a net that has a slot for each of its units."""
    network = framework.network
    try:
        topology = (
            framework.topology
            if kind == "own net"
            else framework.ideal_topology
        )
        slots = fill_slots(crystal, with_single_edges(network), framework.units)
        whole, atoms = build_again(topology, slots)
    except DecompositionError as error:
        return Check(kind, name, str(error))
    target, order = crystal_of(crystal, network)
    partners = np.searchsorted(order, atoms)
    result = compare(
        as_periodic(whole.atoms, network.rank),
        target,
        partners,
        _interchangeable(crystal, network, order),
    )
    known = np.argsort(partners)
    check = _describe(kind, name, crystal, framework, whole, result, 1, known)
    if not check.is_reproduced:
        # A net that can fold may have got another cell, and where blocks may
        # turn either way the result may be the mirror image.
        other = _judge(kind, name, crystal, framework, [whole])
        if other.is_reproduced:
            return other
    return check


def _interchangeable(crystal, network, order):
    """Return atoms of one unit that have the same surroundings.

    Parameters
    ----------
    crystal, network
        The framework.
    order : numpy.ndarray of int
        Its atoms.

    Returns
    -------
    list of numpy.ndarray of int
        Positions in ``order``, for all groups of more than one atom.
    """
    index = {i: k for k, i in enumerate(order.tolist())}
    bonds = [
        (index[i], index[j]) for i, j, _ in crystal.graph.bonds if i in index
    ]
    numbers = crystal.atoms.numbers[order]
    colors = Colors().paint(Shape(numbers, None, bonds, None)).colors
    groups = defaultdict(list)
    for f, fragment in enumerate(network.part.fragments):
        for i in fragment.atoms:
            groups[f, colors[index[i]]].append(index[i])
    return [np.array(group) for group in groups.values() if len(group) > 1]


def _judge(kind, net, crystal, framework, built):
    """Return the check for the structure that is closest to the crystal."""
    target, _ = crystal_of(crystal, framework.network)
    best = None
    for whole in built[:_MAX_ARRANGEMENTS]:
        ours = as_periodic(whole.atoms, framework.network.rank)
        result = compare(ours, target)
        if result is not None and (
            best is None or result.rms_displacement < best[1].rms_displacement
        ):
            best = whole, result
    if best is None:
        difference = composition_difference(
            built[0].atoms.numbers, target.numbers
        )
        text = (
            f"the composition differs ({difference})"
            if difference
            else "the result is so different that its atoms have no "
            "counterparts within 3 Å"
        )
        return Check(kind, net, text, framework=built[0])
    n = len(built) if framework.has_rods else 1
    return _describe(kind, net, crystal, framework, *best, n)


def _describe(
    kind,
    net,
    crystal,
    framework,
    built,
    result,
    n_arrangements=1,
    known=None,
):
    """Return a check with the numbers of a comparison.

    ``known`` tells for every atom of the framework in the crystal which atom of
    the structure stands for it, if that follows from the way it was built.
    """
    _, order = crystal_of(crystal, framework.network)
    displacements = result.displacements
    largest = np.argsort(-displacements.round(3), kind="stable")[:5]
    return Check(
        kind,
        net,
        "",
        result.max_displacement,
        result.max_heavy_displacement,
        result.rms_displacement,
        result.cell_change,
        tuple(
            (crystal.labels[order[k]], float(displacements[k])) for k in largest
        ),
        _movements(crystal, framework, order, result, known),
        built,
        n_arrangements,
        result.is_mirrored,
    )


def _movements(crystal, framework, order, result, known):
    """Split the displacements of the atoms into movements of the units."""
    network = framework.network
    piece = network.part.piece
    cell = crystal.atoms.cell.array
    inverse = np.linalg.inv(network.basis)
    index = {int(i): k for k, i in enumerate(order)}
    found = {}
    for fragment, (unit, _) in zip(
        network.part.fragments, framework.units, strict=True
    ):
        atoms = list(fragment.atoms)
        cells = np.array(fragment.cells)
        home = np.array([piece.cells[i] for i in atoms])
        steps = np.rint((cells - home) @ inverse).astype(int)
        steps = steps[:, : network.rank]
        numbers = [index[i] for i in atoms]
        before = crystal.atoms.positions[atoms] + cells @ cell
        after = before + result.offsets_at(numbers, steps)
        moved = _movement(before, after)
        if moved[2] > _RIGID and known is not None:
            # The nearest atoms are others than those of the same block.
            after = result.positions[known[numbers]]
            _, *rest = _movement(before, after)
            moved = (moved[0], *rest)
        largest = found.get(unit.name, (0.0, 0.0, 0.0))
        found[unit.name] = tuple(
            max(a, b) for a, b in zip(largest, moved, strict=True)
        )
    return tuple(Movement(name, *values) for name, values in found.items())


def _movement(before, after):
    """Return by how much a unit moved, turned (degrees) and changed."""
    matrix, shift = fit(before, after)
    rest = np.linalg.norm(before @ matrix + shift - after, axis=1).max()
    cosine = np.clip((np.trace(matrix) - 1) / 2, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine)) if len(before) > 1 else 0.0
    moved = np.linalg.norm((after - before).mean(axis=0))
    return float(moved), float(angle), float(rest)
