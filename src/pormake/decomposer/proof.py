"""Prove a decomposition by building the crystal again.

There are five checks for every framework, each of which says something else:

``"parts"``
    The blocks, as they are now, are laid back into their places in the crystal. Every
    atom and every bond of the framework must be there exactly once, and no atom may be
    far from its place. What remains is how much the copies of a unit differ, because
    one block stands for all of them. If this fails, the blocks are wrong.
``"net"``
    Every edge of the net is followed through the crystal from bond to bond, and the
    net is compared with the known one whose name it has. The distances are those
    between connection points that meet. If this fails, the net is wrong.
``"own net"``
    PORMAKE builds the framework from nothing but the blocks and the net, which has the
    cell and the places of the vertices from the crystal. How the blocks are turned is
    left to PORMAKE. In a layer of finite blocks the joints settle within the
    measured in-plane cell. Neither blocks nor net say how a linker is turned
    about its axis, so this part of the displacements is told apart from the others.
``"ideal net"``
    The same on the net that this one is named after, in its regular geometry. A net
    that is not among the known ones is drawn from its connections alone. All lengths
    and angles follow from the blocks.
``"ideal net, blocks settled"``
    The same again, but in the end the blocks and the cell move to where the bonds
    between the blocks fit best. ``Decomposition.build(net="ideal")`` gives this.
    :meth:`Builder.build` settles the blocks, too, but nobody tells it which connection
    point of a node belongs to which linker, so that it may choose otherwise.

Only the first two say whether the decomposition is right. A block that settles may leave
a right place, and may hide that it was put into a wrong one.

Atoms are compared one by one. Where a unit ends up in another place, the report says
how far it moved and turned.
"""

import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Final, Literal, override

import numpy as np
from numpy.typing import NDArray

from ..assembly.contacts import has_room
from ..assembly.framework import Framework
from ..platform.ase_values import cell_of
from ..platform.time_limit import TimeIsOver, check_time, until
from .any_directions import build_any
from .comparison import (
    MAX_STRAIN,
    Comparison,
    Effort,
    Periodic,
    compare,
    composition_difference,
    equals_mirror_image,
)
from .crystal import Crystal
from .errors import DecompositionError
from .framework_net import FrameworkNet
from .laying_back import LaidBack, follow_edges, lay_back, misnamed
from .matching import Colors, Shape
from .movement import SMALL_SHIFT, Movement, find_free_hydrogen, find_movements
from .network import Network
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

# A structure that has to be mirrored is not preferred to one that need not be if it is
# closer by less than this (angstrom, root mean square).
_AS_GOOD = 0.05

#: The checks that build the framework again.
type BuildKind = Literal["own net", "ideal net", "ideal net, blocks settled"]
#: All checks, see above.
type CheckKind = Literal["parts", "net"] | BuildKind
#: What a build of rods and sheets took from the crystal, see :class:`Check`.
type ProofStart = Literal["", "bonds", "places", "net"]

# Kind of the check that lets the blocks settle.
SETTLED: Final = "ideal net, blocks settled"

# What the ideal net is called if it is no known one.
_DRAWN = "its net as drawn from the connections alone"


@dataclass(frozen=True, eq=False)
class Check:
    """The result of one check of one framework.

    Attributes
    ----------
    kind : str
        ``"parts"``, ``"net"``, ``"own net"``, ``"ideal net"``, or
        ``"ideal net, blocks settled"``.
    net : str
        Name of the net that was used; empty for ``"parts"``. For the ideal net
        it is also empty if the net was drawn from its connectivity alone; see
        :attr:`FrameworkNet.is_drawn`.
    reason : str
        Reason the check failed or produced no result; empty otherwise.
    max_displacement, max_heavy_displacement, rms_displacement : float
        Largest displacement of all atoms and of all atoms except hydrogen, and
        the root mean square of all displacements (angstrom). NaN if the check
        has no result. For ``"net"``, these are distances between the connection
        points that meet.
    cell_change : float
        Largest relative change of a length in the crystal, in any direction. On
        the net of the crystal, only rods and sheets change the cell.
    worst : tuple of (str, float)
        The atoms with the largest displacements: their labels in the file, and
        the displacements (angstrom).
    movements : tuple of Movement
        How far each unit was displaced and rotated.
    without_twist : float
        ``max_heavy_displacement`` if every linker were rotated about its axis
        to match its orientation in the crystal.
    framework : Framework or None
        The structure that was built.
    n_arrangements : int
        Number of arrangements of the blocks among which the best one was
        chosen. Rods and sheets often fit together in several ways.
    is_mirrored : bool
        Whether the crystal is chiral and was compared as its mirror image.
    is_cut : bool
        Whether a search was stopped before everything was tried, so that a
        result may be missing or a full search might give smaller displacements.
    start : str
        For rods and sheets, what was taken from the crystal to build them with
        their neighbors. ``"bonds"``: only which connection points are bonded.
        ``"places"``: also the cell and the positions of the blocks, from which
        the search for the best arrangement started. ``"net"``: the net between
        parallel rods or sheets as it is in the crystal, but not the bonds.
        Empty for other blocks and checks.
    """

    kind: CheckKind
    net: str = ""
    reason: str = ""
    max_displacement: float = np.nan
    max_heavy_displacement: float = np.nan
    rms_displacement: float = np.nan
    cell_change: float = np.nan
    worst: tuple[tuple[str, float], ...] = ()
    movements: tuple[Movement, ...] = ()
    without_twist: float = np.nan
    framework: Framework | None = field(default=None, repr=False)
    n_arrangements: int = 1
    is_mirrored: bool = False
    is_cut: bool = False
    start: ProofStart = ""

    @property
    def is_reproduced(self) -> bool:
        """bool: Whether the atoms are close to their positions in the crystal.

        Hydrogen atoms do not count. The mirror image of a chiral crystal is not
        accepted, and neither is a structure whose cell had to be stretched by
        more than 12 % to lay it on that of the crystal.
        """
        return (
            self.max_heavy_displacement <= REPRODUCED
            and self.cell_change <= MAX_STRAIN
            and not self.is_mirrored
        )

    def explain(self) -> str:
        """Return the result in one or two sentences."""
        match self.kind:
            case "parts":
                what = "Blocks laid back into the crystal"
                if self.reason:
                    return f"{what}: {self.reason}."
                return f"{what}: {self._distances()}."
            case "net":
                what = "Net compared with the bonds between the blocks"
                if self.reason:
                    return f"{what}: {self.reason}."
                return f"{what}: {self._describe_net()}."
            case "own net":
                return self._explain_build("Built on the net of the crystal")
            case "ideal net":
                return self._explain_build(f"Built on {self._ideal_net()}")
            case "ideal net, blocks settled":
                framework = self.framework
                has_stayed = (
                    framework is not None and not framework.info["settled"]
                )
                return self._explain_build(
                    f"Built on {self._ideal_net()}, with the blocks settled to "
                    "where the bonds between them fit best",
                    " They did not have to move." if has_stayed else "",
                )

    def _ideal_net(self) -> str:
        """Say what the ideal net is."""
        if self.net:
            return f"the ideal net {self.net}"
        # Without a result there may be no net at all, as for rods.
        return "the ideal net" if self.reason else _DRAWN

    def _describe_net(self) -> str:
        """Say how well the net agrees with the bonds."""
        text = "every edge is there"
        if not np.isnan(self.max_displacement):
            text += (
                ", and connection points that meet are at most "
                f"{self.max_displacement:.2f} Å apart"
            )
        return text + (f". It is {self.net}" if self.net else "")

    def _distances(self) -> str:
        """Say how far the atoms are from their places."""
        return (
            f"atoms are at most {self.max_displacement:.2f} Å from "
            f"their places ({self.max_heavy_displacement:.2f} Å without "
            f"hydrogen, {self.rms_displacement:.2f} Å root mean square)"
        )

    def _describe_start(self) -> str:
        """Say what the build took from the crystal, if that has to be said."""
        match self.start:
            case "":
                return ""
            case "bonds":
                return (
                    " Only the bonds between the blocks were taken from the "
                    "crystal. Cell, places and turns follow from them."
                )
            case "places":
                return (
                    " The build started from the crystal, with its cell and "
                    "the positions of its blocks. This shows that the blocks "
                    "fit together there, but not that PORMAKE would find this "
                    "arrangement by itself."
                )
            case "net":
                return (
                    " The search for the bonds between the blocks began with "
                    "the net as it lies in the crystal."
                )

    def _explain_build(self, what: str, remark: str = "") -> str:
        """Return the result of a check that built the framework again."""
        if self.reason:
            return f"{what}: no result, {self.reason}."
        text = f"{what}: {self._distances()}"
        text += f", lengths change by up to {100 * self.cell_change:.1f} %."
        if self.is_mirrored:
            text += (
                " This holds for the mirror image of the crystal. No way was "
                "found to superimpose the structure on the crystal itself."
            )
        text += self._describe_start() + remark
        if self.n_arrangements > 1:
            text += (
                f" This is the best of {self.n_arrangements} arrangements that "
                "the blocks allow."
            )
        if self.max_displacement > SMALL_SHIFT:
            moved = [m.explain() for m in self.movements]
            text += "".join(f" {sentence}" for sentence in moved if sentence)
            if self.without_twist < self.max_heavy_displacement / 2:
                text += (
                    " How linkers are turned about their axes follows from "
                    "neither the blocks nor the net. If they were turned as "
                    "in the crystal, atoms except hydrogen would be at most "
                    f"{self.without_twist:.2f} Å from their places."
                )
        if self.is_cut and not self.is_reproduced:
            text += (
                " Not all ways to superimpose the two structures were tried, "
                "so a better alignment may exist."
            )
        return text


@dataclass(frozen=True, eq=False)
class Proof:
    """The result of :meth:`Decomposition.verify`.

    Attributes
    ----------
    checks : list of list of Check
        The checks of every framework, in the order in which they were made.
    seconds : float
        Time limit in seconds given to :meth:`Decomposition.verify`.
    """

    checks: list[list[Check]]
    seconds: float

    @property
    def is_cut(self) -> bool:
        """bool: Whether a search was stopped early, so more time could help."""
        return any(check.is_cut for checks in self.checks for check in checks)

    def worst(self, kind: CheckKind) -> Check:
        """Return the worst check of one kind among all frameworks.

        A framework that is not reproduced is worse than one that is, even if its
        atoms are closer.

        Parameters
        ----------
        kind : str
            ``"parts"``, ``"net"``, ``"own net"``, ``"ideal net"`` or
            ``"ideal net, blocks settled"``.

        Returns
        -------
        Check
        """
        chosen = [c for checks in self.checks for c in checks if c.kind == kind]
        return max(
            chosen,
            key=lambda c: (
                bool(c.reason),
                not c.is_reproduced,
                c.max_heavy_displacement,
            ),
        )

    @property
    def is_complete(self) -> bool:
        """bool: Whether the blocks and the net are those of the crystal.

        The blocks contain every atom and every bond exactly once, with the
        geometry that they have there. The net joins them in the same way and
        has the right name.
        """
        return not (self.worst("parts").reason or self.worst("net").reason)

    @property
    def is_reproduced(self) -> bool:
        """bool: Whether PORMAKE rebuilds the crystal from its blocks and net.

        ``False`` does not mean that the decomposition is wrong; see
        :attr:`is_complete`.
        """
        return self.is_complete and self.worst("own net").is_reproduced

    @property
    def max_displacement(self) -> float:
        """float: Largest displacement of an atom in the rebuilt crystal.

        It is in angstrom, and the crystal is rebuilt on its own net.
        """
        return self.worst("own net").max_displacement

    @property
    def without_twist(self) -> float:
        """float: Largest displacement if all linkers had the right twist.

        It is in angstrom, on the net of the crystal, for all atoms except hydrogen, with
        every linker rotated about its axis as in the crystal.
        """
        return self.worst("own net").without_twist

    @property
    def cell_change(self) -> float:
        """float: Largest relative change of a length in the rebuilt crystal.

        The crystal is rebuilt on its own net.
        """
        return self.worst("own net").cell_change

    @property
    def conclusion(self) -> str:
        """str: Whether the blocks and the net are right, in a sentence or two.

        Rotated linkers are distinguished from a wrong decomposition. The text
        also says if the blocks settle close to the crystal. If they do not,
        that does not mean that the blocks or the net are wrong.
        """
        blocks, net = self.worst("parts").reason, self.worst("net").reason
        if blocks and net:
            return (
                "The blocks and the net do not describe the crystal: "
                f"{blocks}. {net[0].upper()}{net[1:]}."
            )
        if blocks:
            return (
                f"The blocks do not describe the crystal: {blocks}. The net "
                "does: it joins them in the right places."
            )
        if net:
            return (
                "The blocks are right: they hold every atom and every bond of "
                "the crystal exactly once. The net does not describe the "
                f"crystal: {net}."
            )
        text = (
            "The blocks and the net are right: they hold every atom and every "
            "bond of the crystal exactly once"
        )
        own = self.worst("own net")
        if own.reason:
            return (
                f"{text}. PORMAKE did not rebuild the crystal from them, so "
                f"it is not shown that this is possible: {own.reason}."
            )
        if own.is_reproduced:
            text += (
                ", and PORMAKE builds the crystal from them, with all "
                f"atoms except hydrogen within {REPRODUCED} Å."
            )
            if any(
                c.kind == "own net" and c.start == "places"
                for checks in self.checks
                for c in checks
            ):
                text += " It had to start from the places in the crystal."
        elif own.is_mirrored:
            text += (
                ". What PORMAKE builds from them is the mirror image of the "
                "crystal, with all atoms except hydrogen within "
                f"{own.max_heavy_displacement:.1f} Å, and no way was found to "
                "superimpose it on the crystal itself."
            )
        elif own.cell_change > MAX_STRAIN:
            text += (
                ". What PORMAKE builds from them has another cell than the "
                f"crystal: lengths change by up to {100 * own.cell_change:.0f} %."
            )
        elif own.without_twist <= REPRODUCED:
            text += (
                ". What PORMAKE builds from them differs from the "
                "crystal only by linkers that are turned about their axes."
            )
        else:
            text += (
                ". What PORMAKE builds from them differs from the crystal "
                f"by up to {own.max_heavy_displacement:.1f} Å."
            )
        settled = [
            c for checks in self.checks for c in checks if c.kind == SETTLED
        ]
        if settled and all(check.is_reproduced for check in settled):
            net = "the ideal net" if all(c.net for c in settled) else _DRAWN
            text += (
                f" On {net}, with the blocks settled, all atoms except "
                f"hydrogen are within {REPRODUCED} Å of the crystal."
            )
        return text

    @override
    def __str__(self) -> str:
        """Return the outcome, and then the checks of every framework."""
        lines = [self.conclusion]
        for k, checks in enumerate(self.checks):
            # Without an ideal net both builds on it have the same reason.
            texts = [
                check.explain()
                for before, check in zip([None, *checks], checks, strict=False)
                if before is None
                or not check.reason
                or check.reason != before.reason
            ]
            if len(self.checks) > 1:
                texts = [f"Framework {k + 1}. {text}" for text in texts]
            lines += texts
        return "\n".join(lines)

    @override
    def __repr__(self) -> str:
        """Return the main numbers."""
        own = self.worst("own net")
        if own.reason:
            return f"Proof: not rebuilt, {own.reason}"
        return (
            f"Proof: {'reproduced' if self.is_reproduced else 'differs'}, "
            f"largest displacement {self.max_displacement:.3f} Å, cell change "
            f"{100 * self.cell_change:.2f} %"
        )


def prove(frameworks: Sequence[FrameworkNet], seconds: float = 60.0) -> Proof:
    """Check all frameworks of a crystal.

    Parameters
    ----------
    frameworks : list of FrameworkNet
        The frameworks with their nets and units.
    seconds : float, optional
        Time after which no further search begins and those that run are given
        up. Blocks and net are checked in any case. The settled builds on
        ideal nets come last. A layer of finite blocks can also spend time
        fitting its joints on its own net.

    Returns
    -------
    Proof
        The result, which may be that something could not be checked.
    """
    deadline = time.monotonic() + seconds
    checks = [_check_parts_and_net(framework) for framework in frameworks]
    for kind, check in _BUILDS:
        for framework, found in zip(frameworks, checks, strict=True):
            try:
                with until(deadline):
                    found.append(check(framework.crystal, framework, deadline))
            except TimeIsOver:
                text = f"the time limit of {seconds:.0f} s was reached first"
                found.append(Check(kind, reason=text, is_cut=True))
    return Proof(checks, seconds)


def _check_parts_and_net(framework: FrameworkNet) -> list[Check]:
    """Lay the blocks back into their places, and follow the edges."""
    crystal, laid = framework.crystal, None
    try:
        laid = lay_back(crystal, framework)
        parts = _describe_parts(crystal, laid)
    except DecompositionError as error:
        parts = Check("parts", reason=str(error))
    name = framework.name or ""
    try:
        gaps = follow_edges(crystal, framework, laid)
        if wrong := misnamed(framework):
            raise DecompositionError(f"it is not {' or '.join(wrong)}")
    except DecompositionError as error:
        return [parts, Check("net", name, str(error))]
    if laid is None or not len(gaps):
        return [parts, Check("net", name)]
    largest = float(gaps.max())
    rms = float(np.sqrt(np.mean(gaps**2)))
    return [parts, Check("net", name, "", largest, largest, rms, 0.0)]


def _describe_parts(crystal: Crystal, laid: Sequence[LaidBack]) -> Check:
    """Return the check for blocks that hold all atoms and bonds."""
    atoms = np.concatenate([one.atoms for one in laid])
    offsets = np.vstack([one.offsets for one in laid])
    distances = np.linalg.norm(offsets, axis=1)
    is_heavy = crystal.atoms.numbers[atoms] != 1
    largest = int(np.argmax(distances.round(3)))
    return Check(
        "parts",
        max_displacement=float(distances.max()),
        max_heavy_displacement=float(distances[is_heavy].max(initial=0.0)),
        rms_displacement=float(np.sqrt(np.mean(distances**2))),
        cell_change=0.0,
        worst=((crystal.labels[atoms[largest]], float(distances[largest])),),
    )


def _check_own_net(
    crystal: Crystal, framework: FrameworkNet, deadline: float
) -> Check:
    """Build the framework on its net as it is in the crystal."""
    if framework.has_rods:
        return _check_rods("own net", crystal, framework, deadline)
    return _check_net("own net", "", crystal, framework, deadline)


def _check_rods(
    kind: BuildKind,
    crystal: Crystal,
    framework: FrameworkNet,
    deadline: float,
) -> Check:
    """Build a framework of rods or sheets.

    The first way takes nothing from the crystal but the bonds between the blocks.
    If the result is another arrangement of the same blocks, parallel rods are joined
    by a search that does not know the bonds, but how the net lies in the crystal. What
    is left starts from all places in the crystal, which shows less, so it only counts
    if nothing else reproduces it.
    """
    check_time()
    if framework.network.rank == 2:
        # Neither a cell from bonds alone nor a projection of parallel
        # rods or sheets is available for a layer.
        return _check_bonds(kind, crystal, framework, "places", deadline)
    best = _check_bonds(kind, crystal, framework, "bonds", deadline)
    if best.is_reproduced:
        return best
    near = _check_bonds(kind, crystal, framework, "places", deadline)
    others, is_cut = [], False
    try:
        # A projection may merge finite copies. Only the bonds of the
        # original graph say where each copy belongs in the proof.
        vertices = framework.network.vertices
        if all(framework.units[f][0].is_periodic for f in vertices):
            built = build_rods(
                crystal,
                shrink(framework.network),
                framework.units,
                deadline - time.monotonic(),
            )
            found = _judge(kind, "", crystal, framework, built, deadline)
            others = [replace(found, start="net")]
            is_cut = others[0].is_cut
    except DecompositionError:
        is_cut = time.monotonic() > deadline
    except TimeIsOver:
        is_cut = True
    for other in [*others, near]:
        if other.is_reproduced or (
            not other.reason
            and (
                best.reason
                or other.max_heavy_displacement < best.max_heavy_displacement
            )
        ):
            best = other
        if best.is_reproduced:
            return best
    return replace(best, is_cut=best.is_cut or is_cut)


def _check_bonds(
    kind: BuildKind,
    crystal: Crystal,
    framework: FrameworkNet,
    start: Literal["bonds", "places"],
    deadline: float,
) -> Check:
    """Build a framework of rods or sheets whose bonds are known."""
    try:
        whole, atoms = build_any(
            crystal, framework.network, framework.units, start=start
        )
    except DecompositionError as error:
        return Check(kind, reason=str(error))
    check = _judge_known(kind, "", crystal, framework, whole, atoms, deadline)
    return replace(check, start=start)


def _check_ideal_net(
    crystal: Crystal, framework: FrameworkNet, deadline: float
) -> Check:
    """Build the framework on its net in a regular geometry."""
    if framework.has_rods and framework.network.rank == 2:
        return Check("ideal net", reason="a layer of rods has no ideal net")
    return _check_net(
        "ideal net", framework.name or "", crystal, framework, deadline
    )


def _check_settled(
    crystal: Crystal, framework: FrameworkNet, deadline: float
) -> Check:
    """Build the framework on that net and let its blocks settle."""
    name = framework.name or ""
    if framework.has_rods:
        return Check(SETTLED, name, "rods and sheets do not settle")
    return _check_net(SETTLED, name, crystal, framework, deadline)


# The checks that build, in this order.
_BUILDS: tuple[
    tuple[BuildKind, Callable[[Crystal, FrameworkNet, float], Check]], ...
] = (
    ("own net", _check_own_net),
    ("ideal net", _check_ideal_net),
    (SETTLED, _check_settled),
)


def _check_net(
    kind: BuildKind,
    name: str,
    crystal: Crystal,
    framework: FrameworkNet,
    deadline: float,
) -> Check:
    """Build the framework on a net that has a slot for each of its units."""
    if not framework.has_rods:
        if framework.network.rank < 2:
            text = (
                "it is a chain, and PORMAKE builds layers and frameworks only"
            )
            return Check(kind, name, text)
        # Rods have no ideal net. To say so takes no time.
        check_time()
    network = framework.network
    try:
        match kind:
            case "own net":
                topology = framework.topology
            case "ideal net" | "ideal net, blocks settled":
                topology = framework.ideal_topology
                name = "" if framework.is_drawn else name
        slots = fill_slots(crystal, with_single_edges(network), framework.units)
        # The neighbors of a node in a layer can be coplanar even when
        # its bonds lean out of the plane. Fit the joints in the given
        # cell without using the observed turns of the blocks.
        settles = kind == SETTLED or (kind == "own net" and network.rank == 2)
        check_time()
        whole, atoms = build_again(
            topology,
            slots,
            keep_cell=kind == "own net",
            settle=settles,
        )
    except DecompositionError as error:
        return Check(kind, name, str(error).removesuffix("."))
    return _judge_known(kind, name, crystal, framework, whole, atoms, deadline)


def _judge_known(
    kind: BuildKind,
    name: str,
    crystal: Crystal,
    framework: FrameworkNet,
    whole: Framework,
    atoms: NDArray[np.int64],
    deadline: float,
) -> Check:
    """Return the check for a structure whose ``atoms`` in the crystal are known."""
    network = framework.network
    target, order = crystal_of(crystal, network)
    partners = np.searchsorted(order, atoms)
    result = compare(
        as_periodic(whole.atoms, network.rank),
        target,
        partners,
        _interchangeable(crystal, network, order),
    )
    if result is None:
        raise ValueError(
            "The structure does not have as many atoms as the crystal."
        )
    known = np.argsort(partners)
    check = _describe(kind, name, crystal, framework, whole, result, 1, known)
    if not check.is_reproduced:
        # A net that can fold may have got another cell, and where blocks may
        # turn either way the result may be the mirror image. The comparison
        # does not know which atom is which, so hydrogen has to fit as well.
        # Only methyl groups turn, whatever the net and the blocks are.
        effort = Effort(deadline)
        other = _lay_on([whole], target, effort, REPRODUCED)
        solid = ~find_free_hydrogen(crystal)[order]
        if other and other[1].displacements[solid].max() <= REPRODUCED:
            check = _describe(kind, name, crystal, framework, *other)
            return replace(check, is_cut=effort.is_cut)
    return check


def _interchangeable(
    crystal: Crystal, network: Network, order: NDArray[np.int64]
) -> list[NDArray[np.int64]]:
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
    # Colors follow from elements and bonds alone.
    nowhere = np.zeros((0, 3))
    colors = Colors().paint(Shape(numbers, nowhere, bonds, nowhere)).colors
    groups = defaultdict(list)
    for f, fragment in enumerate(network.part.fragments):
        for i in fragment.atoms:
            groups[f, colors[index[i]]].append(index[i])
    return [np.array(group) for group in groups.values() if len(group) > 1]


def _judge(
    kind: BuildKind,
    net: str,
    crystal: Crystal,
    framework: FrameworkNet,
    built: Sequence[Framework],
    deadline: float,
) -> Check:
    """Return the check for the structure that is closest to the crystal."""
    target, _ = crystal_of(crystal, framework.network)
    effort = Effort(deadline)
    best = _lay_on(built, target, effort)
    if best is None:
        difference = composition_difference(
            built[0].atoms.numbers, target.numbers
        )
        text = (
            "the result is so different that its atoms have no counterparts "
            "within 3 Å"
        )
        if len(built) > 1:
            text = (
                "the same blocks fit together in several ways, and in none of "
                f"the {len(built)} results do the atoms have counterparts "
                "within 3 Å"
            )
        if difference:
            text = f"the composition differs ({difference})"
        if effort.is_cut and not difference:
            text = (
                "the search to superimpose it on the crystal stopped before "
                "all alignments were tried"
            )
        return Check(kind, net, text, framework=built[0], is_cut=effort.is_cut)
    n = len(built) if framework.has_rods else 1
    check = _describe(kind, net, crystal, framework, *best, n)
    return replace(check, is_cut=effort.is_cut)


def _lay_on(
    built: Sequence[Framework],
    target: Periodic,
    effort: Effort,
    within: float | None = None,
) -> tuple[Framework, Comparison] | None:
    """Return the structure closest to a crystal, mirrored only if it has to be."""
    best = _closest(built, target, within, effort)
    if best is None or not best[1].is_mirrored:
        return best
    if equals_mirror_image(target):
        return best[0], replace(best[1], is_mirrored=False)
    other = _closest(built, target, REPRODUCED, effort, may_mirror=False)
    if other is not None and (
        other[1].max_heavy_displacement <= REPRODUCED
        or other[1].rms_displacement < best[1].rms_displacement + _AS_GOOD
    ):
        return other
    return best


def _closest(
    built: Sequence[Framework],
    target: Periodic,
    within: float | None,
    effort: Effort,
    *,
    may_mirror: bool = True,
) -> tuple[Framework, Comparison] | None:
    """Return the structure that is closest to a crystal, and how close."""
    best = None
    for whole in built:
        # Blocks can also meet in a cell that is almost flat. All its atoms
        # touch each other, and listing these contacts takes forever.
        if not has_room(len(whole.atoms), cell_of(whole.atoms)):
            continue
        ours = as_periodic(whole.atoms, len(target.lattice))
        result = compare(
            ours, target, within=within, effort=effort, may_mirror=may_mirror
        )
        if result is not None and (
            best is None or result.rms_displacement < best[1].rms_displacement
        ):
            best = whole, result
    return best


def _describe(
    kind: BuildKind,
    net: str,
    crystal: Crystal,
    framework: FrameworkNet,
    built: Framework,
    result: Comparison,
    n_arrangements: int = 1,
    known: NDArray[np.int64] | None = None,
) -> Check:
    """Return a check with the numbers of a comparison.

    ``known`` tells for every atom of the framework in the crystal which atom of
    the structure stands for it, if that follows from the way it was built.
    """
    _, order = crystal_of(crystal, framework.network)
    movements, without_twist = find_movements(
        crystal, framework, order, result, known
    )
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
        movements,
        without_twist,
        built,
        n_arrangements,
        result.is_mirrored,
    )
