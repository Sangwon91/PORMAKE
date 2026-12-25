"""Build frameworks from rods or sheets joined by linkers.

A block that repeats in ``d`` directions already fills these directions of
space. Shrink every such block to a point, and what remains of the framework
is a net that repeats in the other ``3 - d`` directions only: a layer for
parallel rods (``hcb`` for MOF-74, ``sql`` for MIL-53), and a simple chain
for a stack of sheets (:func:`stack`). :class:`PeriodicBuilder` takes such a
net, a :class:`~pormake.blocks.periodic_block.PeriodicBlock` for every node and a
linker for every edge. One edge stands for all linkers between two blocks,
as many per period as there are connection points facing each other.

The build is a search followed by a refinement:

1. Give all blocks a common period along the directions in which they repeat.
2. For every node, list the orientations of its block, rotated, turned over
   or mirrored, that point connection points at every neighbor.
3. For every edge and every pair of orientations, find the ways to pair up
   the connection points through linkers (:mod:`~pormake.rods_sheets.periodic_joints`),
   and combine the best ones over the whole net.
4. Refine the most promising combinations: the free cell vectors, the
   position of every block, the rotation of rods about their axis and that
   of every linker are chosen such that all joints fit as well as possible.
   Blocks and linkers stay rigid.
5. Drop copies of the same crystal. Where atoms would overlap, turn straight
   linkers about their axes, and where that is not enough, bent ones about the
   line between their ends, which bends their joints. The best fit among the
   arrangements without overlap wins. Fuse the bonds into a
   :class:`~pormake.assembly.framework.Framework`.

If the net and its blocks repeat within the cell, all this happens in the
smallest cell (:mod:`~pormake.nets.repeats`). Each layer of a net stands for one
period of the rods, so a net that is repeated across its layers gives longer
rods, and one that is repeated within them more rods. Blocks that are missing are
arranged as if they were there, and exchanged in the end.

Blocks are symmetric, so many choices are equally good and only rounding
errors tell them apart, which differ from one library for linear algebra to
the next. All decisions therefore treat numbers as equal that nearly are, and
then follow a fixed order (:func:`~pormake.rods_sheets.periodic_joints.ranked`).

Rods are parallel, and finite nodes cannot be mixed with periodic ones.
"""

import copy
import itertools
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cached_property

import ase
import ase.neighborlist
import numpy as np
import scipy.optimize
from ase.geometry import minkowski_reduce
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..assembly.builder import Builder
from ..assembly.capping import cap_ends, find_stand_ins
from ..assembly.framework import Framework
from ..assembly.twist import CLASH_WEIGHT, STRETCH_WEIGHT
from ..blocks.periodic_block import (
    SAME_PLACE,
    PeriodicBlock,
    nearest,
    rotation,
    sheet_symmetries,
)
from ..contacts import CLASH_FRACTION, clash_radii, has_room, number_parts
from ..log import logger
from ..nets.net import NetDescription, NetEdge, NetNode
from ..nets.repeats import (
    count_layers,
    describe_repetition,
    fold,
    number_blocks,
    read_edges,
)
from ..nets.topology import Topology
from .periodic_joints import (
    BEND_LENGTH,
    NO_LINKER,
    SAME_MISFIT,
    TWIST_WEIGHT,
    Linker,
    Sites,
    block_sites,
    distinct_bonds,
    find_joints,
    joined,
    joint_misfit,
    ranked,
    twist_mismatches,
)

# Blocks with different periods are stretched to a common one by at most this.
MAX_STRAIN = 0.02
MAX_REPEATS = 4

# Joints that fit worse than this are not bonds any more (angstrom, degrees).
MAX_GAP = 0.5
MAX_BEND = 30.0
# A bend that relaxes without much strain; larger ones are reported.
LARGE_BEND = 10.0

# Where atoms would overlap, straight linkers are turned out of the common
# plane in steps of this (degrees).
TURN_STEP = 15
# Every degree by which a bent linker is turned bends its joints further. The
# best angle is searched for in steps of this, and then to a degree.
BENT_TURN_STEP = 5

# Combinations of orientations kept during the search, and refined after it.
# In 114 builds with database linkers, a search that was four times wider found
# nothing better.
BEAM_WIDTH = 300
N_REFINED = 48
# Pairings of connection points tried per edge and pair of orientations.
MAX_JOINTS = 4

# Pull towards the start of a refinement, as a gap in angstrom per angstrom.
# Bent linkers often fit equally well over a wide range. The result is then the
# nearest place to the start instead of one that depends on rounding errors.
# Real misfits are 100 times steeper at least.
START_WEIGHT = 3e-4

# Refinements of arrangements that fit take 5 to 30 steps.
MAX_STEPS = 100

# Lattices are the same if their vectors agree this well (relative).
LATTICE_TOLERANCE = 5e-3

# Two arrangements fit equally well, and one has no gaps and bends, within this
# (square angstrom). Atoms are compared only if the scores and the volumes per
# cell (relative) agree this well.
SCORE_TOLERANCE = 1e-4
VOLUME_TOLERANCE = 1e-3

# Joints that fit badly can span a cell that is flat. Its volume, relative to
# that of a box with the same edges, is then zero but for rounding errors.
FLAT_CELL = 1e-6

# Closest contacts are equal within this (relative to the van der Waals radii).
SAME_CONTACT = 0.01

# Rotations about the rod axis that are tried, in degrees.
ROD_ROTATION_STEP = 5


class PeriodicBuildError(ValueError):
    """The blocks cannot be joined on the net."""


@dataclass(frozen=True)
class Junction:
    """How well two blocks fit together at one bond between them.

    Attributes
    ----------
    edge : int
        Edge slot of the net.
    node : int
        Node slot on this side of the bond.
    connection_point : int
        Atom index of the connection point in the block at ``node``.
    gap : float
        Distance in angstrom between the connection points of both blocks.
    bend : float
        Angle in degrees by which the bonds to them miss a straight line.
    twist : float
        Angle in degrees between the planes that meet here, from 0 to 90.
        NaN if one side has no planar group.
    """

    edge: int
    node: int
    connection_point: int
    gap: float
    bend: float
    twist: float


def stack(n_sheets=1):
    """Return the net for a stack of sheets.

    Parameters
    ----------
    n_sheets : int, optional
        Number of sheets in one period of the stack. Each has a node type of
        its own, so ``stack(2)`` allows for two different sheets.

    Returns
    -------
    Topology
        A chain along the third cell vector.
    """
    n = n_sheets
    return Topology.from_net(
        NetDescription(
            name="stack",
            space_group="P1",
            cell=(10.0, 10.0, float(n), 90.0, 90.0, 90.0),
            nodes=tuple(
                NetNode(f"V{k + 1}", 2, (0.0, 0.0, k / n)) for k in range(n)
            ),
            edges=tuple(
                NetEdge(
                    (0.0, 0.0, (k + 0.5) / n),
                    ((0.0, 0.0, k / n), (0.0, 0.0, (k + 1) / n)),
                )
                for k in range(n)
            ),
            periodicity=1,
        )
    )


class PeriodicBuilder:
    """Build frameworks from rods or sheets joined by linkers.

    The counterpart of :class:`~pormake.assembly.builder.Builder` for nets whose nodes
    are :class:`~pormake.blocks.periodic_block.PeriodicBlock` instances.
    """

    def build_by_type(self, topology, node_bbs, edge_bbs=None, **kwargs):
        """Build a framework from the blocks of each node and edge type.

        Parameters
        ----------
        topology : Topology
            See :meth:`build`.
        node_bbs : dict
            Maps node type to its periodic block.
        edge_bbs : dict, optional
            Maps edge type (tuple of two node types) to its linker. The
            blocks at both ends of other edges are bonded directly.
        **kwargs
            Forwarded to :meth:`build`.

        Returns
        -------
        Framework
            See :meth:`build`.
        """
        bbs = Builder().make_bbs_by_type(topology, node_bbs, edge_bbs)
        return self.build(topology, bbs, **kwargs)

    def build(self, topology, bbs, *, mirror=None, wrap=True):
        """Build a framework from a block for every slot of the net.

        Parameters
        ----------
        topology : Topology
            A layer (``periodicity`` 2) for rods, a chain (``periodicity`` 1,
            see :func:`stack`) for sheets. Only its connectivity and the
            approximate directions of its edges are used. Repeat it to have
            room for defects: ``topology * (2, 1, 3)`` has two rods for each
            of the net and three periods of them. All periods need the same
            blocks, except for what is missing.
        bbs : list
            Block of every slot: a ``PeriodicBlock`` for nodes; for edges a
            ``BuildingBlock``, or ``None`` to bond the nodes directly. A
            linker needs an even number of connection points, half of which
            go to each side. Where the functions of
            :mod:`pormake.assembly.capping` took something out, everything
            else stays where it is in the whole framework.
        mirror : bool, optional
            Whether rods and sheets may be placed as their mirror images. By
            default, all but those with stereocenters may; a log message
            names the atoms if that excludes mirror images. A rod can be
            chiral without them: MOF-74 contains helices of both hands.
            Linkers are never mirrored.
        wrap : bool, optional
            Whether to move all atoms into the unit cell.

        Returns
        -------
        Framework
            The framework that fits best. Several may fit equally well, and
            then it takes :meth:`build_all` to find the one that a material
            adopts; a log message says so. Rods run along the third cell
            vector, sheets along the first two. ``info`` holds

            ``topology``
                The net in its final geometry.
            ``located_bbs``
                Per slot, the placed ``PeriodicBlock`` of a node, which is one
                period of it, or a tuple with the placed linkers of an edge.
            ``junctions``
                A :class:`Junction` for each side of every new bond. There are
                none at open ends.
            ``max_gap``, ``max_bend``, ``max_twist``
                Largest values among the junctions.
            ``min_contact``
                Shortest distance between atoms more than two bonds apart, as
                a fraction of the sum of their van der Waals radii. Values
                below about 0.75 mean that atoms overlap. Atoms of the same
                rod, sheet or linker do not count, as blocks are rigid, but
                those of its periodic images do, and so do two caps that
                replace the same linker. Straight linkers are turned
                about their axes, away from the coplanar arrangement, where
                that prevents overlap. Bent linkers with two connection points
                are turned about the line between them, which bends their bonds
                to the blocks. Such an arrangement is returned only if it fits
                better than all that have room without.
            ``mirrored``
                The node slots with the mirror image of a chiral block.
            ``strains``
                Per slot, the relative change of the period of a node.
            ``relax_obj``
                Sum of the squared gaps and bends, where a bend of 0.1 rad
                counts like a gap of 0.05 angstrom (square angstrom).
            ``max_rmsd``, ``mean_rmsd``
                Root mean square gap of the linkers in angstrom.

        Raises
        ------
        PeriodicBuildError
            If the blocks do not suit the net, have no common period, leave
            connection points unpaired or cannot be joined without large
            gaps or bends.
        """
        return self._frameworks(topology, bbs, mirror, wrap, only_best=True)[0]

    def build_all(self, topology, bbs, *, mirror=None, wrap=True, seconds=None):
        """Build every distinct way in which the blocks fit together.

        Rods and sheets can often be joined in several ways, for example with
        neighboring rods of equal or of opposite handedness, and which one a
        material adopts may depend on more than the fit of its bonds.

        Parameters
        ----------
        topology, bbs, mirror, wrap
            See :meth:`build`.
        seconds : float, optional
            Longest time for the search, unlimited by default. Nothing is
            returned if it does not suffice.

        Returns
        -------
        list of Framework
            The frameworks that were found, at most 48. Those without
            overlapping atoms come first, by how well the blocks fit: first
            those without gaps and bends, then by the bends and twists of all
            joints. One whose bonds were bent on purpose to make room comes
            after all that fit as well without. If the net and its blocks
            repeat within the cell, those that repeat in the same way come
            before all others. The first is the result of :meth:`build`. Mirror images are left out, and a linker with two
            different ends is placed in one direction only.

        Raises
        ------
        PeriodicBuildError
            See :meth:`build`. Also if the time is over.
        """
        return self._frameworks(
            topology, bbs, mirror, wrap, only_best=False, seconds=seconds
        )

    def _frameworks(self, topology, bbs, mirror, wrap, only_best, seconds=None):
        """Return the frameworks for :meth:`build` and :meth:`build_all`."""
        bbs, stand_ins = find_stand_ins(bbs)
        assembly = _Assembly(topology, bbs, mirror, seconds)
        free, overlapping = assembly.arrangements(every=not only_best)
        chosen = (free + overlapping)[: 1 if only_best else N_REFINED]
        frameworks = [
            assembly.framework(found, wrap, stand_ins) for found in chosen
        ]
        for doubt in find_doubts(frameworks[0]):
            logger.warning("%s", doubt)
        equal = [
            s for s in free if s.misfit <= free[0].misfit + SCORE_TOLERANCE
        ]
        if only_best and len(equal) > 1:
            logger.info(
                "The blocks fit equally well in another arrangement; "
                "build_all returns all of them."
            )
        if mirrored := {
            bbs[i].name for f in frameworks for i in f.info["mirrored"]
        }:
            logger.info(
                "Contains the mirror image of %s, see info['mirrored']; pass "
                "mirror=False to keep all blocks as they are.",
                " and ".join(sorted(mirrored)),
            )
        return frameworks


def find_doubts(framework):
    """Say in words what speaks against a framework of rods or sheets.

    Parameters
    ----------
    framework : Framework
        A framework made by :class:`PeriodicBuilder`.

    Returns
    -------
    list of str
        One sentence for each problem: overlapping atoms, and bonds that are
        strongly bent. These are the warnings that the builder logs for the
        best framework; :meth:`PeriodicBuilder.build_all` returns others.
    """
    doubts = []
    if (contact := framework.info["min_contact"]) < CLASH_FRACTION:
        doubts.append(
            f"Atoms overlap: the closest are at {100 * contact:.0f}% of "
            "their van der Waals distance."
        )
    if (bend := framework.info["max_bend"]) > LARGE_BEND:
        doubts.append(
            "The linker does not suit the blocks: bonds between them are "
            f"bent by up to {bend:.0f} degrees."
        )
    return doubts


@dataclass(frozen=True)
class _Edge:
    """An edge of the net, from the first node to an image of the second."""

    slot: int
    nodes: tuple[int, int]
    image: np.ndarray
    ends: tuple[int, int]


@dataclass(frozen=True)
class _Pose:
    """An orientation of a block that serves every edge of its node.

    Attributes
    ----------
    matrix : numpy.ndarray of shape (3, 3)
        Rotation or reflection, applied to row vectors from the right.
    sites : Sites
        The connection points after applying it.
    ports : tuple of list of int
        For each edge end at the node, the connection points that serve it.
    """

    matrix: np.ndarray
    sites: Sites
    ports: tuple[list[int], ...]


@dataclass(frozen=True)
class _State:
    """A choice of a pose for every node and a joint for every edge."""

    poses: dict
    joints: dict
    cost: float


@dataclass(frozen=True)
class _Layout:
    """Blocks and linkers placed in a unit cell.

    ``matrices`` and ``positions`` place the block of every node, and
    ``links`` holds the linkers of every edge slot as ``(link, targets,
    matrix, shift)``. ``score`` is the misfit of all joints including a small
    contribution of their twists (square angstrom).
    """

    cell: np.ndarray
    matrices: dict
    positions: dict
    links: dict
    score: float


@dataclass(frozen=True)
class _Start(_Layout):
    """The start of a refinement, which needs to know the poses."""

    poses: dict


@dataclass(frozen=True)
class _Solution(_Layout):
    """A refined arrangement with its misfit without the twists."""

    misfit: float


@dataclass(frozen=True)
class _Merged:
    """The atoms of all placed blocks, joined by bonds.

    ``vectors`` point from the first to the second atom of every bond, which
    tells which of its periodic images an atom is bonded to. ``owners`` numbers
    the block of every atom. Every cap has its own. ``is_endless`` marks the
    atoms of rods and sheets.
    """

    atoms: ase.Atoms
    bonds: np.ndarray
    vectors: np.ndarray
    bond_types: list[str]
    owners: np.ndarray
    is_endless: np.ndarray

    @cached_property
    def near(self):
        """set of tuple: Pairs of atoms at most two bonds apart.

        Two atoms may be joined through several images, so the three numbers
        of the cell of the second atom follow the two indices.
        """
        first, second = self.atoms.positions[self.bonds.T]
        inverse = np.linalg.inv(self.atoms.cell.array)
        cells = np.rint((self.vectors - second + first) @ inverse).astype(int)
        bonded = defaultdict(list)
        for (i, j), cell in zip(
            self.bonds.tolist(), cells.tolist(), strict=True
        ):
            bonded[i].append((j, *cell))
            bonded[j].append((i, *(-n for n in cell)))
        pairs = {
            (i, *other) for i, others in bonded.items() for other in others
        }
        for others in bonded.values():
            for (i, *from_i), (j, *from_j) in itertools.permutations(others, 2):
                cell = (n - m for m, n in zip(from_i, from_j, strict=True))
                pairs.add((i, j, *cell))
        return pairs


@dataclass(frozen=True)
class _Crystal:
    """A periodic arrangement of atoms that can be compared with another."""

    cell: np.ndarray
    numbers: np.ndarray
    positions: np.ndarray

    @cached_property
    def reduced_cell(self):
        """numpy.ndarray of shape (3, 3): The shortest lattice vectors."""
        return minkowski_reduce(self.cell)[0]

    @cached_property
    def tree(self):
        """scipy.spatial.cKDTree: Finds atoms by fractional coordinates."""
        return cKDTree(self._wrapped(self.positions), boxsize=1.0)

    def _wrapped(self, positions):
        """Return fractional coordinates from 0 to below 1."""
        x = positions @ np.linalg.inv(self.cell)
        x -= np.floor(x)
        # A tiny negative number is rounded up to exactly 1.
        return np.where(x >= 1.0, 0.0, x)

    def is_copy_of(self, other):
        """Return whether this is the other crystal, moved or mirrored.

        Both must have the same atoms per unit cell.
        """
        kinds, counts = np.unique(self.numbers, return_counts=True)
        rare = kinds[np.argmin(counts)]
        anchor = np.argmax(self.numbers == rare)
        images = other.positions[other.numbers == rare]
        matrices = _isometries(self.reduced_cell, other.reduced_cell)
        shifts = images - (self.positions[anchor] @ matrices)[:, np.newaxis]
        # A few atoms, taken from all blocks, rule out nearly all movements.
        few = slice(None, None, len(self.numbers) // 8 + 1)
        moved = (self.positions[few] @ matrices)[:, np.newaxis]
        points = moved + shifts[:, :, np.newaxis]
        return any(
            other._holds(self.numbers, self.positions @ matrices[k] + shift)
            for k, found in enumerate(other._holds(self.numbers[few], points))
            for shift in shifts[k, found]
        )

    def _holds(self, numbers, points):
        """Return whether all points of each group fall on its atoms.

        Parameters
        ----------
        numbers : numpy.ndarray of int, shape (n,)
            Atomic numbers of the points.
        points : numpy.ndarray of shape (..., n, 3)
            Any number of groups of points.
        """
        _, found = self.tree.query(self._wrapped(points))
        offsets = (points - self.positions[found]) @ np.linalg.inv(self.cell)
        offsets = (offsets - np.rint(offsets)) @ self.cell
        close = np.linalg.norm(offsets, axis=-1) < SAME_PLACE
        return (close & (self.numbers[found] == numbers)).all(axis=-1)


def _isometries(cell, other):
    """Return the rotations and reflections between two reduced lattices."""
    # The reduced vectors of one lattice are short vectors of the other.
    steps = np.array(list(itertools.product((-1, 0, 1), repeat=3))) @ other
    lengths = np.linalg.norm(steps, axis=1)
    candidates = [
        steps[np.abs(lengths - length) < SAME_PLACE]
        for length in np.linalg.norm(cell, axis=1)
    ]
    images = np.array(list(itertools.product(*candidates)))
    matrices = np.linalg.inv(cell) @ images.reshape(-1, 3, 3)
    u, stretches, vt = np.linalg.svd(matrices)
    rigid = np.abs(stretches - 1.0).max(axis=1) < LATTICE_TOLERANCE
    return u[rigid] @ vt[rigid]


class _Assembly:
    """The working state of one build."""

    def __init__(self, topology, bbs, mirror, seconds=None):
        """Check the input and derive everything that does not change."""
        self.seconds = np.inf if seconds is None else seconds
        self.deadline = time.monotonic() + self.seconds
        self.topology = topology
        d = _check_blocks(topology, bbs)

        # Directions in which the blocks repeat, and those of the net.
        self.block_axes = [2] if d == 1 else [0, 1]
        self.net_axes = [k for k in range(3) if k not in self.block_axes]

        # Each layer of the net stands for a period of the blocks. Only the
        # first is arranged, and its slots stand for those of all.
        task = describe_repetition(topology, number_blocks(bbs))
        self.periods, layers = count_layers(task, self.block_axes)
        self.counts = [1] * d
        self.slots = {(i, 0): i for i in range(topology.n_slots)}
        if layers is not None:
            self.slots = {
                (layers.originals[i], self._layer(step, self.periods)): i
                for i, step in layers.cells.items()
            }
            task = task.only(layers.originals.values())
        self.task = task
        self.nodes = [
            i for i in topology.node_indices.tolist() if i in task.slots
        ]
        edges = [e for e in read_edges(topology) if e[0] in task.slots]
        self.linker_bbs = {e: bbs[e] for e, *_ in edges}
        self.blocks, self.strains = _with_common_period(
            {i: bbs[i] for i in self.nodes}
        )
        self.lattice = self.blocks[self.nodes[0]].lattice
        self.edges, self.directions = _with_directions(edges, self.net_axes)
        self.linkers = {
            e: Linker(NO_LINKER if bb is None else block_sites(bb))
            for e, bb in self.linker_bbs.items()
        }
        for e, linker in self.linkers.items():
            if (n := len(linker.sites.points)) % 2 or n == 0:
                raise PeriodicBuildError(
                    f"the linker {self.linker_bbs[e].name} on edge slot {e} "
                    f"has {n} connection points; an even number is needed"
                )
        self.may_mirror = dict.fromkeys(self.nodes, mirror)
        if mirror is None:
            centers = {i: bbs[i].stereocenters.tolist() for i in self.nodes}
            self.may_mirror = {i: not found for i, found in centers.items()}
            _report_unused_mirror_images(bbs, centers)

    @staticmethod
    def _layer(step, counts):
        """Return the number of a layer, or of many, from its place."""
        return np.ravel_multi_index(
            np.transpose(step % np.array(counts)), counts
        )

    @property
    def steps(self):
        """numpy.ndarray of int: Place of every layer that is built."""
        return np.array(list(np.ndindex(*self.counts)))

    @cached_property
    def poses(self):
        """dict: The orientations to try for the block of every node."""
        return {i: self._find_poses(i, self.directions[i]) for i in self.nodes}

    def _check_time(self):
        """Stop the search if it took too long."""
        if time.monotonic() > self.deadline:
            raise PeriodicBuildError(
                "the search for an arrangement of the blocks was given up "
                f"after {self.seconds:.0f} s"
            )

    # Stage 2: orientations.

    def _find_poses(self, node, directions):
        """Return the distinct orientations of a block that serve its edges.

        ``directions`` are those of the edge ends at the node.
        """
        block = self.blocks[node]
        sites = block_sites(block)
        directions = directions / np.linalg.norm(
            directions, axis=1, keepdims=True
        )

        # Only the direction towards a neighbor counts, not the slope.
        flat = sites.directions.copy()
        flat[:, self.block_axes] = 0.0
        norms = np.linalg.norm(flat, axis=1, keepdims=True)
        if norms.min(initial=1.0) < 1e-3:
            raise PeriodicBuildError(
                f"{block.name}: a connection point is directed along the "
                "block instead of towards a neighbor"
            )
        flat = flat / norms

        found = {}
        for variant, matrix in enumerate(self._orthogonal_matrices(block)):
            if np.linalg.det(matrix) < 0 and not self.may_mirror[node]:
                continue
            cosines = flat @ matrix @ directions.T
            ends = np.argmax(cosines.round(6), axis=1)
            if len(set(ends.tolist())) < len(directions):
                continue
            misfit = np.sum((flat @ matrix - directions[ends]) ** 2)
            key = (variant // self.n_rotations, tuple(ends.tolist()))
            if key not in found or misfit < found[key][0] - 1e-6:
                found[key] = (misfit, matrix, ends)

        poses, images = [], []
        for _, matrix, ends in sorted(
            found.values(), key=lambda item: item[0].round(6)
        ):
            self._check_time()
            image = block.transformed(matrix)
            if any(image.coincides_with(other) for other in images):
                continue
            images.append(image)
            poses.append(
                _Pose(
                    matrix,
                    sites.moved(matrix),
                    tuple(
                        np.flatnonzero(ends == end).tolist()
                        for end in range(len(directions))
                    ),
                )
            )
        if not poses:
            raise PeriodicBuildError(
                f"{block.name} on node slot {node} cannot point its "
                f"{len(sites.points)} connection points per period at "
                f"{len(directions)} neighbors"
            )
        return poses

    @property
    def n_rotations(self):
        """int: Consecutive matrices that differ by a rotation of a rod."""
        return 360 // ROD_ROTATION_STEP if self.block_axes == [2] else 1

    def _orthogonal_matrices(self, block):
        """Yield all candidate rotations and reflections of a block."""
        if self.block_axes == [2]:
            # As it is, turned over, mirrored, turned over and mirrored.
            for signs in [(1, 1, 1), (1, -1, -1), (1, -1, 1), (1, 1, -1)]:
                for k in range(self.n_rotations):
                    yield np.diag(signs) @ rotation(
                        np.radians(k * ROD_ROTATION_STEP)
                    )
            return

        yield from sheet_symmetries(block.lattice)

    # Stage 3: combination.

    def search(self, crosswise=False):
        """Return the most promising combinations of poses and joints.

        Nodes are added one by one, each next to one that is already placed,
        and only the best partial combinations are kept.

        Parameters
        ----------
        crosswise : bool, optional
            Whether linkers that may turn about their bonds are laid at right
            angles to their preferred orientation.
        """
        cache = {}
        mirrored = {
            i: [np.linalg.det(pose.matrix) < 0 for pose in poses]
            for i, poses in self.poses.items()
        }

        def joints(edge, pose, other_pose):
            """Return the joints of an edge for two poses, given by index."""
            self._check_time()
            key = (edge.slot, pose, other_pose)
            if key not in cache:
                i, j = edge.nodes
                one, two = self.poses[i][pose], self.poses[j][other_pose]
                cache[key] = find_joints(
                    one.sites,
                    one.ports[edge.ends[0]],
                    two.sites,
                    two.ports[edge.ends[1]],
                    self.linkers[edge.slot],
                    self.lattice,
                    crosswise,
                    self._check_time,
                )[:MAX_JOINTS]
            return cache[key]

        states = [_State({}, {}, 0.0)]
        for node, edges in self._growth():
            grown = []
            for state, pose in itertools.product(
                states, range(len(self.poses[node]))
            ):
                poses = {**state.poses, node: pose}
                options = [
                    joints(edge, *(poses[i] for i in edge.nodes))
                    for edge in edges
                ]
                for chosen in itertools.product(*options):
                    cost = state.cost + sum(joint.cost for joint in chosen)
                    slots = (edge.slot for edge in edges)
                    grown.append(
                        _State(
                            poses,
                            state.joints
                            | dict(zip(slots, chosen, strict=True)),
                            cost,
                        )
                    )
            if not grown:
                self._raise_unpaired(edges)
            # Among equals, blocks as they are come before mirror images.
            states = ranked(
                grown,
                (lambda state: state.cost, SAME_MISFIT),
                (
                    lambda state: sum(
                        mirrored[i][pose] for i, pose in state.poses.items()
                    ),
                    0,
                ),
            )[:BEAM_WIDTH]

        starts = ranked(
            [self._close(state) for state in states],
            (lambda start: start.score, SAME_MISFIT),
        )
        # The net and the blocks have symmetries, so most combinations are
        # copies of others, which must not take the place of different ones.
        return self.distinct(starts, N_REFINED)

    def distinct(self, layouts, limit=None):
        """Return layouts without those that are copies of earlier ones.

        A copy may be mirrored as a whole. Layouts with a flat cell, which
        holds no crystal, are left out, too.
        """
        kept, crystals = [], []
        for layout in layouts:
            if len(kept) == limit:
                break
            volume = abs(np.linalg.det(layout.cell))
            box = np.prod(np.linalg.norm(layout.cell, axis=1))
            if volume <= FLAT_CELL * box:
                continue
            crystal = self._crystal(layout)
            if not any(
                abs(layout.score - other.score) < SCORE_TOLERANCE
                and abs(volume / abs(np.linalg.det(other.cell)) - 1.0)
                < VOLUME_TOLERANCE
                and crystal.is_copy_of(other_crystal)
                for other, other_crystal in zip(kept, crystals, strict=True)
            ):
                kept.append(layout)
                crystals.append(crystal)
        return kept

    def _crystal(self, layout):
        """Return all atoms of a layout, linkers included."""
        numbers, positions = [], []
        for i in self.nodes:
            atoms = self.blocks[i].atoms
            numbers.append(atoms.numbers)
            positions.append(
                atoms.positions @ layout.matrices[i] + layout.positions[i]
            )
        for slot, laid in layout.links.items():
            if (bb := self.linker_bbs[slot]) is None:
                continue
            for _, _, matrix, shift in laid:
                numbers.append(bb.atoms.numbers)
                positions.append(bb.atoms.positions @ matrix + shift)
        numbers = np.concatenate(numbers)
        real = numbers != 0
        return _Crystal(
            layout.cell, numbers[real], np.concatenate(positions)[real]
        )

    def _growth(self):
        """Yield the nodes in an order in which the net grows connected.

        Each comes with its edges to itself and to the nodes before it.
        """
        placed, queue = [], [self.nodes[0]]
        while queue:
            node = queue.pop(0)
            placed.append(node)
            yield (
                node,
                [
                    edge
                    for edge in self.edges
                    if node in edge.nodes and set(edge.nodes) <= set(placed)
                ],
            )
            for edge in self.edges:
                for one, two in (edge.nodes, edge.nodes[::-1]):
                    if one == node and two not in (*placed, *queue):
                        queue.append(two)
        if len(placed) < len(self.nodes):
            raise PeriodicBuildError(
                f"the net {self.topology.name} is not connected. If it is "
                "repeated across its layers, each of them stands for one "
                "period of the blocks, and all need the same blocks"
            )

    def _raise_unpaired(self, edges):
        """Report why no joint was found on any of some edges."""
        for edge in edges:
            i, j = edge.nodes
            counts = [
                sorted({len(pose.ports[end]) for pose in self.poses[node]})
                for node, end in zip(edge.nodes, edge.ends, strict=True)
            ]
            linker = self.linker_bbs[edge.slot]
            size = 2 * self.linkers[edge.slot].size
            if counts[0] != counts[1] or any(
                n % (size // 2) for n in counts[0] + counts[1]
            ):
                raise PeriodicBuildError(
                    f"edge slot {edge.slot} joins {self.blocks[i].name} "
                    f"(node slot {i}), which has {counts[0]} connection "
                    f"points per {self._period_text()} on this side, to "
                    f"{self.blocks[j].name} (node slot {j}) with {counts[1]}; "
                    f"a linker with {size} connection points needs equal "
                    f"multiples of {size // 2}"
                )
        names = [self.linker_bbs[edge.slot] for edge in edges]
        raise PeriodicBuildError(
            "no arrangement pairs up all connection points on the edge slots "
            f"{[edge.slot for edge in edges]} with the linkers {names}; the "
            f"distances between the connection points of {linker} do not "
            "occur in the blocks"
        )

    def _period_text(self):
        """Return the size of the common period for messages."""
        return (
            " x ".join(f"{v:.2f}" for v in np.linalg.norm(self.lattice, axis=1))
            + " angstrom"
        )

    def _close(self, state):
        """Fit positions and cell to the displacements across all edges.

        Displacements are known up to a period of the blocks. The free
        vectors of the cell absorb this on some edges; on all others, the
        period has to be chosen such that the net closes.

        Returns
        -------
        _Start
            The start of a refinement.
        """
        inverse = np.linalg.pinv(self.lattice)
        # Follow the net from node to node, without wrapping into the cell.
        positions = {self.nodes[0]: np.zeros(3)}
        cells = {self.nodes[0]: np.zeros(3, dtype=int)}
        loops = []
        remaining = list(self.edges)
        while remaining:
            for edge in list(remaining):
                i, j = edge.nodes
                joint = state.joints[edge.slot]
                if i in positions and j in positions:
                    loops.append(edge)
                elif i in positions:
                    positions[j] = positions[i] + joint.displacement
                    cells[j] = cells[i] + edge.image
                elif j in positions:
                    positions[i] = positions[j] - joint.displacement
                    cells[i] = cells[j] - edge.image
                else:
                    continue
                remaining.remove(edge)

        def crossing(edge):
            """Return the free cell vectors an edge crosses."""
            i, j = edge.nodes
            return (edge.image + cells[i] - cells[j])[self.net_axes]

        # Cell vectors follow from as many loops as there are vectors.
        best = min(
            (
                chosen
                for chosen in itertools.combinations(loops, len(self.net_axes))
                if _volume([crossing(edge) for edge in chosen]) > 0
            ),
            key=lambda chosen: _volume([crossing(edge) for edge in chosen]),
        )
        vectors = np.linalg.solve(
            np.array([crossing(edge) for edge in best], dtype=float),
            np.array(
                [
                    state.joints[edge.slot].displacement
                    - positions[edge.nodes[1]]
                    + positions[edge.nodes[0]]
                    for edge in best
                ]
            ),
        )

        links, rows, displacements = {}, [], []
        n_free = len(self.nodes) - 1
        for edge in self.edges:
            i, j = edge.nodes
            joint = state.joints[edge.slot]
            actual = positions[j] + crossing(edge) @ vectors - positions[i]
            shift = nearest((joint.displacement - actual) @ inverse)
            links[edge.slot] = [link.moved(shift) for link in joint.links]
            displacements.append(joint.displacement - shift @ self.lattice)
            row = np.zeros(n_free + len(self.net_axes))
            for node, sign in ((i, -1.0), (j, 1.0)):
                if node != self.nodes[0]:
                    row[self.nodes.index(node) - 1] += sign
            row[n_free:] = edge.image[self.net_axes]
            rows.append(row)
        rows, displacements = np.array(rows), np.array(displacements)
        solution = np.linalg.lstsq(rows, displacements, rcond=None)[0]
        misfit = np.sum((rows @ solution - displacements) ** 2)
        layout = self._lay(
            state.poses,
            np.zeros(len(self.nodes)),
            np.vstack([np.zeros(3), solution[:n_free]]),
            self._cell(solution[n_free:]),
            links,
        )
        return _Start(**layout, score=state.cost + misfit, poses=state.poses)

    def _lay(self, poses, angles, positions, cell, links):
        """Place all blocks, and linkers between them.

        Parameters
        ----------
        poses : dict
            Index of the pose of every node.
        angles, positions : sequence
            Further turn (radians, for rods) and position of every node.
        cell : numpy.ndarray of shape (3, 3)
            The unit cell.
        links : dict
            The links of every edge slot.

        Returns
        -------
        dict
            Fields of a :class:`_Layout` except for the score.
        """
        turns = dict(zip(self.nodes, map(rotation, angles), strict=True))
        positions = dict(zip(self.nodes, positions, strict=True))
        poses = {i: self.poses[i][poses[i]] for i in self.nodes}
        placed = {
            i: pose.sites.moved(turns[i], positions[i])
            for i, pose in poses.items()
        }
        laid = {}
        for edge in self.edges:
            i, j = edge.nodes
            linker = self.linkers[edge.slot]
            far = placed[j].moved(np.eye(3), edge.image @ cell)
            laid[edge.slot] = []
            for link in links[edge.slot]:
                targets = joined(link, placed[i], far, self.lattice)
                laid[edge.slot].append(
                    (link, targets, *linker.placed(link, targets))
                )
        return {
            "cell": cell,
            "matrices": {i: p.matrix @ turns[i] for i, p in poses.items()},
            "positions": positions,
            "links": laid,
        }

    def _solution(self, **layout):
        """Return a layout with its misfit."""
        misfit, twist = 0.0, 0.0
        for slot, laid in layout["links"].items():
            linker = self.linkers[slot]
            for link, targets, matrix, shift in laid:
                own = linker.sites.ordered(link.order).moved(matrix, shift)
                misfit += float(joint_misfit(own, targets))
                twist += float(np.sum(twist_mismatches(linker, own, targets)))
        return _Solution(
            **layout, score=misfit + TWIST_WEIGHT * twist, misfit=misfit
        )

    def _cell(self, free):
        """Return the unit cell with the given free vectors."""
        cell = np.zeros((3, 3))
        cell[self.net_axes] = free
        cell[self.block_axes] = self.lattice
        return cell

    # Stage 4: refinement.

    def refine(self, start):
        """Move the blocks and change the cell until the joints fit best."""
        self._check_time()
        poses = start.poses
        positions = np.array([start.positions[i] for i in self.nodes])
        refinement = _Refinement(
            *self._rows(start),
            vectors=start.cell[self.net_axes],
            shifts=positions[1:],
            turns=self.block_axes == [2],
        )
        free, shifts, angles, matrices = refinement.solve()

        # A cell vector may be exchanged for one that is a period further.
        periods = nearest(free @ np.linalg.pinv(self.lattice))
        free = free - periods @ self.lattice
        links, matrices = {}, iter(matrices)
        for edge in self.edges:
            shift = edge.image[self.net_axes] @ periods
            links[edge.slot] = [
                replace(link.moved(shift), matrix=next(matrices))
                for link, *_ in start.links[edge.slot]
            ]

        return self._solution(
            **self._lay(poses, angles, shifts, self._cell(free), links)
        )

    # Repeating.

    @cached_property
    def folding(self):
        """Folding or None: How the net repeats within its cell, if it does."""
        return fold(self.task, self.net_axes)

    def _folded(self):
        """Return the same task in the smallest cell of the net.

        Slots keep their numbers, but only the first copy of each is left.
        """
        folding = self.folding
        small = copy.copy(self)
        for name in ("folding", "poses", "_turnable"):
            small.__dict__.pop(name, None)
        small.folding = None
        small.nodes = [i for i in self.nodes if folding.originals[i] == i]
        edges = []
        for edge in self.edges:
            if folding.originals[edge.slot] != edge.slot:
                continue
            i, j = edge.nodes
            image = np.zeros(3, dtype=int)
            image[self.net_axes] = (
                edge.image[self.net_axes] @ folding.vectors
                + folding.cells[j]
                - folding.cells[i]
            )
            first, _ = edge.ends
            ends = [folding.originals[k] for k in edge.nodes]
            edges.append((edge.slot, *ends, image, self.directions[i][first]))
        small.edges, small.directions = _with_directions(edges, self.net_axes)
        slots = [edge.slot for edge in small.edges]
        small.linkers = {e: self.linkers[e] for e in slots}
        small.linker_bbs = {e: self.linker_bbs[e] for e in slots}
        return small

    def _unfolded(self, solution):
        """Repeat an arrangement of the smallest cell over the whole net."""
        folding, axes = self.folding, self.net_axes
        free = folding.vectors @ solution.cell[axes]
        # A cell vector may be exchanged for one that is a period further.
        periods = nearest(free @ np.linalg.pinv(self.lattice))
        cell = self._cell(free - periods @ self.lattice)
        shifts = {
            i: cell @ solution.cell[axes] for i, cell in folding.cells.items()
        }
        matrices, positions = {}, {}
        for i in self.nodes:
            original = folding.originals[i]
            matrices[i] = solution.matrices[original]
            positions[i] = solution.positions[original] + shifts[i]
        links = {}
        for edge in self.edges:
            shift = shifts[edge.nodes[0]]
            further = edge.image[axes] @ periods
            links[edge.slot] = [
                (
                    link.moved(further),
                    targets.moved(np.eye(3), shift),
                    matrix,
                    place + shift,
                )
                for link, targets, matrix, place in solution.links[
                    folding.originals[edge.slot]
                ]
            ]
        return self._solution(
            cell=cell, matrices=matrices, positions=positions, links=links
        )

    def _rows(self, start):
        """List what has to match at the joints, for the refinement.

        A straight linker may turn about its axis to be coplanar with its
        neighbors, so the normals of the planes count as directions that have
        to match, too. They point to the side that is closer at the start.

        Returns
        -------
        points, directions : _Rows
        matrices : numpy.ndarray of shape (n_links, 3, 3)
            The rotations of the linkers at the start.
        """
        sites = [self.poses[i][start.poses[i]].sites for i in self.nodes]
        points, directions, matrices = [], [], []
        for edge in self.edges:
            i, j = (self.nodes.index(node) for node in edge.nodes)
            linker = self.linkers[edge.slot]
            q = linker.size
            # Two unit normals are as far apart as their angle, and the
            # mismatch 1 - cos(2 * angle) is twice its square.
            weight = linker.is_straight * (2 * TWIST_WEIGHT) ** 0.5
            for link, _, matrix, _ in start.links[edge.slot]:
                targets = joined(link, sites[i], sites[j], self.lattice)
                own = linker.sites.ordered(link.order)
                cosines = np.sum(own.normals @ matrix * targets.normals, axis=1)
                for k in range(2 * q):
                    place = (
                        len(matrices),
                        i if k < q else j,
                        (k >= q) * edge.image[self.net_axes],
                    )
                    points.append((*place, targets.points[k], own.points[k]))
                    directions.append(
                        (
                            *place,
                            -BEND_LENGTH * targets.directions[k],
                            BEND_LENGTH * own.directions[k],
                        )
                    )
                    if weight and own.normals[k].any():
                        # At right angles, neither side is closer.
                        side = -weight if cosines[k] < -1e-6 else weight
                        directions.append(
                            (
                                *place,
                                side * targets.normals[k],
                                weight * own.normals[k],
                            )
                        )
                matrices.append(matrix)
        return (
            _Rows(*map(np.array, zip(*points, strict=True))),
            _Rows(*map(np.array, zip(*directions, strict=True))),
            np.array(matrices),
        )

    # Stage 5: the framework.

    def arrangements(self, every=True):
        """Return the arrangements without and with overlapping atoms.

        Parameters
        ----------
        every : bool, optional
            Whether to look for arrangements that repeat less often than the
            net does although one that repeats as often has room.

        Returns
        -------
        free, overlapping : list of _Solution
            The best comes first.

        Raises
        ------
        PeriodicBuildError
            If the blocks do not fit together in any arrangement.
        """
        if self.folding is None:
            return self._own_arrangements()
        free, overlapping = [], []
        try:
            free, overlapping = (
                [self._unfolded(solution) for solution in found]
                for found in self._folded()._own_arrangements()
            )
        except PeriodicBuildError:
            self._check_time()
        if free and not every:
            return free, overlapping
        try:
            others = self._own_arrangements()
        except PeriodicBuildError:
            self._check_time()
            if not free and not overlapping:
                raise
            others = [], []
        return (
            self.distinct(free + others[0]),
            self.distinct(overlapping + others[1]),
        )

    def _own_arrangements(self):
        """Do the work of :meth:`arrangements` in the cell as it is."""
        starts = self.search()
        if any(linker.has_offset for linker in self.linkers.values()):
            # What prefers to be coplanar may have no room there.
            starts += self.search(crosswise=True)
        solutions = self.distinct(
            ranked(
                [self.refine(start) for start in starts],
                (lambda solution: solution.score, SAME_MISFIT),
            )
        )
        if not solutions:
            raise PeriodicBuildError(
                f"the blocks do not fit together on {self.topology.name}: "
                f"the unit cell would be flat"
            )
        possible = [s for s in solutions if _is_joined(self._measure(s))]
        if not possible:
            self._refuse(solutions[0])

        free, tight = [], []
        for solution in possible:
            turned = self._without_overlap(solution)
            if self._contact(turned) < CLASH_FRACTION:
                tight.append((solution, turned))
            else:
                free.append(turned)
        bent, overlapping = self._make_room(tight, vital=not free)
        return self._ordered(free, bent), overlapping

    def _ordered(self, free, bent):
        """Rank all arrangements without overlap.

        Those without gaps and bends come first. Among the others, twists
        count as well. Bending joints on purpose has to pay: it often trades
        bends for twists, so such an arrangement comes after all others whose
        joints fit as well or whose score is as good.

        Parameters
        ----------
        free, bent : list of _Solution
            Arrangements that have room as they are, and those whose joints
            were bent to make room.
        """
        order = self._ranked(
            free,
            (lambda solution: solution.misfit > SCORE_TOLERANCE, 0),
            (lambda solution: solution.score, SCORE_TOLERANCE),
        )
        for option in self._ranked(
            bent,
            (lambda solution: solution.misfit, SCORE_TOLERANCE),
            (lambda solution: solution.score, SCORE_TOLERANCE),
        ):
            as_good = [
                other.misfit <= option.misfit + SCORE_TOLERANCE
                or other.score <= option.score + SCORE_TOLERANCE
                for other in order
            ]
            last = max(np.flatnonzero(as_good), default=-1)
            order.insert(last + 1, option)
        return order

    def _ranked(self, solutions, *criteria):
        """Sort arrangements as :func:`ranked` does, equal ones by their room.

        Any of them would do if that is equal, too, but not a different one
        each time, so the densest comes first.
        """
        return ranked(
            solutions,
            *criteria,
            (lambda solution: -self._contact(solution), SAME_CONTACT),
            (lambda solution: abs(np.linalg.det(solution.cell)), 1e-2),
        )

    def _make_room(self, tight, vital):
        """Bend the joints of arrangements that overlap otherwise.

        Parameters
        ----------
        tight : list of tuple of _Solution
            Every arrangement before and after turning its straight linkers.
        vital : bool
            Whether all arrangements overlap. Bent joints must then be a gain
            over the best of them, which may overlap by next to nothing.

        Returns
        -------
        bent, overlapping : list of _Solution
            Those that are free of overlap now, and the others as they were.
        """
        overlapping = self._ranked(
            [turned for _, turned in tight], (self._strain, SCORE_TOLERANCE)
        )
        limit = self._strain(overlapping[0]) if vital else np.inf
        bent = []
        for solution, turned in tight:
            found = self._bent_to_fit(solution)
            if found is not None and self._strain(found) < limit:
                bent.append(found)
                overlapping = [s for s in overlapping if s is not turned]
        return bent, overlapping

    def framework(self, solution, wrap, stand_ins):
        """Turn a refined arrangement into a framework.

        ``stand_ins`` maps slots to the blocks that take the place of those
        which were arranged.
        """
        whole = copy.copy(self)
        whole.counts = self.periods
        located = whole._locate(solution, stand_ins)
        junctions = whole._measure(solution, located)
        merged = whole._fuse(solution, located)
        twists = [j.twist for j in junctions if not np.isnan(j.twist)]
        gaps = defaultdict(list)
        for junction in junctions:
            gaps[junction.edge].append(junction.gap)
        rmsds = [np.sqrt(np.mean(np.square(g))) for g in gaps.values()]
        info = {
            "topology": whole._final_net(solution),
            "located_bbs": located,
            "junctions": junctions,
            "max_gap": max((j.gap for j in junctions), default=0.0),
            "max_bend": max((j.bend for j in junctions), default=0.0),
            "max_twist": max(twists) if twists else np.nan,
            "min_contact": self._closest(merged),
            "mirrored": whole._mirrored(solution),
            "strains": {
                self.slots[i, k]: self.strains[i]
                for i in self.nodes
                for k in range(len(whole.steps))
            },
            "relax_obj": solution.misfit * len(whole.steps),
            "max_rmsd": max(rmsds, default=0.0),
            "mean_rmsd": float(np.mean(rmsds or [0.0])),
        }
        return Framework(
            merged.atoms, merged.bonds, merged.bond_types, info, wrap=wrap
        )

    def _mirrored(self, solution):
        """Return the nodes with a block that differs from the original."""
        return tuple(
            sorted(
                self.slots[i, k]
                for i in self.nodes
                if np.linalg.det(solution.matrices[i]) < 0
                and self.blocks[i].is_chiral
                for k in range(len(self.steps))
            )
        )

    def _without_overlap(self, solution):
        """Turn straight linkers about their axes where atoms overlap.

        All turn by the same angle, so that rotations and inversions of the
        crystal survive. It is the smallest that makes enough room, because
        planar groups prefer to be coplanar, or else the one that makes most.
        """
        turning = [
            slot for slot in self._turnable if self.linkers[slot].is_straight
        ]
        best, most_room = solution, self._contact(solution)
        if not turning or most_room >= CLASH_FRACTION:
            return best
        for step in range(TURN_STEP, 90 + TURN_STEP, TURN_STEP):
            roomy = []
            for angle in (step, -step):
                turned = self._turned(solution, turning, angle)
                # The ends of a linker are not exactly in line, so a turn may
                # bend its bonds.
                if not _is_joined(self._measure(turned)):
                    continue
                room = self._contact(turned)
                if room >= CLASH_FRACTION:
                    roomy.append(turned)
                elif room > most_room + 1e-6:
                    best, most_room = turned, room
            if roomy:
                return self._ranked(
                    roomy, (lambda option: option.score, SAME_MISFIT)
                )[0]
        return best

    def _bent_to_fit(self, solution):
        """Turn all linkers, bent ones too, until no atoms overlap.

        A turn about the line between the ends of a bent linker bends its
        joints, so the one with the smallest misfit is chosen.

        Returns
        -------
        _Solution or None
            None if no turn makes enough room before the joints break. Then
            nothing is gained by bending them.
        """
        if all(self.linkers[slot].is_straight for slot in self._turnable):
            return None
        for angles in (
            range(-180, 180, BENT_TURN_STEP),
            range(1 - BENT_TURN_STEP, BENT_TURN_STEP),
        ):
            turned = [
                self._turned(solution, self._turnable, angle)
                for angle in angles
            ]
            roomy = []
            for option in ranked(turned, (lambda s: s.misfit, SAME_MISFIT)):
                if roomy and option.misfit > roomy[0].misfit + SAME_MISFIT:
                    break
                if (
                    _is_joined(self._measure(option))
                    and self._contact(option) >= CLASH_FRACTION
                ):
                    roomy.append(option)
            if not roomy:
                return None
            solution = self._ranked(
                roomy, (lambda option: option.misfit, SAME_MISFIT)
            )[0]
        return solution

    def _strain(self, solution):
        """Return the misfit and overlap on the scale of the finite builder."""
        return STRETCH_WEIGHT * solution.misfit + CLASH_WEIGHT * self._overlap(
            solution
        )

    def _overlap(self, solution):
        """Return how much atoms overlap, 0 if the closest have room."""
        merged = self._fuse(solution, self._locate(solution))
        if not has_room(len(merged.atoms), merged.atoms.cell.array):
            return np.inf
        depths = 1.0 - self._contacts(merged, CLASH_FRACTION) / CLASH_FRACTION
        # Every pair is listed in both directions.
        return 0.5 * float(np.sum(depths**2))

    def _contact(self, solution):
        """Return the closest contact, see :meth:`_closest`."""
        self._check_time()
        return self._closest(self._fuse(solution, self._locate(solution)))

    def _closest(self, merged):
        """Return the closest contact between blocks, 1 at most.

        It is 0 if the cell is far too small for the atoms.
        """
        if not has_room(len(merged.atoms), merged.atoms.cell.array):
            return 0.0
        return float(np.min(self._contacts(merged, 1.0), initial=1.0))

    def _contacts(self, merged, limit):
        """Return how close the atoms of different blocks come.

        Blocks are rigid, so what is close inside one of them says nothing
        about the arrangement: it may be a pair of acids with hydrogen bonds.
        A rod or sheet is one block however far it goes on, but not the same
        as its images next to it. Atoms at most two bonds apart are left out,
        too.

        Returns
        -------
        numpy.ndarray
            The distance of every pair relative to the sum of the van der
            Waals radii if it is below ``limit``, in both directions.
        """
        radii = clash_radii(merged.atoms.numbers) / CLASH_FRACTION
        first, second, distances, cells = ase.neighborlist.neighbor_list(
            "ijdS", merged.atoms, limit * radii
        )
        owners = merged.owners
        beyond = cells != 0
        beyond[np.ix_(merged.is_endless[first], self.block_axes)] = False
        near = merged.near
        chosen = [
            k
            for k in np.flatnonzero(
                (owners[first] != owners[second]) | beyond.any(axis=1)
            )
            if (first[k], second[k], *cells[k]) not in near
        ]
        sums = radii[first[chosen]] + radii[second[chosen]]
        return distances[chosen] / sums

    @cached_property
    def _turnable(self):
        """list of int: Edge slots of linkers with one point at each end.

        Others cannot turn about a line through their connection points.
        """
        return [
            slot
            for slot, linker in self.linkers.items()
            if linker.sites is not NO_LINKER and linker.size == 1
        ]

    def _turned(self, solution, slots, angle):
        """Return a solution with the linkers of some edges turned.

        Around every node, all turn in the same sense if the net can be
        divided into two kinds of nodes that are neighbors of each other only.
        The angle is in degrees.
        """
        kinds = {}
        for node, edges in self._growth():
            others = [i for edge in edges for i in edge.nodes if i != node]
            kinds[node] = 1 - kinds[others[0]] if others else 0

        links = dict(solution.links)
        for edge in self.edges:
            if edge.slot not in slots:
                continue
            linker = self.linkers[edge.slot]
            i, j = edge.nodes
            signed = np.radians(-angle if kinds[i] > kinds[j] else angle)
            links[edge.slot] = [
                (
                    link,
                    targets,
                    *linker.turned(link.order, matrix, shift, signed),
                )
                for link, targets, matrix, shift in links[edge.slot]
            ]
        return self._solution(
            cell=solution.cell,
            matrices=solution.matrices,
            positions=solution.positions,
            links=links,
        )

    def _locate(self, solution, stand_ins=None):
        """Return the placed block, or tuple of linkers, for every slot.

        Parameters
        ----------
        solution : _Solution
            The arrangement of one layer.
        stand_ins : dict, optional
            Blocks by slot to put in the place of those that were arranged.
        """
        located = [None] * self.topology.n_slots
        shifts = self.steps @ self.lattice
        for i in self.nodes:
            slots = [self.slots[i, k] for k in range(len(shifts))]
            missing = [slot for slot in slots if slot in (stand_ins or {})]
            if missing and missing != slots:
                raise PeriodicBuildError(
                    f"{self.blocks[i].name} goes through the node slots "
                    f"{slots}, so it cannot be missing on {missing} only"
                )
            for slot, shift in zip(slots, shifts, strict=True):
                place = solution.matrices[i], solution.positions[i] + shift
                located[slot] = self.blocks[i].transformed(*place)
                if missing:
                    block = stand_ins[slot]
                    repeats = np.rint(
                        np.linalg.norm(self.lattice, axis=1)
                        / np.linalg.norm(block.lattice, axis=1)
                    )
                    block = block.fitted(
                        repeats.astype(int).tolist(), self.lattice
                    ).transformed(*place)
                    block.replaces, located[slot] = located[slot], block

        for edge in self.edges:
            if (bb := self.linker_bbs[edge.slot]) is None:
                continue
            for k, step in enumerate(shifts):
                slot = self.slots[edge.slot, k]
                copies = []
                for link, _, matrix, shift in solution.links[edge.slot]:
                    placed = bb.copy()
                    placed.atoms.set_positions(
                        bb.atoms.positions @ matrix + shift + step
                    )
                    copies.append(placed)
                    if slot not in (stand_ins or {}):
                        continue
                    block = self._suited(stand_ins[slot], edge, link, located)
                    copies[-1] = block.copy()
                    copies[-1].atoms.set_positions(
                        block.atoms.positions @ matrix + shift + step
                    )
                    copies[-1].replaces = placed
                located[slot] = tuple(copies)
        return located

    def _suited(self, block, edge, link, located):
        """Return what is left of a missing linker, with its caps in place.

        They belong where a neighbor is left. Which end of the linker that is
        shows only when it is arranged.
        """
        q = self.linkers[edge.slot].size
        points = link.first + link.second
        closed = [
            link.order[k]
            for k in range(2 * q)
            if points[k] not in located[edge.nodes[k // q]].open_ends
        ]
        if (
            block.cap is None
            or len(closed) == 2 * q
            or len(closed) + len(block.open_ends) != 2 * q
        ):
            return block
        return cap_ends(block.replaces, block.cap, closed)

    def _layers_of(self, block, atoms, places):
        """Return the layers in which some atoms of a rod or sheet lie.

        Parameters
        ----------
        block : PeriodicBlock
            The placed block in the first layer.
        atoms : numpy.ndarray of int, shape (n,)
            Indices of its atoms.
        places : numpy.ndarray of shape (n, 3)
            Where they are, up to whole periods from there.
        """
        apart = places - block.atoms.positions[atoms]
        steps = np.rint(apart @ np.linalg.pinv(self.lattice)).astype(int)
        return self._layer(steps, self.counts)

    def _ends(self, edge, n, step, solution, located):
        """Return the atoms that one linker is to be bonded to.

        Parameters
        ----------
        edge : _Edge
            The edge.
        n : int
            Which of its linkers in one layer.
        step : int
            The layer.

        Returns
        -------
        own : tuple of numpy.ndarray
            For every connection point, in the order of the link, its atom in
            the linker, -1 at open ends, and where this atom is.
        others : tuple of numpy.ndarray
            The same for the blocks at the nodes, and the layers in which
            their atoms lie in between.
        """
        link, targets, matrix, shift = solution.links[edge.slot][n]
        linker = self.linkers[edge.slot]
        points = link.first + link.second
        shift_of_layer = self.steps[step] @ self.lattice
        anchors, places = targets.anchors.copy(), targets.anchor_points
        layers = np.zeros(len(points), dtype=int)
        for end, node in enumerate(edge.nodes):
            block = located[node]
            mine = np.arange(len(points)) // linker.size == end
            if block.replaces is not None:
                mine_points = np.array(points)[mine]
                atoms, vectors = block.find_anchors()
                anchors[mine] = atoms[mine_points]
                places[mine] = targets.points[mine] + vectors[mine_points]
            # The second block may be the one of a cell further on, and the
            # cell vectors need not be level.
            image = end * edge.image @ solution.cell
            layers[mine] = self._layers_of(
                block, anchors[mine], places[mine] + shift_of_layer - image
            )
        places = places + shift_of_layer
        if (blocks := located[self.slots[edge.slot, step]]) is None:
            return (anchors[::-1], places[::-1]), (anchors, layers, places)
        if blocks[n].replaces is None:
            own = linker.sites.ordered(link.order).moved(matrix, shift)
            own_places = own.anchor_points + shift_of_layer
            return (own.anchors, own_places), (anchors, layers, places)
        own = blocks[n].anchors[list(link.order)]
        own_places = blocks[n].atoms.positions[own]
        return (own, own_places), (anchors, layers, places)

    def _measure(self, solution, located=None):
        """Return a junction for each side of every new bond.

        With the placed blocks, those at open ends are left out.
        """
        junctions = []
        for edge in self.edges:
            linker = self.linkers[edge.slot]
            measured = []
            for link, targets, matrix, shift in solution.links[edge.slot]:
                own = linker.sites.ordered(link.order).moved(matrix, shift)
                points, directions = own.points, own.directions
                if self.linker_bbs[edge.slot] is None:
                    # Each block faces the other one.
                    points = targets.points[::-1]
                    directions = targets.directions[::-1]
                gaps = np.linalg.norm(points - targets.points, axis=1)
                misses = np.linalg.norm(directions + targets.directions, axis=1)
                bends = np.degrees(2 * np.arcsin(np.clip(misses / 2, 0, 1)))
                measured.append(
                    (gaps, bends, _twist_angles(linker, own, targets))
                )
            for step, n in itertools.product(
                range(len(self.steps)), range(len(measured))
            ):
                junctions += self._junctions(
                    edge, n, step, solution, located, measured[n]
                )
        return junctions

    def _junctions(self, edge, n, step, solution, located, measured):
        """Return the junctions of one linker, given how well they fit."""
        link, targets, _, _ = solution.links[edge.slot][n]
        q = self.linkers[edge.slot].size
        is_bond = np.ones(2 * q, dtype=bool)
        if located is not None:
            (own, _), (others, _, _) = self._ends(
                edge, n, step, solution, located
            )
            is_bond = (own >= 0) & (others >= 0)
        points = link.first + link.second
        junctions = []
        for k in np.flatnonzero(is_bond).tolist():
            node, layer = edge.nodes[k // q], 0
            block = self.blocks[node] if located is None else located[node]
            atom = int(block.connection_point_indices[points[k]])
            if located is not None:
                place = targets.points[k] + self.steps[step] @ self.lattice
                place = place - (k // q) * edge.image @ solution.cell
                [layer] = self._layers_of(block, [atom], [place])
            gap, bend, twist = (float(values[k]) for values in measured)
            junctions.append(
                Junction(
                    edge=self.slots[edge.slot, step],
                    node=self.slots[node, int(layer)],
                    connection_point=atom,
                    gap=gap,
                    bend=bend,
                    twist=twist,
                )
            )
        return junctions

    def _refuse(self, solution):
        """Report the joint that is farthest from being a bond."""
        worst = max(
            self._measure(solution),
            key=lambda j: max(j.gap / MAX_GAP, j.bend / MAX_BEND),
        )
        linker = self.linker_bbs[worst.edge]
        raise PeriodicBuildError(
            f"the blocks do not fit together on {self.topology.name}: at "
            f"best, connection point {worst.connection_point} of "
            f"{self.blocks[worst.node].name} (node slot {worst.node}) is "
            f"{worst.gap:.2f} angstrom away from its partner and bent by "
            f"{worst.bend:.0f} degrees on edge slot {worst.edge} "
            f"({'no linker' if linker is None else linker.name}); the "
            f"limits are {MAX_GAP} angstrom and {MAX_BEND:.0f} degrees"
        )

    def _full_cell(self, solution):
        """Return the unit cell with all layers that are built."""
        cell = solution.cell.copy()
        cell[self.block_axes] *= np.array(self.counts)[:, np.newaxis]
        return cell

    def _fuse(self, solution, located):
        """Merge all blocks, replacing connection points by bonds."""
        layers = range(len(self.steps))
        pieces, offsets, total = [], {}, 0
        for i in self.nodes:
            offsets[i] = []
            for k in layers:
                pieces.append(located[self.slots[i, k]])
                offsets[i].append(total)
                total += pieces[-1].n_atoms
            offsets[i] = np.array(offsets[i])

        fused, reaches = [], []
        for edge in self.edges:
            q = self.linkers[edge.slot].size
            for k, n in itertools.product(
                layers, range(len(solution.links[edge.slot]))
            ):
                placed = located[self.slots[edge.slot, k]]
                (own, places), (others, their_layers, starts) = self._ends(
                    edge, n, k, solution, located
                )
                is_bond = (own >= 0) & (others >= 0)
                others = others + [
                    offsets[edge.nodes[c // q]][layer]
                    for c, layer in enumerate(their_layers)
                ]
                if placed is None:
                    # Both ends stand for the same bond.
                    is_bond[1:] = False
                    own = others[::-1]
                else:
                    own = own + total
                    pieces.append(placed[n])
                    total += placed[n].n_atoms
                fused.append(np.column_stack([others, own])[is_bond])
                reaches.append((places - starts)[is_bond])

        atoms = ase.Atoms(cell=self._full_cell(solution), pbc=True)
        bonds, vectors, bond_types = [], [], []
        rods = [i for i in self.nodes for _ in layers]
        for number, piece in enumerate(pieces):
            if isinstance(piece, PeriodicBlock):
                own, types = piece.bonds, piece.bond_types
                vectors.append(piece.bond_vectors)
                first, second = own.T
                rod = rods[number]
                # The second atom may lie in the next period.
                further = self._layers_of(
                    located[rod],
                    second,
                    piece.atoms.positions[first] + piece.bond_vectors,
                )
                bonds.append(
                    np.column_stack(
                        [first + len(atoms), second + offsets[rod][further]]
                    )
                )
            else:
                own, types = distinct_bonds(piece)
                first, second = piece.atoms.positions[own.T]
                vectors.append(second - first)
                bonds.append(own + len(atoms))
            bond_types += types
            part = piece.atoms.copy()
            part.info = {}
            atoms += part
        bond_types += ["S"] * sum(map(len, fused))
        bonds = np.vstack([*bonds, *fused])
        vectors = np.vstack([*vectors, *reaches])

        # Every connection point has one bond, which the fused bonds replace.
        real = np.flatnonzero(atoms.numbers != 0)
        renumbered = np.full(len(atoms), -1)
        renumbered[real] = np.arange(len(real))
        bonds = renumbered[bonds]
        kept = (bonds >= 0).all(axis=1)
        owners = number_parts(pieces)
        is_endless = np.zeros(len(atoms), dtype=bool)
        for i, starts in offsets.items():
            if located[i].replaces is None:
                # All periods of a rod or sheet are one part.
                end = starts[0] + len(starts) * located[i].n_atoms
                is_endless[starts[0] : end] = True
                owners[starts[0] : end] = owners[starts[0]]
        return _Merged(
            atoms=atoms[real],
            bonds=bonds[kept],
            vectors=vectors[kept],
            bond_types=[t for t, k in zip(bond_types, kept, strict=True) if k],
            owners=owners[real],
            is_endless=is_endless[real],
        )

    def _final_net(self, solution):
        """Return a copy of the net with its nodes on the blocks."""
        net = self.topology.copy()
        positions = net.atoms.positions.copy()
        records = [[] for _ in range(net.n_slots)]
        for k, shift in enumerate(self.steps @ self.lattice):
            for i, position in solution.positions.items():
                positions[self.slots[i, k]] = position + shift
            for edge in self.edges:
                e = self.slots[edge.slot, k]
                i, j = (self.slots[node, k] for node in edge.nodes)
                half = (
                    positions[j] + edge.image @ solution.cell - positions[i]
                ) / 2
                positions[e] = positions[i] + half
                records[e] = [(i, -half), (j, half)]
                records[i].append((e, half))
                records[j].append((e, -half))
        net.atoms.set_cell(self._full_cell(solution))
        net.atoms.set_positions(positions)
        net.neighbor_list.set_data(records)
        return net


@dataclass(frozen=True)
class _Rows:
    """Vectors of linkers that have to match vectors of the blocks.

    Attributes
    ----------
    links, nodes : numpy.ndarray of int, shape (n,)
        The linker and the block that each pair belongs to.
    images : numpy.ndarray of int, shape (n, n_free)
        Cell the block lies in, along the free cell vectors.
    targets, own : numpy.ndarray of shape (n, 3)
        Vectors of the block and of the linker, each in its own frame.
    """

    links: np.ndarray
    nodes: np.ndarray
    images: np.ndarray
    targets: np.ndarray
    own: np.ndarray


class _Refinement:
    """Least squares fit of blocks, linkers and cell to each other.

    The variables are the free cell vectors, the positions of all blocks but
    the first, the angles by which these turn about the rod axis, and one
    rotation vector for every linker. A linker could be superposed on its
    connection points instead. But where these lie in one line, many rotations
    fit equally well, and the misfit has a kink from which rounding errors
    choose the way down.

    Parameters
    ----------
    points, directions : _Rows
        Connection points, for which only differences within a linker count
        because it is free to move, and directions multiplied by their weights.
    matrices : numpy.ndarray of shape (n_links, 3, 3)
        Rotations of the linkers at the start.
    vectors, shifts : numpy.ndarray of shape (n, 3)
        Free cell vectors and positions of the blocks at the start.
    turns : bool
        Whether the blocks may turn.
    """

    def __init__(self, points, directions, matrices, *, vectors, shifts, turns):
        """Prepare the arrays that do not change."""
        self.points, self.directions = points, directions
        self.matrices = matrices
        self.turns = turns
        n = len(shifts)
        sizes = [3 * len(vectors), 3 * n, n * turns, 3 * len(matrices)]
        self.splits = np.cumsum(sizes)
        self.initial = np.zeros(self.splits[-1])
        self.initial[: self.splits[1]] = np.concatenate([vectors, shifts]).flat
        # Takes the mean over each linker off.
        same = points.links[:, np.newaxis] == points.links
        self.centering = np.eye(len(same)) - same / same.sum(axis=1)

    def solve(self):
        """Return the best cell vectors, positions, angles and rotations."""
        result = scipy.optimize.least_squares(
            self._residuals,
            self.initial,
            jac=self._jacobian,
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
            max_nfev=MAX_STEPS,
        )
        vectors, shifts, angles, turns = self._unpack(result.x)
        return vectors, shifts, angles, self.matrices @ _rotations(turns)

    def _unpack(self, x):
        """Return the variables, including the block that is kept in place."""
        vectors, shifts, angles, turns = np.split(x, self.splits[:-1])
        return (
            vectors.reshape(-1, 3),
            np.vstack([np.zeros(3), shifts.reshape(-1, 3)]),
            np.concatenate([[0.0], angles])
            if self.turns
            else np.zeros(1 + len(shifts) // 3),
            turns.reshape(-1, 3),
        )

    def _moved(self, rows, angles, turns):
        """Return the vectors of blocks and linkers after their rotations."""
        cos, sin = np.cos(angles)[rows.nodes], np.sin(angles)[rows.nodes]
        x, y, z = rows.targets.T
        matrices = self.matrices @ _rotations(turns)
        return (
            np.column_stack([x * cos - y * sin, x * sin + y * cos, z]),
            np.einsum("nx,nxy->ny", rows.own, matrices[rows.links]),
        )

    def _residuals(self, x):
        """Return gaps, bends and the distance from the start."""
        vectors, shifts, angles, turns = self._unpack(x)
        rows = self.points
        targets, own = self._moved(rows, angles, turns)
        gaps = own - targets - shifts[rows.nodes] - rows.images @ vectors
        targets, own = self._moved(self.directions, angles, turns)
        return np.concatenate(
            [
                (self.centering @ gaps).ravel(),
                (own - targets).ravel(),
                START_WEIGHT * (x - self.initial),
            ]
        )

    def _jacobian(self, x):
        """Return the derivatives of all residuals."""
        _, _, angles, turns = self._unpack(x)
        axes = _rotation_axes(turns)
        blocks = []
        for rows in (self.points, self.directions):
            targets, own = self._moved(rows, angles, turns)
            n = np.arange(len(rows.links))
            derivative = np.zeros((len(n), 3, len(x)))
            moves = rows.nodes > 0
            if self.turns:
                at = self.splits[1] + rows.nodes[moves] - 1
                derivative[n[moves], :, at] = -np.cross(
                    [0.0, 0.0, 1.0], targets[moves]
                )
            for k in range(3):
                at = self.splits[2] + 3 * rows.links + k
                derivative[n, :, at] = np.cross(axes[rows.links, k], own)
                if rows is self.directions:
                    continue
                at = self.splits[0] + 3 * (rows.nodes[moves] - 1) + k
                derivative[n[moves], k, at] = -1.0
                for c in range(rows.images.shape[1]):
                    derivative[:, k, 3 * c + k] = -rows.images[:, c]
            if rows is self.points:
                derivative = np.tensordot(self.centering, derivative, axes=1)
            blocks.append(derivative.reshape(-1, len(x)))
        return np.vstack([*blocks, START_WEIGHT * np.eye(len(x))])


def _rotations(vectors):
    """Return the matrices, for row vectors, of some rotation vectors."""
    return Rotation.from_rotvec(vectors).as_matrix().swapaxes(1, 2)


def _rotation_axes(vectors):
    """Return about which axes a change of rotation vectors turns.

    Returns
    -------
    numpy.ndarray of shape (n, 3, 3)
        Row ``k`` of each matrix is the rotation, on top of the present one,
        per change of component ``k``.
    """
    angles = np.linalg.norm(vectors, axis=1)[:, np.newaxis, np.newaxis]
    small = angles < 1e-4
    safe = np.where(small, 1.0, angles)
    first = np.where(small, 0.5, (1.0 - np.cos(safe)) / safe**2)
    second = np.where(small, 1.0 / 6.0, (safe - np.sin(safe)) / safe**3)
    # Row k is the cross product of the rotation vector and unit vector k.
    cross = np.cross(vectors[:, np.newaxis], np.eye(3))
    return np.eye(3) + first * cross + second * (cross @ cross)


def _volume(vectors):
    """Return the volume spanned by integer vectors, as an integer."""
    return abs(round(np.linalg.det(np.array(vectors))))


def _is_joined(junctions):
    """Return whether all joints fit well enough to be bonds."""
    return all(j.gap <= MAX_GAP and j.bend <= MAX_BEND for j in junctions)


def _twist_angles(linker, own, targets):
    """Return the angle in degrees between the planes at each joint."""
    facing = own.normals
    if linker.is_straight and not linker.has_planes:
        facing = targets.normals[::-1]
    angles = []
    for normal, other, axis in zip(
        targets.normals, facing, own.directions, strict=True
    ):
        # Compare the planes along the joint: drop what lies along its axis.
        one = normal - (normal @ axis) * axis
        two = other - (other @ axis) * axis
        norms = np.linalg.norm(one) * np.linalg.norm(two)
        angles.append(
            np.degrees(np.arccos(np.clip(abs(one @ two) / norms, 0.0, 1.0)))
            if norms > 0.1
            else np.nan
        )
    return angles


def _report_unused_mirror_images(bbs, centers):
    """Name the atoms that keep blocks from being mirrored.

    ``centers`` maps node slots to the stereocenters of their blocks.
    """
    messages = {}
    for i, found in centers.items():
        # The mirror image of a block with both hands is the block itself.
        if found and bbs[i].is_chiral:
            atoms = ", ".join(f"{bbs[i].atoms.symbols[k]}{k}" for k in found)
            messages[bbs[i].name, atoms] = None
    for name, atoms in messages:
        logger.info(
            "The mirror image of %s is not used because of its stereocenters "
            "%s (element and index); pass mirror=True to allow it.",
            name,
            atoms,
        )


def _check_blocks(topology, bbs):
    """Check that the blocks repeat where the net does not.

    Returns
    -------
    int
        Number of directions in which the blocks repeat.
    """
    needed = 3 - topology.periodicity
    if needed == 0:
        raise PeriodicBuildError(
            f"the net {topology.name} repeats in three directions and leaves "
            "none to rods or sheets; use a layer for rods, "
            "pormake.rods_sheets.periodic_builder.stack() for sheets, or "
            "pormake.Builder for finite blocks"
        )
    for i in topology.node_indices:
        found = bbs[i].periodicity if isinstance(bbs[i], PeriodicBlock) else 0
        if found != needed:
            raise PeriodicBuildError(
                f"the net {topology.name} repeats in {topology.periodicity} "
                f"direction(s), so its nodes have to be blocks that repeat in "
                f"the other {needed}, but {bbs[i]!r} on node slot {i} repeats "
                f"in {found}"
            )
    return needed


def _with_common_period(blocks):
    """Repeat and stretch blocks until all have the same lattice.

    Parameters
    ----------
    blocks : dict
        Periodic block of every node slot.

    Returns
    -------
    blocks : dict
        The adapted blocks.
    strains : dict
        Largest relative change of a period of each.
    """
    lattices = np.array([block.lattice for block in blocks.values()])
    names = [block.name for block in blocks.values()]
    lengths = np.linalg.norm(lattices, axis=2)
    repeats = np.column_stack(
        [_common_multiple(column, names) for column in lengths.T]
    )
    targets = np.mean(lengths * repeats, axis=0)
    common = np.diag(targets)
    if len(targets) == 1:
        common = np.array([[0.0, 0.0, targets[0]]])
    else:
        cosines = np.sum(lattices[:, 0] * lattices[:, 1], axis=1) / np.prod(
            lengths, axis=1
        )
        angles = np.degrees(np.arccos(cosines))
        if np.ptp(angles) > np.degrees(MAX_STRAIN):
            raise PeriodicBuildError(
                "the sheets have different cell angles: "
                + ", ".join(
                    f"{name} {angle:.1f} degrees"
                    for name, angle in zip(names, angles, strict=True)
                )
            )
        angle = np.radians(np.mean(angles))
        common = np.array(
            [
                [targets[0], 0.0, 0.0],
                [
                    targets[1] * np.cos(angle),
                    targets[1] * np.sin(angle),
                    0.0,
                ],
            ]
        )
        common[np.abs(common) < 1e-9] = 0.0

    adapted = {
        i: block.fitted(count.tolist(), common)
        for (i, block), count in zip(blocks.items(), repeats, strict=True)
    }
    strains = {
        i: float(np.abs(targets / length - 1.0).max())
        for i, length in zip(blocks, lengths * repeats, strict=True)
    }
    return adapted, strains


def _common_multiple(lengths, names):
    """Return small multiples of some periods that agree with each other."""
    best = None
    for first in range(1, MAX_REPEATS + 1):
        repeats = np.rint(first * lengths[0] / lengths).astype(int)
        if repeats.min() < 1 or repeats.max() > MAX_REPEATS:
            continue
        multiples = repeats * lengths
        strain = np.abs(multiples.mean() / multiples - 1.0).max()
        if strain <= MAX_STRAIN:
            return repeats
        if best is None or strain < best[0]:
            best = (strain, repeats)
    periods = dict.fromkeys(
        f"{name} ({length:.3f} angstrom)"
        for name, length in zip(names, lengths, strict=True)
    )
    message = "no common period for " + ", ".join(periods)
    if best is not None:
        message += (
            f": {best[1].tolist()} periods come closest, but need a strain of "
            f"{100 * best[0]:.1f}%, the limit is {100 * MAX_STRAIN:.0f}%"
        )
    raise PeriodicBuildError(message)


def _with_directions(edges, net_axes):
    """Number the ends of all edges at every node.

    Parameters
    ----------
    edges : list of tuple
        As :func:`~pormake.nets.repeats.read_edges` returns them.
    net_axes : list of int
        Directions in which the net repeats.

    Returns
    -------
    edges : list of _Edge
        In the same order.
    directions : dict
        For every node slot, one vector per edge end, which ``_Edge.ends``
        refers to. Components along the other axes are zero.
    """
    numbered, directions = [], defaultdict(list)
    for e, i, j, image, vector in edges:
        flat = np.zeros(3)
        flat[net_axes] = vector[net_axes]
        directions[i].append(flat)
        directions[j].append(-flat)
        ends = (len(directions[i]) - 1, len(directions[j]) - 1)
        if i == j:
            ends = (len(directions[i]) - 2, len(directions[i]) - 1)
        numbered.append(_Edge(e, (i, j), image, ends))
    return numbered, {i: np.array(v) for i, v in directions.items()}
