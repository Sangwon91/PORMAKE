"""Turn placed blocks into a framework with a net.

A :class:`~pormake.nets.topology.Topology` has slots for vertices and for the edges
between two of them. Here every block is a vertex, except for finite linkers with two
connection points, which lie on edges. A rod or sheet has an edge to its own next
period, too, along which nothing lies: it is what makes the net repeat there.
"""

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, TypedDict

import ase
import ase.cell
import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..assembly.block_periods import bond_steps
from ..assembly.bond_partners import (
    describe_changes,
    describe_counts,
    paired_ends,
    points_of,
    recounted,
)
from ..assembly.contacts import closest_contact, number_parts
from ..assembly.edge_cells import on_their_edges
from ..assembly.edge_ends import Image
from ..assembly.framework import Framework
from ..assembly.joint_types import common_type, types_at_points
from ..assembly.several_bonds import join
from ..blocks.partners import PARTNERS
from ..blocks.periodic_block import Block
from ..nets.net import plain_net
from ..nets.periodic_graph import lattice_basis
from ..nets.topology import Topology
from .block_net import BlockNet, Junction, Solution
from .joint_doubts import describe_doubts
from .overlays import BEND_LENGTH
from .sites import Sites, block_sites

# Two nodes of a net need places of their own. Where the middles of two blocks are
# closer than half of this in every coordinate (fraction of the cell), as those of two
# rods that wind around each other, one node is moved by this much. No atom moves.
# A net takes places that differ by less than 0.002 for the same.
NODE_DISTANCE = 0.01


# Two bodies or vertices, and the unit cell of the second one.
type _Bond = tuple[int, int, tuple[int, ...]]

# At each joint of a crystal, the type of each bond between its two blocks.
type _Known = Mapping[tuple[int, int], Mapping[tuple[int, int], str]]


class PeriodicInfo(TypedDict):
    """The ``info`` of a framework of rods or sheets.

    :meth:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder.build` describes
    the entries.
    """

    topology: Topology
    located_bbs: Sequence[Block | tuple[Block, ...] | None]
    junctions: list[Junction]
    max_joint_length: float
    max_gap: float
    max_bend: float
    max_twist: float
    min_contact: float
    mirrored: tuple[int, ...]
    strains: dict[int, float]
    relax_obj: float
    max_rmsd: float
    mean_rmsd: float
    doubts: list[str]
    supercell: Image


class StrainedInfo(PeriodicInfo):
    """The same for one of any blocks, with the ``strain`` of an average joint."""

    strain: float


class _Joined(NamedTuple):
    """The atoms and bonds of all blocks together."""

    symbols: list[str]
    bonds: NDArray[np.int64]


class _Met(NamedTuple):
    """Two connection points that were joined in a framework.

    Attributes
    ----------
    joint : int
        The joint of the solution that they are a copy of.
    edge : int
        Its edge slot.
    one, p : int
        The first piece and its connection point.
    two, q : int
        The second ones.
    elements : (str, str)
        The atoms that are bonded there.
    length : float
        Length of the bond (angstrom).
    """

    joint: int
    edge: int
    one: int
    p: int
    two: int
    q: int
    elements: tuple[str, str]
    length: float
    atoms: tuple[int, int]


@dataclass(frozen=True)
class Edge:
    """An edge between two blocks.

    Attributes
    ----------
    ends : (int, int)
        Vertices of the net.
    image : tuple of int
        Unit cell of the second one.
    linkers : tuple of int
        Numbers of the blocks that lie on it, none if the two are bonded directly.
    """

    ends: tuple[int, int]
    image: tuple[int, ...]
    linkers: tuple[int, ...] = ()


@dataclass(frozen=True, eq=False)
class Slots:
    """Which slot of a net every block takes.

    Attributes
    ----------
    vertices : list of int
        The block on every vertex.
    edges : list of Edge
        The edges, whose slots follow after those of the vertices.
    """

    vertices: list[int]
    edges: list[Edge]

    @property
    def order(self) -> list[int]:
        """list of int: All blocks in the order of their slots."""
        return [
            *self.vertices,
            *(b for edge in self.edges for b in edge.linkers),
        ]

    def holding[T](self, things: Sequence[T]) -> list[T | tuple[T, ...] | None]:
        """Return what every slot holds.

        Parameters
        ----------
        things : list
            One thing for every block.

        Returns
        -------
        list
            A tuple stands for several from end to end, and ``None`` for nothing.
        """
        held: list[T | tuple[T, ...] | None] = [
            things[k] for k in self.vertices
        ]
        for edge in self.edges:
            several = tuple(things[k] for k in edge.linkers)
            one = several[0] if several else None
            held.append(several if len(several) > 1 else one)
        return held


def slots_of(net: BlockNet) -> Slots:
    """Give every block of a net a slot.

    Parameters
    ----------
    net : BlockNet
        The blocks and what is joined to what.

    Returns
    -------
    Slots
    """
    on_edge: dict[int, _Bond] = {}
    taken: set[_Bond] = set()
    for body, (block, rows) in enumerate(
        zip(net.blocks, net.periods, strict=True)
    ):
        if len(rows) or block.n_connection_points != 2:
            continue
        (a, _, before), (b, _, beyond) = net.ends[body]
        if on_edge.keys() & {a, b}:
            continue
        key = _named(a, b, tuple((beyond - before).tolist()))
        if key in taken or (a == b and not any(key[2])):
            continue
        taken.add(key)
        on_edge[body] = a, b, tuple((beyond - before).tolist())
    # What a linker leads to is a vertex, whatever it is.
    ends = {k for a, b, _ in on_edge.values() for k in (a, b)}
    on_edge = {body: edge for body, edge in on_edge.items() if body not in ends}

    vertices = [k for k in range(len(net.blocks)) if k not in on_edge]
    number = {body: k for k, body in enumerate(vertices)}
    edges = [
        Edge((number[a], number[b]), image, (body,))
        for body, (a, b, image) in on_edge.items()
    ]
    taken = {_named(*on_edge[edge.linkers[0]]) for edge in edges}
    direct = [
        (a, b, tuple(image))
        for a, _, b, _, *image in np.asarray(net.joints).tolist()
        if a in number and b in number
    ]
    along = [
        (body, body, tuple(row))
        for body, rows in enumerate(net.periods)
        for row in np.asarray(rows).tolist()
    ]
    for a, b, image in direct + along:
        if (key := _named(a, b, image)) not in taken and not (
            a == b and not any(image)
        ):
            taken.add(key)
            edges.append(Edge((number[a], number[b]), image))
    return Slots(vertices, edges)


def _named(a: int, b: int, image: tuple[int, ...]) -> _Bond:
    """Return the same key for an edge and for the way back."""
    return min((a, b, image), (b, a, tuple(-n for n in image)))


def net_of_slots(
    slots: Slots,
    cell: NDArray[np.float64],
    centers: NDArray[np.float64],
    name: str,
    periodicity: int = 3,
) -> Topology:
    """Return the net with its vertices at given places.

    Parameters
    ----------
    slots : Slots
    cell : numpy.ndarray of shape (3, 3)
    centers : numpy.ndarray of shape (n, 3)
        The place of every block.
    name : str
    periodicity : int, optional
        In how many directions the net repeats.

    Returns
    -------
    Topology
    """
    places = _apart(centers[slots.vertices], cell)
    fractional = places @ np.linalg.inv(cell)
    wrapped = np.mod(np.round(fractional, 10), 1.0)
    moves = np.rint(fractional - wrapped).astype(int)
    ends = np.array([edge.ends for edge in slots.edges])
    images = np.array([edge.image for edge in slots.edges])
    topology = Topology.from_net(
        plain_net(
            name,
            ase.cell.Cell(cell).cellpar(),
            wrapped,
            ends,
            images + moves[ends[:, 1]] - moves[ends[:, 0]],
            periodicity=periodicity,
        )
    )
    return lay_net(
        topology,
        [
            (len(places) + k, *edge.ends, edge.image)
            for k, edge in enumerate(slots.edges)
        ],
        cell,
        dict(enumerate(places)),
    )


def _apart(
    places: NDArray[np.float64], cell: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return places of which no two are the same in the crystal."""
    fractional = places @ np.linalg.inv(cell)
    moves = np.zeros(len(places))
    for k in range(1, len(places)):
        for _ in range(k):
            away = fractional[:k] - fractional[k]
            away = np.abs(away - np.rint(away)).max(axis=1)
            if away.min() > NODE_DISTANCE / 2:
                break
            fractional[k] += NODE_DISTANCE
            moves[k] += NODE_DISTANCE
    return places + moves[:, None] * cell.sum(axis=0)


def lay_net(
    topology: Topology,
    edges: Iterable[tuple[int, int, int, ArrayLike]],
    cell: NDArray[np.float64],
    places: Mapping[int, NDArray[np.float64]],
) -> Topology:
    """Return a copy of a net with its nodes at given places.

    Parameters
    ----------
    topology : Topology
    edges : list of (int, int, int, array_like of int)
        For every edge its slot, the slots of its nodes and the unit cell of the
        second one.
    cell : numpy.ndarray of shape (3, 3)
    places : dict
        The position of every node slot.

    Returns
    -------
    Topology
    """
    net = topology.copy()
    positions = net.atoms.positions.copy()
    for slot, place in places.items():
        positions[slot] = place
    records: list[list[tuple[int, NDArray[np.float64]]]] = [
        [] for _ in range(net.n_slots)
    ]
    for slot, i, j, image in edges:
        half = (positions[j] + np.asarray(image) @ cell - positions[i]) / 2
        positions[slot] = positions[i] + half
        records[slot] = [(i, -half), (j, half)]
        records[i].append((slot, half))
        records[j].append((slot, -half))
    net.atoms.set_cell(cell)
    net.atoms.set_positions(positions)
    net.neighbor_list.set_data(records)
    return net


@dataclass(frozen=True, eq=False)
class Piece:
    """A block of a solution, or what takes its place, in a framework.

    Attributes
    ----------
    slot : int
        Its slot in the net of the framework.
    body : int
        Its number in the solution.
    step : tuple of int
        The unit cell of the solution that it is taken from.
    block : BuildingBlock or PeriodicBlock
        The block at its place in the framework.
    """

    slot: int
    body: int
    step: tuple[int, ...]
    block: Block


class Cells:
    """The unit cells of a solution that make up the cell of a framework.

    Parameters
    ----------
    vectors : numpy.ndarray of int, shape (3, 3)
        The lattice vectors of the framework in terms of those of the solution.
    """

    def __init__(self, vectors: ArrayLike) -> None:
        """Remember the vectors and their inverse."""
        self.vectors = np.asarray(vectors, dtype=int)
        self._inverse = np.linalg.inv(self.vectors)

    def split(
        self, step: ArrayLike
    ) -> tuple[tuple[int, ...], NDArray[np.int64]]:
        """Tell in which cell of the framework a cell of the solution lies.

        Returns
        -------
        home : tuple of int
            The equivalent cell of the solution in the first cell of the framework.
        image : numpy.ndarray of int, shape (3,)
            The cell of the framework.
        """
        step = np.asarray(step, dtype=int)
        image = np.floor(step @ self._inverse + 1e-6).astype(int)
        return tuple((step - image @ self.vectors).tolist()), image


def framework_of(
    solution: Solution,
    slots: Slots,
    topology: Topology,
    *,
    mirrored: Iterable[int] = (),
    wrap: bool = True,
    measures_contact: bool = False,
    known: _Known | None = None,
) -> Framework:
    """Merge placed blocks into a framework of one unit cell.

    The atoms behind the connection points are joined.

    Parameters
    ----------
    solution : Solution
        The blocks at their places.
    slots : Slots
        The slots of the blocks in ``topology``.
    topology : Topology
        The net in its final geometry.
    mirrored : iterable of int, optional
        The blocks that are the mirror images of those that were given.
    wrap : bool, optional
        Whether to move all atoms into the unit cell.
    known : dict, optional
        Bond types by atom pair at each known (block, point) of the crystal.
    measures_contact : bool, optional
        Whether to measure the closest contact again. By default it is that of the
        solution.

    Returns
    -------
    Framework
        See :func:`merge`.
    """
    n = len(slots.vertices)
    slot = {body: k for k, body in enumerate(slots.vertices)}
    for k, edge in enumerate(slots.edges):
        slot |= dict.fromkeys(edge.linkers, n + k)
    between = {
        _named(*edge.ends, tuple(edge.image)): n + k
        for k, edge in enumerate(slots.edges)
    }
    edge_slots: dict[tuple[int, tuple[int, ...]], int] = {}
    for k, (a, _, b, _, *image) in enumerate(
        np.asarray(solution.net.joints).tolist()
    ):
        found = next((slot[body] for body in (a, b) if slot[body] >= n), None)
        if found is None:
            found = between.get(_named(slot[a], slot[b], tuple(image)), -1)
        edge_slots[k, (0, 0, 0)] = found
    pieces = [
        Piece(slot[body], body, (0, 0, 0), solution.blocks[body])
        for body in slots.order
    ]
    return merge(
        solution,
        pieces,
        Cells(np.eye(3)),
        edge_slots,
        topology,
        mirrored=mirrored,
        wrap=wrap,
        known=known,
        contact=None if measures_contact else solution.min_contact,
    )


def merge(
    solution: Solution,
    pieces: Sequence[Piece],
    cells: Cells,
    edge_slots: Mapping[tuple[int, tuple[int, ...]], int],
    topology: Topology,
    *,
    mirrored: Iterable[int] = (),
    wrap: bool = True,
    contact: float | None = None,
    known: _Known | None = None,
) -> Framework:
    """Merge the blocks of one or many cells of a solution into a framework.

    The atoms behind the connection points are joined.
    Where one of them has none, because a block is missing, there is no bond.

    Parameters
    ----------
    solution : Solution
        The blocks at their places.
    pieces : list of Piece
        Every block of the framework, in the order of the slots.
    cells : Cells
        Which cells of the solution the framework has.
    edge_slots : dict
        Maps the number of a joint, and the cell that its first block is taken from,
        to the slot of its edge.
    topology : Topology
        The net in its final geometry.
    mirrored : iterable of int, optional
        The blocks of the solution that are the mirror images of those given.
    wrap : bool, optional
        Whether to move all atoms into the unit cell.
    known : dict, optional
        Bond types by atom pair at each known (block, point) of the crystal.
    contact : float, optional
        The closest contact. By default it is measured.

    Returns
    -------
    Framework
        Its atoms are in the order of the pieces. ``info`` has the entries that
        :meth:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder.build`
        describes, and the ``strain`` that was left at an average joint, as that of
        :meth:`Builder.build <pormake.assembly.builder.Builder.build>`.
    """
    net = solution.net
    atoms = ase.Atoms(cell=cells.vectors @ solution.cell, pbc=True)
    bonds: list[tuple[int, int]] = []
    images, types = [], []
    numbers = []
    # The piece of a block in a cell of the framework, and the cell it was in.
    places: dict[
        tuple[int, tuple[int, ...]], tuple[int, NDArray[np.int64]]
    ] = {}
    for k, piece in enumerate(pieces):
        real = piece.block.atoms.numbers != 0
        number = np.full(piece.block.n_atoms, -1)
        number[real] = len(atoms) + np.arange(np.count_nonzero(real))
        numbers.append(number)
        part = piece.block.atoms[real]
        atoms += ase.Atoms(
            part.numbers,
            part.positions,
            charges=part.get_initial_charges(),
        )
        home, image = cells.split(piece.step)
        places[piece.body, home] = k, image

    def partner(
        piece: Piece, body: int, step: ArrayLike
    ) -> tuple[int, list[int]]:
        """Return the piece of a block next to one, and its unit cell."""
        home, image = cells.split(np.add(piece.step, step))
        k, own = places[body, home]
        return k, (image - own).tolist()

    for one, piece in enumerate(pieces):
        block, rows = piece.block, net.periods[piece.body]
        steps = bond_steps(block) @ np.reshape(rows, (-1, 3)).astype(int)
        done = set()
        for (i, j), step, kind in zip(
            block.bonds.tolist(), steps.tolist(), block.bond_types, strict=True
        ):
            # Some files of the database list a bond in both directions.
            back = (j, i, *(-n for n in step))
            if back in done or (i, j, *step) in done:
                continue
            done.add((i, j, *step))
            two, cell = (
                partner(piece, piece.body, step)
                if any(step)
                else (one, [0] * 3)
            )
            ends = int(numbers[one][i]), int(numbers[two][j])
            if min(ends) < 0:
                continue
            bonds.append(ends)
            images.append(cell)
            types.append(kind)
    of_body = defaultdict(list)
    for k, piece in enumerate(pieces):
        of_body[piece.body].append(k)
    anchors = [piece.block.anchors for piece in pieces]
    at_points = [types_at_points(piece.block) for piece in pieces]
    partners = known or {}
    met = []
    for joint, (a, p, b, q, *step) in enumerate(
        np.asarray(net.joints).tolist()
    ):
        for one in of_body[a]:
            two, cell = partner(pieces[one], b, step)
            ends = int(anchors[one][p]), int(anchors[two][q])
            recorded = partners.get((a, p))
            pairs_here = _bonds_between(
                pieces[one].block,
                p,
                pieces[two].block,
                q,
                ends,
                cell @ atoms.cell.array,
                recorded,
            )
            for left, right in pairs_here:
                i, j = int(numbers[one][left]), int(numbers[two][right])
                bonds.append((i, j))
                images.append(cell)
                types.append(
                    recorded[left, right]
                    if recorded is not None
                    else common_type(
                        at_points[one].get((p, left)),
                        at_points[two].get((q, right)),
                    )
                )
                reach = atoms.positions[j] - atoms.positions[i]
                met.append(
                    _Met(
                        joint,
                        edge_slots[joint, pieces[one].step],
                        one,
                        p,
                        two,
                        q,
                        (atoms[i].symbol, atoms[j].symbol),
                        float(np.linalg.norm(reach + cell @ atoms.cell.array)),
                        (left, right),
                    )
                )
    pairs = np.array(bonds, dtype=int).reshape(-1, 2)
    crossed = np.array(images, dtype=int).reshape(-1, 3)
    if contact is None:
        parts, lattices = _parts(solution, pieces, cells)
        contact = closest_contact(atoms, pairs, crossed, parts, lattices)
    joined = _Joined(atoms.get_chemical_symbols(), pairs)
    info = _describe(
        solution, pieces, topology, met, joined, contact, set(mirrored)
    )
    info["doubts"].extend(_changed_bonds(pieces, met, known is None))
    return Framework(atoms, pairs, types, dict(info), wrap, crossed)


def _changed_bonds(
    pieces: Sequence[Piece], met: Sequence[_Met], searched: bool
) -> list[str]:
    """Compare joints made by the search with the original cuts."""
    if searched and any(PARTNERS in p.block.atoms.arrays for p in pieces):
        points = [
            points_of(piece.block, slot=i) for i, piece in enumerate(pieces)
        ]
        joints = defaultdict(list)
        for m in met:
            joints[m.one, m.p, m.two, m.q].append(m.atoms)
        ends, counts = [], []
        for (i, p, j, q), bonds in joints.items():
            one, other = pieces[i].block, pieces[j].block
            first, second = points[i][p], points[j][q]
            ends += paired_ends(one, first, p, other, second, q, bonds)
            counts.append(recounted(one, first, other, second, bonds))
        return describe_changes(ends, periodic=True) + describe_counts(counts)
    return []


def _bonds_between(
    first: Block,
    p: int,
    second: Block,
    q: int,
    ends: tuple[int, int],
    shift: NDArray[np.float64],
    known: Mapping[tuple[int, int], str] | None,
) -> list[tuple[int, int]]:
    """Return the pairs of atoms at one joint."""
    if min(ends) < 0:
        return []
    if known is not None:
        return list(known)
    if first.has_several_bonds or second.has_several_bonds:
        return join(first, p, second, q, shift)
    return [ends]


def _parts(
    solution: Solution, pieces: Sequence[Piece], cells: Cells
) -> tuple[NDArray[np.int64], dict[int, NDArray[np.float64]]]:
    """Number the parts of all blocks, and give the lattices of endless ones.

    All periods of a rod or sheet are one part.
    """
    numbers = number_parts([piece.block for piece in pieces])
    ends = np.cumsum([0, *(piece.block.n_atoms for piece in pieces)])
    first: dict[tuple[int, tuple[int, ...]], int] = {}
    lattices: dict[int, NDArray[np.float64]] = {}
    for piece, start, end in zip(pieces, ends[:-1], ends[1:], strict=True):
        rows = np.reshape(solution.net.periods[piece.body], (-1, 3))
        if not len(rows) or piece.block.replaces is not None:
            continue
        rows = rows.astype(int)
        basis = lattice_basis(np.vstack([cells.vectors, rows]))
        key = piece.body, Cells(basis).split(piece.step)[0]
        part = first.setdefault(key, int(numbers[start]))
        numbers[start:end] = part
        lattices[part] = rows @ solution.cell
    real = np.concatenate([piece.block.atoms.numbers for piece in pieces]) != 0
    return numbers[real], lattices


def _describe(
    solution: Solution,
    pieces: Sequence[Piece],
    topology: Topology,
    met: list[_Met],
    joined: _Joined,
    contact: float,
    mirrored: Collection[int],
) -> StrainedInfo:
    """Return what ``Framework.info`` holds."""
    is_node = np.zeros(topology.n_slots, dtype=bool)
    is_node[topology.node_indices] = True
    held = defaultdict(list)
    copies = []
    for piece in pieces:
        copies.append(len(held[piece.slot]))
        held[piece.slot].append(piece.block)
    located = [
        blocks[0]
        if is_node[slot] and len(blocks) == 1
        else tuple(blocks) or None
        for slot, blocks in ((k, held[k]) for k in range(topology.n_slots))
    ]
    sites = [block_sites(block) for block in solution.blocks]
    junctions: list[Junction] = []
    gaps = defaultdict(list)
    for number, edge, one, p, two, q, elements, length, _ in met:
        a, b = pieces[one].body, pieces[two].body
        twist = _twist(sites[a], p, sites[b], q)
        for k, point, order in ((one, p, 1), (two, q, -1)):
            if not is_node[pieces[k].slot]:
                continue
            points = pieces[k].block.connection_point_indices
            junctions.append(
                Junction(
                    edge=edge,
                    node=pieces[k].slot,
                    connection_point=int(points[point]),
                    elements=(elements[::order][0], elements[::order][1]),
                    length=length,
                    gap=float(solution.gaps[number]),
                    bend=float(solution.bends[number]),
                    twist=twist,
                    copy=copies[k],
                )
            )
            gaps[edge].append(junctions[-1].gap)
    rmsds = [float(np.sqrt(np.mean(np.square(g)))) for g in gaps.values()]
    twists = [j.twist for j in junctions if not np.isnan(j.twist)]
    bends = 2 * np.sin(np.radians(solution.bends) / 2)
    misfit = np.sum(solution.gaps**2) + BEND_LENGTH**2 * np.sum(bends**2)
    return {
        "topology": topology,
        "located_bbs": on_their_edges(topology, located, junctions),
        "junctions": junctions,
        "max_joint_length": max((m.length for m in met), default=0.0),
        "max_gap": max((j.gap for j in junctions), default=0.0),
        "max_bend": max((j.bend for j in junctions), default=0.0),
        "max_twist": max(twists) if twists else np.nan,
        "min_contact": contact,
        "mirrored": tuple(
            sorted({piece.slot for piece in pieces if piece.body in mirrored})
        ),
        "strains": {
            piece.slot: solution.strains[piece.body]
            for piece in pieces
            if len(solution.net.periods[piece.body])
        },
        "relax_obj": float(misfit) * len({piece.step for piece in pieces}),
        "max_rmsd": max(rmsds, default=0.0),
        "mean_rmsd": float(np.mean(rmsds or [0.0])),
        "strain": solution.strain / max(len(solution.net.joints), 1),
        "doubts": describe_doubts(junctions, joined.symbols, joined.bonds),
        "supercell": (1, 1, 1),
    }


def _twist(one: Sites, p: int, other: Sites, q: int) -> float:
    """Return the angle in degrees between the planes that meet at a joint."""
    axis = one.directions[p]
    first, second = (
        normal - (normal @ axis) * axis
        for normal in (one.normals[p], other.normals[q])
    )
    norms = np.linalg.norm(first) * np.linalg.norm(second)
    if norms <= 0.1:
        return np.nan
    cosine = np.clip(abs(first @ second) / norms, 0.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))
