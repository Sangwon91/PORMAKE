"""Turn placed blocks into a framework with a net.

A :class:`~pormake.nets.topology.Topology` has slots for vertices and for the edges
between two of them. Here every block is a vertex, except for finite linkers with two
connection points, which lie on edges. A rod or sheet has an edge to its own next
period, too, along which nothing lies: it is what makes the net repeat there.
"""

from dataclasses import dataclass

import ase
import ase.cell
import numpy as np

from ..assembly.framework import Framework
from ..assembly.rigid_blocks import bond_steps
from ..assembly.twist import unit
from ..nets.net import plain_net
from ..nets.topology import Topology
from .block_net import Junction, outward
from .periodic_joints import BEND_LENGTH, block_sites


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

    ends: tuple
    image: tuple
    linkers: tuple = ()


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

    vertices: list
    edges: list

    @property
    def order(self):
        """list of int: All blocks in the order of their slots."""
        return [
            *self.vertices,
            *(b for edge in self.edges for b in edge.linkers),
        ]


def slots_of(net):
    """Give every block of a net a slot.

    Parameters
    ----------
    net : BlockNet
        The blocks and what is joined to what.

    Returns
    -------
    Slots
    """
    on_edge, taken = {}, set()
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


def _named(a, b, image):
    """Return the same key for an edge and for the way back."""
    return min((a, b, image), (b, a, tuple(-n for n in image)))


def net_of_slots(slots, cell, centers, name):
    """Return the net with its vertices at given places.

    Parameters
    ----------
    slots : Slots
    cell : numpy.ndarray of shape (3, 3)
    centers : numpy.ndarray of shape (n, 3)
        The place of every block.
    name : str

    Returns
    -------
    Topology
    """
    places = centers[slots.vertices]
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
            periodicity=3,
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


def lay_net(topology, edges, cell, places):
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
    records = [[] for _ in range(net.n_slots)]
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


def framework_of(solution, slots, topology, *, mirrored=(), wrap=True):
    """Merge placed blocks into a framework.

    Every pair of connection points becomes a bond between the atoms that hold them.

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

    Returns
    -------
    Framework
        Its atoms are in the order of the slots. ``info`` has the entries that
        :meth:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder.build`
        describes, and the ``strain`` that was left.
    """
    net = solution.net
    atoms = ase.Atoms(cell=solution.cell, pbc=True)
    index, bonds, images, types = {}, [], [], []
    for body in slots.order:
        block, rows = solution.blocks[body], net.periods[body]
        real = block.atoms.numbers != 0
        number = np.full(block.n_atoms, -1)
        number[real] = len(atoms) + np.arange(np.count_nonzero(real))
        index[body] = number
        part = block.atoms[real]
        atoms += ase.Atoms(
            part.numbers,
            part.positions,
            charges=part.get_initial_charges(),
        )
        steps = bond_steps(block) @ np.reshape(rows, (-1, 3)).astype(int)
        done = set()
        for (i, j), step, kind in zip(
            number[block.bonds].tolist(),
            steps.tolist(),
            block.bond_types,
            strict=True,
        ):
            # Some files of the database list a bond in both directions.
            back = (j, i, *(-n for n in step))
            if min(i, j) < 0 or back in done or (i, j, *step) in done:
                continue
            done.add((i, j, *step))
            bonds.append((i, j))
            images.append(step)
            types.append(kind)
    anchors = [block_sites(block).anchors for block in solution.blocks]
    for a, p, b, q, *image in np.asarray(net.joints).tolist():
        bonds.append((index[a][anchors[a][p]], index[b][anchors[b][q]]))
        images.append(image)
        types.append("S")
    return Framework(
        atoms,
        np.array(bonds, dtype=int),
        types,
        _describe(solution, slots, topology, mirrored),
        wrap,
        np.array(images, dtype=int),
    )


def _describe(solution, slots, topology, mirrored):
    """Return what ``Framework.info`` holds."""
    n = len(slots.vertices)
    slot = {body: k for k, body in enumerate(slots.vertices)}
    located = [solution.blocks[body] for body in slots.vertices]
    for k, edge in enumerate(slots.edges):
        located.append(tuple(solution.blocks[b] for b in edge.linkers) or None)
        slot |= dict.fromkeys(edge.linkers, n + k)
    junctions = _junctions(solution, slots, slot)
    gaps = {}
    for junction in junctions:
        gaps.setdefault(junction.edge, []).append(junction.gap)
    rmsds = [np.sqrt(np.mean(np.square(g))) for g in gaps.values()]
    twists = [j.twist for j in junctions if not np.isnan(j.twist)]
    bends = 2 * np.sin(np.radians(solution.bends) / 2)
    return {
        "topology": topology,
        "located_bbs": located,
        "junctions": junctions,
        "max_gap": float(solution.gaps.max()),
        "max_bend": float(solution.bends.max()),
        "max_twist": max(twists) if twists else np.nan,
        "min_contact": solution.min_contact,
        "mirrored": tuple(sorted(slot[body] for body in mirrored)),
        "strains": {
            slot[body]: solution.strains[body]
            for body, rows in enumerate(solution.net.periods)
            if len(rows)
        },
        "relax_obj": float(
            np.sum(solution.gaps**2) + BEND_LENGTH**2 * np.sum(bends**2)
        ),
        "max_rmsd": float(max(rmsds)),
        "mean_rmsd": float(np.mean(rmsds)),
        "strain": solution.strain,
    }


def _junctions(solution, slots, slot):
    """Return a junction for each side of a joint that is a vertex."""
    net, n = solution.net, len(slots.vertices)
    between = {
        _named(*edge.ends, tuple(edge.image)): n + k
        for k, edge in enumerate(slots.edges)
    }
    sites = [block_sites(block) for block in solution.blocks]
    junctions = []
    for k, (a, p, b, q, *image) in enumerate(np.asarray(net.joints).tolist()):
        one, two = sites[a].normals[p], sites[b].normals[q]
        axis = unit(outward(solution.blocks[a])[p])
        one, two = (v - (v @ axis) * axis for v in (one, two))
        norms = np.linalg.norm(one) * np.linalg.norm(two)
        twist = np.nan
        if norms > 0.1:
            cosine = np.clip(abs(one @ two) / norms, 0.0, 1.0)
            twist = float(np.degrees(np.arccos(cosine)))
        edge = next((slot[body] for body in (a, b) if slot[body] >= n), None)
        if edge is None:
            edge = between.get(_named(slot[a], slot[b], tuple(image)), -1)
        for body, point in ((a, p), (b, q)):
            if slot[body] < n:
                points = solution.blocks[body].connection_point_indices
                junctions.append(
                    Junction(
                        edge=edge,
                        node=slot[body],
                        connection_point=int(points[point]),
                        gap=float(solution.gaps[k]),
                        bend=float(solution.bends[k]),
                        twist=twist,
                    )
                )
    return junctions
