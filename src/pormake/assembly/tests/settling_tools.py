"""What the tests of settling share: frameworks as joined blocks, and angles."""

import functools
import itertools
from pathlib import Path

import numpy as np
from net_tools import DATA as SHARED_DATA

import pormake
from pormake.assembly.edge_ends import resolve_edge_ends
from pormake.nets.net import NetDescription, NetEdge, NetNode

DATA = Path(__file__).parent / "data"
NETS = DATA / "nets"
# A paddle wheel of copper as it was cut from a crystal. It is no exact square.
IRREGULAR_WHEEL = str(SHARED_DATA / "skewed_blocks" / "N409.xyz")


def read_block(name):
    """Return a block of the database, or that of a file."""
    if name.endswith(".xyz"):
        return pormake.BuildingBlock(name)
    return pormake.Database().get_bb(name)


@functools.cache
def build(net, nodes, linker=None, repeats=None):
    """Build a draft with the same linker on all edges, without settling.

    It has the cell that was asked for, even if a larger one is better.

    Parameters
    ----------
    net : str
        Name of a net of the database or in ``tests/data/nets``.
    nodes : str or tuple of str
        Name of the block for all nodes, or one for each type of node. Paths of
        files are possible, too.
    linker : str, optional
        Name of the block for all edges, or the path of its file.
    repeats : tuple of int, optional
        Size of the supercell.
    """
    database = pormake.Database()
    path = NETS / f"{net}.cgd"
    if path.exists():
        topology = pormake.Topology(path)
    else:
        topology = database.get_topo(net)
    if repeats:
        topology = topology * repeats
    types = range(len(topology.unique_node_types))
    if isinstance(nodes, str):
        nodes = (nodes,) * len(types)
    edges = [tuple(t) for t in topology.unique_edge_types]
    linker = linker and read_block(linker)
    return pormake.Builder().build_by_type(
        topology,
        {i: read_block(nodes[i]) for i in types},
        linker and dict.fromkeys(edges, linker),
        settle=False,
        max_enlarged_atoms=0,
    )


def two_cubic_nets():
    """Return primitive cubic nets with the nodes of one in the other."""
    return pormake.Topology.from_net(
        NetDescription(
            name="pcu-c",
            space_group="Im-3m",
            cell=(1.0, 1.0, 1.0, 90.0, 90.0, 90.0),
            nodes=(NetNode("V1", 6, (0.0, 0.0, 0.0)),),
            edges=(
                NetEdge((0.5, 0.0, 0.0), ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))),
            ),
        )
    )


def on_all_edges(net, linker):
    """Build a draft with nodes that fit a net with one type of node."""
    database = pormake.Database()
    node = {4: "N_tetrahedral_Zn", 6: "N16"}[len(net.neighbor_list[0])]
    return pormake.Builder().build_by_type(
        net,
        {0: database.get_bb(node)},
        {(0, 0): database.get_bb(linker)},
        settle=False,
        max_enlarged_atoms=0,
    )


def joined_blocks(framework):
    """Return the blocks of a framework, their joints and the cell.

    The joints are in the form that :class:`RigidBlocks` takes.
    """
    topology = framework.info["topology"]
    located = framework.info["located_bbs"]
    permutations = framework.info["permutations"]
    slots = [i for i, block in enumerate(located) if block is not None]
    number = {slot: i for i, slot in enumerate(slots)}
    joints = []
    for edge in resolve_edge_ends(topology):
        first, second = (
            (number[node], int(permutations[node][connection]))
            for node, connection in zip(
                edge.nodes, edge.connections, strict=True
            )
        )
        if located[edge.slot] is None:
            joints.append((*first, *second, *edge.image))
        else:
            start, stop = (
                (number[edge.slot], int(p)) for p in permutations[edge.slot]
            )
            joints.append((*start, *first, 0, 0, 0))
            joints.append((*stop, *second, *edge.image))
    blocks = [located[slot] for slot in slots]
    return blocks, np.array(joints), topology.atoms.cell[:].copy()


def bonds_and_angles(blocks, joints, cell, symbol):
    """Measure the bonds of the joints from the atoms alone.

    Returns
    -------
    lengths : numpy.ndarray
        Lengths of the bonds between the blocks.
    angles : numpy.ndarray
        Angles (degrees) between them at the atoms of one element.
    """
    lengths, directions = [], {}
    for *sides, a, b, c in joints.tolist():
        (body, point), (other, end) = sides[:2], sides[2:]
        ends = [
            (k, int(blocks[k].attached_atoms[p]))
            for k, p in ((body, point), (other, end))
        ]
        start, stop = (blocks[k].atoms.positions[i] for k, i in ends)
        bond = stop + np.array([a, b, c]) @ cell - start
        lengths.append(np.linalg.norm(bond))
        for atom, sign in zip(ends, (1, -1), strict=True):
            directions.setdefault(atom, []).append(sign * bond / lengths[-1])
    angles = []
    for (k, i), found in directions.items():
        if blocks[k].atoms.symbols[i] == symbol and len(found) > 1:
            cosines = np.array(found) @ np.transpose(found)
            chosen = cosines[np.triu_indices(len(found), 1)]
            angles += np.degrees(np.arccos(np.clip(chosen, -1, 1))).tolist()
    return np.array(lengths), np.array(angles)


def _strands(blocks, joints, cell):
    """Return a line from the center of a block to each of its joints.

    Returns
    -------
    numpy.ndarray of shape (2 m, 2, 3)
        Fractional positions of both ends, for the first side of all joints
        and then for the second one.
    """
    centers = np.array(
        [b.atoms.positions[b.atoms.numbers > 0].mean(axis=0) for b in blocks]
    )
    first, second, images = joints[:, :2], joints[:, 2:4], joints[:, 4:] @ cell
    points = [
        np.array([blocks[body].connection_points[p] for body, p in side])
        for side in (first, second)
    ]
    middles = (points[0] + points[1] + images) / 2
    strands = [
        np.stack([centers[first[:, 0]], middles], axis=1),
        np.stack([centers[second[:, 0]], middles - images], axis=1),
    ]
    return np.vstack(strands) @ np.linalg.inv(cell)


def passages(before, after, joints, parts, n_steps=40):
    """Count how often strands of separate parts pass through each other.

    Every strand moves on a straight way, in the axes of the cell, from one
    arrangement to the other. Without a passage, the parts are linked in the
    same way in both.

    Parameters
    ----------
    before, after : tuple
        Blocks and cell.
    joints : numpy.ndarray of int, shape (m, 7)
    parts : numpy.ndarray of int, shape (n,)
        To which part each block belongs.
    n_steps : int, optional
        Number of steps on the way.
    """
    start, stop = (_strands(b, joints, cell) for b, cell in (before, after))
    owners = parts[np.append(joints[:, 0], joints[:, 2])]
    one, other = np.nonzero(owners[:, None] < owners)
    # Symmetric strands could meet right at a step.
    start = start + 1e-6 * owners[:, None, None] * [0.3, 1.0, 0.6]
    count, last = 0, None
    images = np.array([*itertools.product((-2, -1, 0, 1, 2), repeat=3)])
    for t in np.linspace(0, 1, n_steps + 1):
        now = (1 - t) * start + t * stop
        p, q = now[one][:, None], now[other][:, None] + images[:, None]
        u, v = p[:, :, 1] - p[:, :, 0], q[:, :, 1] - q[:, :, 0]
        apart = q[:, :, 0] - p[:, :, 0]
        normal = np.cross(u, v)
        side = np.sum(normal * apart, axis=-1) > 0
        square = np.sum(normal**2, axis=-1)
        meet = np.ones_like(side)
        for line in (u, v):
            place = np.sum(np.cross(apart, line) * normal, axis=-1) / square
            meet &= (place > 0) & (place < 1)
        if last is not None:
            count += np.count_nonzero((side != last[0]) & (meet | last[1]))
        last = side, meet
    return count
