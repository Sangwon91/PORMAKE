"""What the tests of settling share: frameworks as joined blocks, and angles."""

import functools
from pathlib import Path

import numpy as np

import pormake
from pormake.edge_ends import resolve_edge_ends
from pormake.scaler import Scaler, _resize

NETS = Path(__file__).parent / "data" / "nets"


class KeepsHand(Scaler):
    """Undoes the reflection that the scaler makes of a few nets.

    The steps of its search may pass through a flat cell, as they do for MFI,
    and end at the mirror image of the net, which the blocks do not fit.
    """

    def scale(self, topology, bbs, perms, return_result=False):
        """Scale a topology and turn a mirrored one back."""
        scaled, result = super().scale(topology, bbs, perms, return_result=True)
        cells = scaled.atoms.cell[:], topology.atoms.cell[:]
        if np.prod([np.linalg.det(cell) for cell in cells]) < 0:
            scaled = _resize(
                topology,
                resolve_edge_ends(topology),
                scaled.atoms.get_scaled_positions(wrap=False),
                cells[0] @ np.diag([1.0, 1.0, -1.0]),
            )
        return (scaled, result) if return_result else scaled


@functools.cache
def build(net, nodes, linker=None, repeats=None):
    """Build a draft with the same linker on all edges, without settling.

    Parameters
    ----------
    net : str
        Name of a net of the database or in ``tests/data/nets``.
    nodes : str or tuple of str
        Name of the block for all nodes, or one for each type of node.
    linker : str, optional
        Name of the block for all edges.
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
    return pormake.Builder(scaler=KeepsHand()).build_by_type(
        topology,
        {i: database.get_bb(nodes[i]) for i in types},
        linker and dict.fromkeys(edges, database.get_bb(linker)),
        settle=False,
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
