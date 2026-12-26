"""Put oriented blocks together on the net that is scaled to them.

Which way every node is turned is decided elsewhere. What is left is the geometry: the
size of the cell, the places of the nodes, and the linkers between them.
"""

import numpy as np

from ..platform.local_structure import LocalStructure
from .draft import Draft, connect, groups_of
from .layers import pack
from .twist import lay_linkers


def assemble(
    task,
    blocks,
    permutations,
    mirrored,
    align,
    shifted=None,
):
    """Put the framework together for given node orientations.

    Parameters
    ----------
    task : Task
        The net and the options. Its blocks do not matter, since those of nodes
        can be mirrored.
    blocks : list of BuildingBlock or None
        Building blocks by slot.
    permutations : list
        Connection-point permutations by slot.
    mirrored : tuple of int
        Slots with the mirror image of the block that was given.
    align : bool
        Whether to shift the blocks and turn the linkers to match their
        neighbors.
    shifted : Draft, optional
        A structure of the same blocks, which were shifted. Its net is
        used again, and the blocks stay at their nodes this time.

    Returns
    -------
    Draft
        The finished structure and the numbers to judge it by.
    """
    topology, edges, options = task.topology, task.edges, task.options
    if shifted is None:
        net, scaling = options.scaler.scale(
            topology=topology,
            bbs=blocks,
            perms=permutations,
            return_result=True,
        )
        misfit = scaling.fun
        # Custom scalers need not know about this.
        loose_cell = getattr(scaling, "loose_cell", None)
    else:
        net = shifted.net.copy()
        misfit, loose_cell = shifted.relax_obj, shifted.loose_cell

    located_bbs, rmsds = _place_nodes(
        options.locator, net, blocks, permutations
    )
    for edge in edges:
        located_bbs[edge.slot] = blocks[edge.slot]

    if align:
        if shifted is None:
            _close_gaps(net, edges, located_bbs, permutations)
        groups = groups_of(blocks, located_bbs)
        linkers = lay_linkers(
            edges, net.atoms.cell[:], located_bbs, permutations, groups
        )
        for slot, linker in linkers.items():
            groups[slot] = groups[slot].moved(linker)
    else:
        linkers = place_linkers(
            options.locator, net, edges, located_bbs, permutations
        )
        groups = None
    for slot, linker in linkers.items():
        located_bbs[slot] = linker
    pack(net, located_bbs, options.gap, topology.atoms.cell[:])

    return Draft(
        blocks=blocks,
        permutations=permutations,
        mirrored=mirrored,
        relax_obj=misfit,
        loose_cell=loose_cell,
        rmsds=np.array(rmsds),
        **connect(net, edges, located_bbs, permutations, groups),
    )


def _place_nodes(locator, net, blocks, permutations):
    """Fit the node blocks to the scaled net and move them into place.

    Returns
    -------
    located_bbs : list
        Placed node blocks by slot, ``None`` for edge slots.
    rmsds : list of float
        Deviation of every node from its slot.
    """
    located_bbs = [None] * net.n_slots
    rmsds = []
    for i in net.node_indices:
        located, rmsd = locator.locate_with_permutation(
            net.local_structure(i), blocks[i], permutations[i]
        )
        located.set_centroid(net.atoms.positions[i])
        located_bbs[i] = located
        rmsds.append(rmsd)
    return located_bbs, rmsds


def _close_gaps(net, edges, bbs, permutations):
    """Shift the node blocks so that the gaps between blocks are smallest.

    The scaler hardly feels it when a node leaves the plane of its neighbors,
    since angles only change to second order. A flat block that followed the
    node would miss the ends of its edges by some tenths of an angstrom.

    Parameters
    ----------
    net : Topology
        The scaled net.
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Placed blocks in the node slots, linkers in the edge slots. The node
        blocks are moved.
    permutations : list
        Connection-point permutations by slot.
    """
    cell = net.atoms.cell[:]
    number = {int(slot): n for n, slot in enumerate(net.node_indices)}
    # The sum of all squared gaps is smallest where its gradient vanishes.
    # Moving all blocks together changes nothing, so a weak pull holds them.
    matrix = 1e-6 * np.eye(len(number))
    pulls = np.zeros((len(number), 3))
    for edge in edges:
        start, stop = (
            bbs[node].connection_points[permutations[node][connection]]
            for node, connection in zip(
                edge.nodes, edge.connections, strict=True
            )
        )
        gap = stop + np.array(edge.image) @ cell - start
        linker = bbs[edge.slot]
        if linker is not None:
            first, second = linker.connection_points
            length = np.linalg.norm(second - first)
            gap *= 1 - length / max(np.linalg.norm(gap), 1e-6)

        ends = [number[node] for node in edge.nodes]
        np.add.at(matrix, np.ix_(ends, ends), [[1, -1], [-1, 1]])
        np.add.at(pulls, ends, [gap, -gap])

    shifts = np.linalg.solve(matrix, pulls)
    for slot, n in number.items():
        bbs[slot].set_centroid(bbs[slot].centroid + shifts[n])


def place_linkers(locator, net, edges, bbs, permutations):
    """Lay every linker between its nodes, at whatever twist results.

    Parameters
    ----------
    locator : Locator
        Lays the linkers on their edges.
    net : Topology
        The scaled net.
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Placed blocks in the node slots, linkers in the edge slots.
    permutations : list
        Connection-point permutations by slot.

    Returns
    -------
    dict
        Maps every edge slot with a linker to its placed copy.
    """
    laid = {}
    for edge in edges:
        if bbs[edge.slot] is None:
            continue
        start, stop = (
            bbs[node].connection_points[permutations[node][connection]]
            for node, connection in zip(
                edge.nodes, edge.connections, strict=True
            )
        )
        stop = stop + np.array(edge.image) @ net.atoms.cell[:]
        target = LocalStructure(np.array([start, stop]), edge.nodes)
        located, _ = locator.locate_with_permutation(
            target, bbs[edge.slot], permutations[edge.slot]
        )
        located.set_centroid((start + stop) / 2)
        laid[edge.slot] = located
    return laid
