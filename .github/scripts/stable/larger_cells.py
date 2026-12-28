"""Check that a larger cell of a framework is the same framework.

Only the bonds of the atoms, their slots and the neighbors in the net are compared.
None of this uses how PORMAKE matches blocks with slots.
"""

from collections import defaultdict

import numpy as np
from crystal_checks import require

REPEATS = 3, 1, 1


def _linked(pairs):
    """Give all nodes that are joined to each other directly the same name."""
    names = {}

    def name(node):
        while names.setdefault(node, node) != node:
            node = names[node]
        return node

    for one, other in pairs:
        names[name(one)] = name(other)
    return name


def larger_cell(built):
    """Check atoms, bonds and slots of a framework in a larger cell.

    A linker is bonded to the nodes at the ends of its edge. All periods of a rod or
    sheet are bonded to each other, so any of them will do.
    """
    import pormake as pm

    large = pm.make_supercell(built, REPEATS)
    n = int(np.prod(REPEATS))
    require(
        len(large.atoms) == n * len(built.atoms)
        and len(large.bonds) == n * len(built.bonds),
        "atoms or bonds are missing in a larger cell",
    )
    net, slots = large.info["topology"], large.atom_slots
    nodes = {int(i) for i in net.node_indices}
    direct, beside = [], defaultdict(set)
    for i, j in large.bonds:
        one, other = int(slots[i]), int(slots[j])
        if one in nodes and other in nodes:
            direct.append((one, other))
        for node, edge in ((one, other), (other, one)):
            if node in nodes and edge not in nodes:
                beside[edge].add(node)
    name = _linked(direct)
    for edge, found in beside.items():
        ends = {int(end.index) for end in net.neighbor_list[edge]}
        require(
            {name(node) for node in found} <= {name(node) for node in ends},
            f"the linker in slot {edge} of a larger cell is bonded to the nodes "
            f"{sorted(found)}, but its edge joins {sorted(ends)}",
        )
