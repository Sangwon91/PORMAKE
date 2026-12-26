"""Take linkers and nodes out of a framework and close what they leave open.

Real frameworks have defects: a linker or a whole cluster is missing, and a small
group sits where it was bonded. In PORMAKE every slot of a net needs a block, so
the missing one is replaced by a block with the same connection points and
hardly anything else:

- where the neighbor is still there, a *cap* takes the place of the bond: one
  atom, or a small molecule with one connection point. Metal atoms can get another
  cap than all other atoms;
- where the neighbor is gone too, the end is left open. See ``open_ends`` of
  :class:`~pormake.blocks.building_block.BuildingBlock`.

The new block remembers the one that it ``replaces``. The builder arranges the
whole structure first and then exchanges these blocks, so that everything else
stays where it is without the defect. Only then it is certain which atoms the ends
face, so the builder also has the last word on which cap each of them gets. All
functions return new objects and leave their arguments alone.

Rods and sheets can be missing like nodes, and the linkers between them like
others. Each layer of a net stands for one period of the rods on it. So a net
that is repeated across its layers, like ``topology * (2, 2, 3)``, has slots for
single linkers, but a rod goes through all layers and is taken out of each.
"""

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from numbers import Integral
from typing import cast

import ase
import numpy as np
from ase.data import atomic_numbers, covalent_radii
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from ..blocks.building_block import BuildingBlock, Caps, number_caps
from ..blocks.metals import is_metal, needs_donor
from ..blocks.periodic_block import PeriodicBlock
from ..nets.repeats import find_all_layers
from ..nets.topology import Topology
from ..platform.log import logger
from .edge_ends import Block, filled
from .twist import REFERENCE, connection_normals, unit

# Distances (angstrom) between a connection point and its atom in the blocks of
# the database. Two of them add up to the usual length of a single bond: 1.50
# for C-C, 1.08 for C-H, 0.99 for O-H. Others have their covalent radius.
RADII = {"H": 0.33, "C": 0.75}

# Atoms closer than this many times the sum of their covalent radii are bonded.
BOND_SCALE = 1.2

# A linker whose connection point is farther from its atom than usual by more than
# this (angstrom) was cut in the middle of a longer bond, one to a metal atom.
LONG_ARM = 0.1

# Step (degrees) in which a cap that is not flat is turned about its bond.
TURN_STEP = 10

# Two turns of a cap are equally good if its atoms are as close to those of the
# old block within this (angstrom).
SAME_MISFIT = 1e-3

# Atoms are bonded within a period if the bond agrees this well with their
# distance (angstrom).
SAME_VECTOR = 1e-3


def find_stand_ins[Kind: Block](
    bbs: Sequence[Kind | None],
) -> tuple[list[Kind | None], dict[int, Kind]]:
    """Tell blocks apart from those that only take the place of others.

    Parameters
    ----------
    bbs : list
        Blocks by slot, None for an edge without a linker.

    Returns
    -------
    originals : list
        Blocks by slot. Where one ``replaces`` another, it is the other.
    stand_ins : dict
        Maps these slots to the blocks that were given.
    """
    originals = [getattr(bb, "replaces", None) for bb in bbs]
    stand_ins = {
        slot: bb
        for slot, (own, bb) in enumerate(zip(originals, bbs, strict=True))
        if own is not None and bb is not None
    }
    return [
        own or bb for own, bb in zip(originals, bbs, strict=True)
    ], stand_ins


def cap_ends[Kind: Block](
    linker: Kind,
    cap: str | BuildingBlock = "H",
    ends: Iterable[int] | None = None,
    metal_cap: str | BuildingBlock | None = None,
    metal_ends: Iterable[int] = (),
) -> Kind:
    """Replace a block by caps on its ends.

    The new block has the connection points of the old one, in the same order,
    so it fits the same slot. The caps point where the atoms of the old block
    were bonded.

    Parameters
    ----------
    linker : BuildingBlock or PeriodicBlock
        The block to be replaced, usually a linker. A node works as well.
    cap : str or BuildingBlock, optional
        Symbol of an atom, or a building block with one connection point, such
        as a methyl group. For metal atoms there is the water molecule
        ``C_water`` in the database. If the block is planar, it takes the
        plane of the group that it replaces. It is turned about its bond to
        where its atoms are closest to those of the old block.
    ends : iterable of int, optional
        Which connection points get a cap, counted from 0. The others become
        open ends, where nothing is bonded. By default all get one.
    metal_cap : str or BuildingBlock, optional
        Another cap for the ends that face a metal atom, such as ``C_water``. By
        default they get ``cap`` like all others.
    metal_ends : iterable of int, optional
        Which of the ends face a metal atom. A block alone does not know its
        neighbors, but the builder does: it exchanges the caps where this turns
        out to be wrong. So it matters only for the block as it is before.

    Returns
    -------
    BuildingBlock or PeriodicBlock
        Of the same kind as the one it replaces.

    Raises
    ------
    ValueError
        If the cap or an end does not exist, or if there is no room for the
        caps.
    """
    n = linker.n_connection_points
    ends = range(n) if ends is None else sorted(set(ends))
    metal_ends = sorted(set(metal_ends))
    for given in (ends, metal_ends):
        if any(end not in range(n) for end in given):
            raise ValueError(
                f"{linker.name} has the ends 0 to {n - 1}, but no {[*given]}"
            )
    metal = None if metal_cap is None else _as_block(metal_cap).copy()
    caps = Caps(
        _as_block(cap).copy(),
        metal,
        tuple(metal is not None and end in metal_ends for end in ends),
    )
    points = linker.connection_points
    original: Block = linker.replaces or linker
    whole = (
        _cut_out(original) if isinstance(original, PeriodicBlock) else original
    )

    atoms = ase.Atoms(cell=original.atoms.cell, pbc=original.atoms.pbc)
    bonds, bond_types = [], []
    sizes = [np.count_nonzero(piece.atoms.numbers) for piece in caps.each]
    for end, piece in zip(ends, caps.each, strict=True):
        is_real = piece.atoms.numbers > 0
        placed = piece.atoms.copy()
        placed.positions = _place(piece, whole, end)
        # The connection points follow after the atoms of all caps.
        index = np.where(
            is_real, len(atoms) + np.cumsum(is_real) - 1, sum(sizes) + end
        )
        atoms += placed[is_real]
        bonds += index[piece.bonds].tolist()
        bond_types += piece.bond_types
    _check_room(linker, caps, atoms)
    atoms += ase.Atoms(["X"] * n, points)

    what = f"{original.name} without atoms"
    if len(ends):
        what = f"{original.name} replaced by {_name(caps)}"
    block: Block
    if isinstance(original, PeriodicBlock):
        block = PeriodicBlock.from_atoms(
            what, atoms, bonds, bond_types, may_be_open=True
        )
        block.replaces = original.copy()
    else:
        block = BuildingBlock.from_atoms(atoms, what, bonds, bond_types)
        block.replaces = original.copy()
    block.caps = caps
    # A block only ever replaces another one of its kind.
    return cast(Kind, block)


def vacancy[Kind: Block](node: Kind) -> Kind:
    """Return a block with the connection points of another one and no atom.

    All its ends are open, so it is bonded to nothing. Its neighbors stay where
    they would be with the block.

    Parameters
    ----------
    node : BuildingBlock or PeriodicBlock
        The block that is missing.

    Returns
    -------
    BuildingBlock or PeriodicBlock
        Of the same kind.
    """
    return cap_ends(node, ends=())


def suit_caps[Kind: Block](
    block: Kind, neighbors: Mapping[int, str], ends: Iterable[int] | None = None
) -> Kind:
    """Return a block with a cap on every end that needs one, and the right one.

    Which ends these are, and which of them face metal atoms, is certain only once
    the framework is arranged.

    Parameters
    ----------
    block : BuildingBlock or PeriodicBlock
        A block that consists of caps. Any other one stays as it is.
    neighbors : dict of int to str
        For every end with a neighbor that is there, the element of the atom that
        the cap will be bonded to.
    ends : iterable of int, optional
        The ends that need a cap. If it is another number of them than the block
        has, somebody has chosen the ends, and they stay. By default they stay.

    Returns
    -------
    BuildingBlock or PeriodicBlock
        The block itself if nothing changes.
    """
    caps, original = block.caps, block.replaces
    if caps is None or original is None:
        return block
    own = np.flatnonzero(block.anchors >= 0).tolist()
    ends = own if ends is None else sorted(ends)
    if len(ends) != len(own):
        ends = own
    metal_ends = [
        end
        for end in ends
        if caps.metal is not None
        and end in neighbors
        and _is_metal_end(neighbors[end], _end_atoms(original, [end]))
    ]
    if ends == own and caps.on_metal == tuple(end in metal_ends for end in own):
        return block
    # What this one replaces is a block of its own kind.
    suited = cap_ends(original, caps.usual, ends, caps.metal, metal_ends)
    return cast(Kind, suited)


def remove_linkers[Kind: Block](
    topology: Topology,
    bbs: Sequence[Kind | None],
    slots: int | Iterable[int],
    cap: str | BuildingBlock = "H",
    metal_cap: str | BuildingBlock | None = None,
) -> list[Kind | None]:
    """Take linkers out of a framework and cap the nodes they joined.

    Parameters
    ----------
    topology : Topology
        Net of the framework.
    bbs : list
        Building blocks by slot, as :meth:`~pormake.assembly.builder.Builder.build`
        takes them and
        :meth:`~pormake.assembly.builder.Builder.make_bbs_by_type` makes them.
    slots : int or iterable of int
        Edge slots whose linkers are removed. It does not matter if one is
        given twice.
    cap : str or BuildingBlock, optional
        What the nodes get in place of the linker, see :func:`cap_ends`. An
        end towards a removed node stays open.
    metal_cap : str or BuildingBlock, optional
        What metal atoms get instead of ``cap``. In real crystals this is mostly
        water, the block ``C_water``. The atom that a cap is bonded to decides,
        and :mod:`pormake.blocks.metals` lists the metals. By default there is no
        difference.

    Returns
    -------
    list
        Building blocks by slot.

    Raises
    ------
    ValueError
        If a slot is no edge or has no linker.
    """
    chosen = _check_slots(topology, bbs, slots, "edge")
    result = list(bbs)
    for slot in chosen:
        if result[slot] is None:
            raise ValueError(
                f"Edge slot {slot} of {topology.name} is empty: its nodes are "
                "bonded to each other, and there is no linker to remove"
            )
        _cap_towards_neighbors(topology, result, slot, cap, metal_cap)
    _warn_of_hydrides(topology, bbs, result)
    return result


def remove_nodes[Kind: Block](
    topology: Topology,
    bbs: Sequence[Kind | None],
    slots: int | Iterable[int],
    cap: str | BuildingBlock = "H",
    metal_cap: str | BuildingBlock | None = None,
) -> list[Kind | None]:
    """Take nodes and all their linkers out of a framework.

    The nodes at the other ends of the linkers are capped. Linkers between two
    removed nodes, or between a node and its own copy in the next cell, leave
    nothing behind.

    Parameters
    ----------
    topology : Topology
        Net of the framework.
    bbs : list
        Building blocks by slot, as :meth:`~pormake.assembly.builder.Builder.build`
        takes them and
        :meth:`~pormake.assembly.builder.Builder.make_bbs_by_type` makes them.
    slots : int or iterable of int
        Node slots that are emptied. It does not matter if one is given twice.
        A rod or sheet is taken out as a whole, whichever of its periods is
        named. If it lies on a strand of a net that repeats in three directions,
        ``bbs`` has to hold it on the edges of the strand, too.
    cap : str or BuildingBlock, optional
        What the neighbors get in place of the linker, see :func:`cap_ends`.
    metal_cap : str or BuildingBlock, optional
        What metal atoms get instead of ``cap``. In real crystals this is mostly
        water, the block ``C_water``. The atom that a cap is bonded to decides,
        and :mod:`pormake.blocks.metals` lists the metals. By default there is no
        difference.

    Returns
    -------
    list
        Building blocks by slot.

    Raises
    ------
    ValueError
        If a slot is no node or if no node would be left. In a net with rods or
        sheets, also if a removed node is bonded without a linker to some of its
        neighbors but not to all, or to another removed node.

    Notes
    -----
    Where a node is bonded without a linker, the cap stands in its own place.
    Which of its connection points meets which neighbor shows during the build
    only. Until then, only the number of caps in its slot is right. The same holds
    for ``metal_cap`` next to a node that has both metal atoms and others at its
    ends: the builder puts it where the metal atoms are.
    """
    chosen = _check_slots(topology, bbs, slots, "node")
    endless = [i for i, bb in enumerate(bbs) if isinstance(bb, PeriodicBlock)]
    chosen = whole_rods(topology, endless, chosen)
    result = list(bbs)

    empty = {i for i in topology.edge_indices.tolist() if bbs[i] is None}
    before = {
        i for i in topology.node_indices.tolist() if is_gone(filled(bbs, i))
    }
    removed = before.union(chosen)
    for slot in chosen:
        if why := find_refusal(topology, slot, removed, empty, endless):
            raise ValueError(
                f"Node slot {slot} of {topology.name} {why}. Which ends of the "
                "block those are is not known before the build. Give all edges "
                "of this node linkers"
            )
    # Nodes that were removed before need no cap on the sides that are gone now.
    beside = before.intersection(
        other for i in chosen for other in _beyond(topology, i, empty)
    )
    for slot in sorted(beside.union(chosen)):
        # Without linkers, the caps stand where the node itself was.
        node = filled(result, slot)
        others = _beyond(topology, slot, empty)
        left = [other for other in others if other not in removed]
        ends = range(len(left))
        if len(left) == len(others) == len(topology.neighbor_list[slot]):
            # A rod can have several connection points for each neighbor.
            ends = range(node.n_connection_points)
        usual, metal = cap, metal_cap
        if slot not in chosen:
            assert node.caps is not None
            usual, metal = node.caps.usual, node.caps.metal
            ends = range(len(left))
        old = node.replaces or node
        all_metal = all(
            _ends_in_metal(filled(bbs, other), old) for other in left
        )
        result[slot] = cap_ends(
            node, usual, ends, metal, ends if all_metal else ()
        )
    if all(_is_left_over(filled(result, i)) for i in topology.node_indices):
        raise ValueError(
            f"This would remove every node of {topology.name}. Repeat the net, "
            "for example `topology * (2, 1, 1)`, to have others left"
        )
    for slot in chosen:
        for edge in {n.index for n in topology.neighbor_list[slot]}:
            linker = result[edge]
            if isinstance(linker, PeriodicBlock):
                # It is the same rod that goes on there.
                result[edge] = vacancy(linker)
            elif linker is not None:
                _cap_towards_neighbors(topology, result, edge, cap, metal_cap)
    _warn_of_hydrides(topology, bbs, result)
    return result


def _warn_of_hydrides(
    topology: Topology,
    before: Sequence[Block | None],
    after: Sequence[Block | None],
) -> None:
    """Tell the user where new caps would bind a metal atom with hydrogen.

    A node can have ends of several kinds. Which one gets the cap is not known
    before the build, but an end that had carbon in the middle of a linker is most
    likely carbon itself.
    """
    empty = {i for i in topology.edge_indices.tolist() if after[i] is None}
    metals = set[str]()
    for slot, (old, new) in enumerate(zip(before, after, strict=True)):
        if (
            new is None
            or new is old
            or new.caps is None
            or new.replaces is None
        ):
            continue
        # The builder puts this one on metal atoms, wherever it is now.
        cap = new.caps.metal or new.caps.usual
        if not new.caps.on_metal or "H" not in _end_atoms(cap):
            continue
        beside = (
            _beyond(topology, slot, empty)
            if topology.node_types[slot] >= 0
            else topology.get_edge_ends(slot)[:2]
        )
        for node in beside:
            neighbor = filled(after, node)
            ends = _end_atoms(neighbor)
            missing = _end_atoms(new.replaces)
            found = {
                symbol for symbol in ends if _is_metal_end(symbol, missing)
            }
            if not is_gone(neighbor) and (found == ends or "C" not in missing):
                metals |= found
    if metals:
        logger.warning(
            "Hydrogen is no usual cap for %s, as it makes a hydride. Metal atoms "
            "without a linker mostly bind water: use the block C_water as the cap "
            "for metal atoms (metal_cap).",
            ", ".join(sorted(metals)),
        )


def _end_atoms(block: Block, ends: Sequence[int] | None = None) -> set[str]:
    """Return the elements of the atoms at some or all connection points."""
    anchors = block.anchors if ends is None else block.anchors[ends]
    return {block.atoms.symbols[i] for i in anchors if i >= 0}


def _is_metal_end(symbol: str, before: AbstractSet[str]) -> bool:
    """Return whether an atom needs the cap for metal atoms.

    Tin, lead, mercury and a few others form ordinary bonds to carbon as well. For
    them, the elements that were bonded there ``before`` tell.
    """
    return needs_donor(symbol) or (
        is_metal(atomic_numbers[symbol]) and not before & {"C", "H"}
    )


def _ends_in_metal(block: Block, before: Block) -> bool:
    """Return whether all ends of a block are metal atoms without another one."""
    ends, others = _end_atoms(block), _end_atoms(before)
    return bool(ends) and all(_is_metal_end(end, others) for end in ends)


def whole_rods(
    topology: Topology, endless: Iterable[int], slots: Iterable[int]
) -> list[int]:
    """Return the slots of nodes with those of all periods of rods and sheets.

    Parameters
    ----------
    topology : Topology
        Net of the framework.
    endless : iterable of int
        The slots that hold rods and sheets. If these lie on strands of a net that
        repeats in three directions, the edges of the strands are among them.
    slots : iterable of int
        Some node slots.

    Returns
    -------
    list of int
        In ascending order.
    """
    endless, chosen = set(endless), set(slots)
    waiting = sorted(chosen & endless)
    if waiting and topology.periodicity < 3:
        return sorted(chosen.union(find_all_layers(topology, waiting)))
    # On a net in three directions, a rod lies on nodes and edges in turn.
    for slot in waiting:
        for edge in {n.index for n in topology.neighbor_list[slot]} & endless:
            for node in topology.get_edge_ends(edge)[:2]:
                if node not in chosen:
                    chosen.add(node)
                    waiting.append(node)
    return sorted(chosen)


def _check_slots(
    topology: Topology,
    bbs: Sequence[Block | None],
    slots: int | Iterable[int],
    kind: str,
) -> list[int]:
    """Return slot numbers without repetition, all of the given kind."""
    if len(bbs) != topology.n_slots:
        raise ValueError(
            f"{len(bbs)} building blocks were given for the "
            f"{topology.n_slots} slots of {topology.name}"
        )
    slots = list(slots) if isinstance(slots, Iterable) else [slots]
    if not all(isinstance(slot, Integral) for slot in slots):
        raise ValueError(f"Slots must be whole numbers, not {slots}")
    nodes = set(topology.node_indices.tolist())
    if missing := [i for i in nodes if bbs[i] is None]:
        raise ValueError(f"No building block for node slot {missing[0]}")
    for slot in slots:
        if not 0 <= slot < topology.n_slots:
            raise ValueError(
                f"{topology.name} has the slots 0 to {topology.n_slots - 1}, "
                f"but no {slot}"
            )
        if (slot in nodes) != (kind == "node"):
            found = (
                "a node, not an edge"
                if slot in nodes
                else "an edge, not a node"
            )
            raise ValueError(f"Slot {slot} of {topology.name} is {found}")
    return sorted(set(map(int, slots)))


def find_refusal(
    topology: Topology,
    node: int,
    removed: AbstractSet[int],
    empty: Collection[int],
    endless: Collection[int],
) -> str:
    """Say why a node cannot be left out, in words, which are empty if it can.

    Which of its connection points meets which neighbor is only known once the
    framework is built. :class:`~pormake.assembly.builder.Builder` moves the
    caps of a node to the ends that need one. Next to rods and sheets nothing
    does, so all ends have to get the same.

    Parameters
    ----------
    topology : Topology
        Net of the framework.
    node : int
        Slot of the node.
    removed : set of int
        All nodes that are left out.
    empty : collection of int
        Edge slots without a linker.
    endless : collection of int
        The slots that hold rods and sheets.
    """
    if not endless:
        return ""
    edges = {n.index for n in topology.neighbor_list[node]}
    direct = edges.intersection(empty)
    if not removed.isdisjoint(_beyond(topology, node, direct)):
        return (
            "is bonded without a linker to a node that is removed as well, or "
            "to its own copy. It would need caps on the other sides only"
        )
    if direct and direct != edges:
        return "is bonded to some nodes with a linker and to others without"
    return ""


def _beyond(topology: Topology, node: int, edges: Iterable[int]) -> list[int]:
    """Return the nodes at the other ends of some edges of a node.

    An edge to its own copy counts twice, as it takes two connection points.
    """
    wanted = set(edges)
    others = []
    for neighbor in topology.neighbor_list[node]:
        if neighbor.index in wanted:
            first, second, _ = topology.get_edge_ends(neighbor.index)
            others.append(second if first == node else first)
    return others


def is_gone(block: Block) -> bool:
    """Return whether a block holds nothing but caps and open ends."""
    return block.replaces is not None or _is_left_over(block)


def _is_left_over(block: Block) -> bool:
    """Return whether a block consists of open ends and separate caps only."""
    bonds = block.bonds.reshape(-1, 2)
    links = coo_matrix(
        (np.ones(len(bonds)), bonds.T), shape=(block.n_atoms,) * 2
    )
    _, pieces = connected_components(links, directed=False)
    own = pieces[block.connection_point_indices]
    return len(set(own)) == len(own) > 1


def _cap_towards_neighbors[Kind: Block](
    topology: Topology,
    bbs: list[Kind | None],
    slot: int,
    cap: str | BuildingBlock,
    metal_cap: str | BuildingBlock | None,
) -> None:
    """Replace a linker by caps on the nodes that are there.

    A linker between rods can have several ends on each side. The builder finds
    out which, so only their number counts here.
    """
    first, second, _ = topology.get_edge_ends(slot)
    linker = filled(bbs, slot)
    size, rest = divmod(linker.n_connection_points, 2)
    if rest:
        if is_gone(filled(bbs, first)) or is_gone(filled(bbs, second)):
            raise ValueError(
                f"{linker.name} on edge slot {slot} of {topology.name} has "
                f"{2 * size + 1} connection points. Which of them belong to a "
                "node that is removed is not known before the build"
            )
        both_metal = all(
            _ends_in_metal(filled(bbs, node), linker)
            for node in (first, second)
        )
        ends = range(linker.n_connection_points)
        bbs[slot] = cap_ends(
            linker, cap, ends, metal_cap, ends if both_metal else ()
        )
        return
    # The builder lays the first connection point to the node of lower type. If
    # a permutation says otherwise, it caps the other end.
    if topology.node_types[first] > topology.node_types[second]:
        first, second = second, first
    beyond = [filled(bbs, i) for i in [first] * size + [second] * size]
    bbs[slot] = cap_ends(
        linker,
        cap,
        [end for end, node in enumerate(beyond) if not is_gone(node)],
        metal_cap,
        [
            end
            for end, node in enumerate(beyond)
            if _ends_in_metal(node, linker)
        ],
    )


def _cut_out(block: PeriodicBlock) -> BuildingBlock:
    """Return three periods of a rod or sheet as a finite block.

    The surroundings of a connection point can reach into the next period. Only
    those of the period in the middle are connection points of the result.
    """
    d = block.periodicity
    larger = block.fitted([3] * d, 3 * block.lattice)
    middle = larger.connection_point_indices.reshape(3**d, -1)[3**d // 2]
    kept = larger.atoms.numbers > 0
    kept[middle] = True
    first, second = larger.bonds.T
    distances = larger.atoms.positions[second] - larger.atoms.positions[first]
    inside = np.abs(distances - larger.bond_vectors).max(axis=1) < SAME_VECTOR
    chosen = np.flatnonzero(inside & kept[first] & kept[second])
    atoms = ase.Atoms(larger.atoms.numbers[kept], larger.atoms.positions[kept])
    return BuildingBlock.from_atoms(
        atoms,
        block.name,
        (np.cumsum(kept) - 1)[larger.bonds[chosen]],
        [larger.bond_types[k] for k in chosen],
    )


def _as_block(cap: str | BuildingBlock) -> BuildingBlock:
    """Return a cap as a building block with one connection point."""
    if isinstance(cap, BuildingBlock):
        if cap.n_connection_points != 1:
            raise ValueError(
                f"{cap.name} has {cap.n_connection_points} connection points, "
                "but a cap needs exactly 1"
            )
        return cap
    if not atomic_numbers.get(cap):
        raise ValueError(
            f"{cap!r} is no chemical element. Give a building block with one "
            "connection point for a cap of several atoms"
        )
    atoms = ase.Atoms([cap, "X"], [[_usual_radius(cap), 0, 0], [0, 0, 0]])
    return BuildingBlock.from_atoms(atoms, cap, [(0, 1)])


def _place(
    cap: BuildingBlock, block: BuildingBlock, end: int
) -> NDArray[np.float64]:
    """Return the positions of a cap on one end of a block.

    The bond fixes the axis of the cap. A flat cap in the plane of a flat group
    can still be turned over, any other one by any angle. The place of the old
    block was free, so the cap is turned to where its atoms lie closest to
    those of the block. If several turns are equally good, the first one is
    taken; the frames that they are counted from do not depend on rounding.

    Blocks from crystals are cut in the middle of a bond. If that was one to a
    metal atom, the cap has to be farther away as well, or its bond is too short.
    """
    [start], [normal] = _directions(cap), connection_normals(cap)
    target = connection_normals(block)[end]
    frame = _frame(start, normal)
    axis, up, side = _frame(_directions(block)[end], target)
    is_real = cap.atoms.numbers > 0
    old = block.atoms.positions[block.atoms.numbers > 0]
    body = (cap.atoms.positions - cap.connection_points[0]) @ frame.T
    if (more := _extra_arm(block, end)) > LONG_ARM:
        body[:, 0] += more

    step = 180 if normal.any() and target.any() else TURN_STEP
    placed, misfits = [], []
    for angle in np.radians(np.arange(0, 360, step)):
        turned = [
            axis,
            np.cos(angle) * up + np.sin(angle) * side,
            np.cos(angle) * side - np.sin(angle) * up,
        ]
        placed.append(block.connection_points[end] + body @ turned)
        distances = cdist(placed[-1][is_real], old)
        misfits.append(np.sqrt(np.mean(distances.min(axis=1) ** 2)))
    best: NDArray[np.float64] = placed[
        np.argmax(misfits <= min(misfits) + SAME_MISFIT)
    ]
    return best


def _extra_arm(block: BuildingBlock, end: int) -> float:
    """Return how much farther than usual a connection point is from its atom."""
    anchor = block.anchors[end]
    if anchor < 0:
        return 0.0
    arm = np.linalg.norm(
        block.atoms.positions[anchor] - block.connection_points[end]
    )
    return float(arm) - _usual_radius(block.atoms.symbols[anchor])


def _usual_radius(symbol: str) -> float:
    """Return the distance of an atom from its connection point in the database."""
    return RADII.get(symbol, float(covalent_radii[atomic_numbers[symbol]]))


def _directions(block: BuildingBlock) -> NDArray[np.float64]:
    """Return the direction from every connection point into the block."""
    anchors = block.anchors[:, np.newaxis]
    points = block.connection_points
    inner = np.where(
        anchors >= 0, block.atoms.positions[anchors[:, 0]], block.centroid
    )
    return unit(inner - points)


def _frame(
    direction: NDArray[np.float64], normal: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return a right-handed frame, as rows, that starts with a direction.

    The second row is as close to ``normal`` as possible, or to its opposite: a
    plane has no front, and the sign that comes with it is one of rounding. If
    the normal is parallel to the direction, or zero, an axis takes its place.
    """
    normal = normal - (normal @ direction) * direction
    if np.linalg.norm(normal) < 0.5:
        normal = np.eye(3)[np.argmin(np.abs(direction).round(6))]
        normal = normal - (normal @ direction) * direction
    normal = unit(normal)
    if normal @ REFERENCE < 0:
        normal = -normal
    return np.array([direction, normal, np.cross(direction, normal)])


def _name(caps: Caps) -> str:
    """Return how many caps of which kind there are, in words."""
    counts = Counter(cap.name for cap in caps.each)
    return " and ".join(f"{n} {name}" for name, n in counts.items())


def _check_room(block: Block, caps: Caps, atoms: ase.Atoms) -> None:
    """Raise an error if atoms of two caps are as close as bonded ones."""
    if len(caps.on_metal) < 2:
        return
    radii = covalent_radii[atoms.numbers]
    owner = number_caps(atoms.numbers, caps)
    distances = atoms.get_all_distances(mic=bool(atoms.pbc.any()))
    too_close = distances < BOND_SCALE * (radii + radii[:, np.newaxis])
    if (too_close & (owner != owner[:, np.newaxis])).any():
        raise ValueError(
            f"{block.name} is too short to be replaced by caps ({_name(caps)}): "
            "they would touch"
        )
