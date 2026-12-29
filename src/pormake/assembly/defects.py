"""Take blocks out of a finished framework, and leave everything else where it is.

:func:`~pormake.assembly.capping.remove_linkers` and
:func:`~pormake.assembly.capping.remove_nodes` are for blocks that a builder puts on a net
afterwards. A crystal that was built again, layers that were stacked, or a structure that
was relaxed cannot be built like that. Here the atoms are known: whatever was bonded to a
missing block gets a cap where the bond was, and no atom moves.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import ase
import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock, Caps
from ..blocks.metals import needs_donor
from ..blocks.periodic_block import Block
from ..nets.topology import Topology
from ..platform.ase_values import symbols_of
from ..platform.log import logger
from .cap_places import LONG_ARM, usual_radius
from .capping import (
    as_block,
    cap_ends,
    is_at_metal,
    suit_caps,
    vacancy,
    warn_of_hydrides,
)
from .contacts import CLASH_FRACTION
from .doubts import describe_overlap, measure_contact
from .edge_ends import read_slots
from .framework import Framework
from .owners import blocks_of
from .whole_framework import Cut, Whole, edges_of, inner_ends

# Contacts are equal if they differ by less than this.
SAME_CONTACT = 1e-6


def remove_blocks(
    framework: Framework,
    slots: int | Iterable[int],
    cap: str | BuildingBlock | None = "H",
    metal_cap: str | BuildingBlock | None = None,
) -> Framework:
    """Take blocks out of a finished framework and cap what they were bonded to.

    Works on any framework whose atoms map to slots (see
    :attr:`Framework.atom_slots`): frameworks from the builders, rebuilt
    decomposed crystals, stacked or interpenetrated frameworks, and supercells.
    Remaining atoms are not moved.

    Parameters
    ----------
    framework : Framework
        The whole framework. It is not changed.
    slots : int or iterable of int
        Slots of ``framework.info["topology"]``, as
        :func:`draw_blocks <pormake.assembly.framework_draws.draw_blocks>`
        returns them. Removing a node also removes the linkers attached to it. A
        rod or sheet is removed as a whole, whichever period is named. If a
        block is already missing, its caps are replaced. A site left open by
        ``cap=None`` can be capped later on the returned framework. If the
        framework is copied into a larger cell, cap the site before copying
        or remove the block from the larger cell instead.
    cap : str, BuildingBlock or None, optional
        Cap placed on neighboring atoms in place of the removed block; see
        :func:`~pormake.assembly.capping.cap_ends`. ``None`` leaves their ends
        open. Each cleaved bond receives one cap, except that an atom (such as
        oxygen) bonded to several removed metal atoms receives a single cap. If
        a connection point of the block stands for several bonds, as in a
        chelating linker, only ``None`` is possible.
    metal_cap : str or BuildingBlock, optional
        Cap used for metal atoms instead of ``cap`` (in real crystals this is
        usually water, ``C_water``). By default, metal atoms receive ``cap``.
        Requires ``cap`` not to be ``None``.

    Returns
    -------
    Framework
        The atoms are in the order of the slots, as a builder lists them, and
        folded into the cell. ``info`` still has the net and all of its slots:
        ``info["located_bbs"]`` holds the caps in place of each missing block,
        and ``info["units"]`` (if present) still records the original unit name
        for that slot. ``min_contact`` is recomputed. Other summary values
        remain those of the intact framework, except per-bond and per-slot
        entries, from which removed items are omitted.

    Raises
    ------
    ValueError
        If it is not known which atoms belong to which slot, if a slot does not
        exist or has no block, if no node would remain, if a cap would have to
        close several bonds, if an open site's former bonds are unknown,
        or if there is no room for the caps.
    """
    if cap is None and metal_cap is not None:
        raise ValueError(
            "metal_cap also needs cap, for the atoms that are not metals"
        )
    whole = Whole(framework)
    chosen = whole.spread(_check_slots(framework, slots))
    # Caps on the sides that are gone now have to go as well.
    beside = whole.stand_ins_next_to(chosen)
    if all(
        slot in chosen or whole.is_stand_in[slot]
        for slot in whole.net.node_indices.tolist()
    ):
        raise ValueError(
            f"This would remove every node of {whole.net.name}. Use a larger "
            "cell, for example `pm.make_supercell(framework, (2, 1, 1))`, so "
            "that other nodes remain"
        )
    usual = None
    if cap is not None:
        metal = None if metal_cap is None else as_block(metal_cap)
        usual = Caps(as_block(cap), metal, ())
    result = _without(whole, chosen, beside, usual)
    if "min_contact" in result.info:
        contact = measure_contact(result)
        result.info["min_contact"] = contact
        before = framework.info["min_contact"] - SAME_CONTACT
        if contact < min(CLASH_FRACTION, before):
            logger.warning("%s", describe_overlap(result))
    return result


def _check_slots(framework: Framework, given: int | Iterable[int]) -> list[int]:
    """Return slot numbers without repetition, all of them with a block."""
    net: Topology = framework.info["topology"]
    slots = read_slots(given)
    for slot in slots:
        if not 0 <= slot < net.n_slots:
            raise ValueError(
                f"{net.name} has slots 0 to {net.n_slots - 1}, not {slot}"
            )
        if not blocks_of(framework.info["located_bbs"][slot]):
            raise ValueError(
                f"Slot {slot} of {net.name} is empty: its nodes are bonded to each "
                "other, and there is no block to remove"
            )
    return sorted(set(slots))


@dataclass(frozen=True, eq=False)
class _Closed:
    """What takes the place of a missing block.

    Attributes
    ----------
    block : BuildingBlock or PeriodicBlock
        The caps, where they are next to the placed blocks.
    atoms : ase.Atoms
        The same in the framework, each next to the atom that it is bonded to.
    bonds : list of (int, int)
        Between the atoms of the caps.
    bond_types : list of str
    joints : list of (int, int)
        The number of a cap atom, and the atom that stays which it is bonded to.
    """

    block: Block
    atoms: ase.Atoms
    bonds: list[tuple[int, int]]
    bond_types: list[str]
    joints: list[tuple[int, int]]


def _close(
    whole: Whole, block: Block, cuts: Sequence[Cut], caps: Caps | None
) -> _Closed:
    """Put caps where a block was bonded to atoms that stay, or nothing."""
    if caps is None:
        return _Closed(vacancy(block), ase.Atoms(), [], [], [])
    symbols = symbols_of(whole.framework.atoms)
    ends = {cut.end: cut for cut in cuts}
    points = block.connection_points
    closed = suit_caps(
        cap_ends(block, caps.usual, ends, caps.metal),
        {end: symbols[cut.atom] for end, cut in ends.items()},
    )
    real = np.flatnonzero(closed.atoms.numbers)
    number = np.full(closed.n_atoms, -1)
    number[real] = np.arange(len(real))
    anchors, parts, inner = closed.anchors, closed.parts, inner_ends(closed)
    atoms = closed.atoms[real]
    joints = []
    for end, cut in ends.items():
        anchor = int(anchors[end])
        joints.append((int(number[anchor]), cut.atom))
        # The atom may have moved since it was placed, and the cap goes along.
        move = whole.framework.atoms.positions[cut.atom] - cut.place
        move += inner[end] - closed.atoms.positions[anchor]
        move += _shorten(symbols[cut.atom], cut.place - points[end])
        atoms.positions[parts[real] == parts[anchor]] += move
    inside = [
        (int(number[i]), int(number[j]), kind)
        for (i, j), kind in zip(
            closed.bonds.reshape(-1, 2).tolist(),
            closed.bond_types,
            strict=True,
        )
        if min(number[i], number[j]) >= 0
    ]
    return _Closed(
        closed,
        atoms,
        [(i, j) for i, j, _ in inside],
        [kind for _, _, kind in inside],
        joints,
    )


def _shorten(symbol: str, arm: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return how far a cap has to come closer to the atom that it is bonded to.

    Blocks from crystals are cut in the middle of a bond. That of an oxygen atom to a
    missing metal atom is longer than the one to its cap.

    Parameters
    ----------
    symbol : str
        The element of the atom.
    arm : numpy.ndarray of shape (3,)
        From the connection point to it.
    """
    length = float(np.linalg.norm(arm))
    more = length - usual_radius(symbol)
    if needs_donor(symbol) or more <= LONG_ARM:
        return np.zeros(3)
    return arm * (more / length)


def _spare_donors(
    whole: Whole,
    cuts: Mapping[int, Sequence[Cut]],
    gone: NDArray[np.bool_],
) -> dict[int, list[Cut]]:
    """Leave one bond to each donor atom that was bonded to several metal atoms.

    An oxygen atom between two of them needs one hydrogen atom, not two, and none
    if it has the cap of a block that was missing before.
    """
    symbols = symbols_of(whole.framework.atoms)
    closed = whole.find_capped(gone)
    left: dict[int, list[Cut]] = {}
    for number in sorted(cuts):
        block = whole.blocks[number][1]
        block = block.replaces or block
        own_symbols, anchors = symbols_of(block.atoms), block.anchors
        left[number] = []
        for cut in sorted(cuts[number], key=lambda cut: cut.end):
            was_metal = needs_donor(own_symbols[anchors[cut.end]])
            if was_metal and not needs_donor(symbols[cut.atom]):
                if cut.atom in closed:
                    continue
                closed.add(cut.atom)
            left[number].append(cut)
    return left


def _without(
    whole: Whole, chosen: set[int], beside: set[int], caps: Caps | None
) -> Framework:
    """Return the framework with caps in place of some blocks.

    Parameters
    ----------
    whole : Whole
    chosen : set of int
        The slots of the blocks that are taken out.
    beside : set of int
        Slots with caps on them, which are made again.
    caps : Caps or None
        What the neighbors of the blocks get, ``None`` for nothing.
    """
    framework, taken = whole.framework, sorted(chosen | beside)
    gone = np.isin(whole.owners.slots, taken)
    caps_of = {
        number: caps if slot in chosen or block.caps is None else block.caps
        for number, (slot, block) in enumerate(whole.blocks)
        if slot in taken
    }
    capped = {number for number, own in caps_of.items() if own is not None}
    for number in capped:
        slot, block = whole.blocks[number]
        if (
            block.caps is not None
            and not block.caps.on_metal
            and number not in whole.open_ends
        ):
            raise ValueError(
                f"Cannot cap open slot {slot}: its former bonds are unknown or "
                "a connection point represents several bonds. Remove the block "
                "with the requested caps from the intact framework"
            )
    cuts = whole.find_cuts(gone, capped, caps_of.keys() - capped)
    cuts = _spare_donors(whole, cuts, gone)
    closed = {
        number: _close(
            whole, whole.blocks[number][1], cuts.get(number, []), own
        )
        for number, own in caps_of.items()
    }
    # A slot with no surviving neighbors has a known, empty set of ends.
    for number in capped:
        if not closed[number].joints:
            whole.open_ends[number] = []
    warn_of_hydrides(_find_hydrides(framework, cuts, closed))

    # First the atoms that stay and then all caps, sorted by block at the end.
    kept = np.flatnonzero(~gone)
    atoms = framework.atoms.copy()
    # A constraint names atoms by numbers that change.
    atoms.set_constraint()
    atoms = atoms[kept]
    number_of = np.full(len(gone), -1)
    number_of[kept] = np.arange(len(kept))
    # Every atom comes with the number of its block and its place in there.
    ranks = [np.array([whole.owners.order[kept], whole.block_of[kept]])]
    beside_of = [np.arange(len(gone))[kept]]
    stays = (number_of[whole.bonds] >= 0).all(axis=1)
    bonds = number_of[whole.bonds[stays]].tolist()
    images = whole.images[stays].tolist()
    types = [framework.bond_types[k] for k in np.flatnonzero(stays)]
    for number, one in closed.items():
        n = len(atoms)
        atoms += one.atoms
        m = len(one.atoms)
        ranks.append(np.array([np.arange(m), np.full(m, number)]))
        beside_of.append(_next_to(one))
        bonds += [(n + i, n + j) for i, j in one.bonds]
        bonds += [(int(number_of[atom]), n + i) for i, atom in one.joints]
        types += one.bond_types + ["S"] * len(one.joints)
        images += [(0, 0, 0)] * (len(one.bonds) + len(one.joints))

    order = np.lexsort(np.hstack(ranks))
    return Framework(
        atoms[order],
        np.argsort(order)[np.reshape(bonds, (-1, 2)).astype(int)],
        types,
        info=_describe(
            whole, chosen | beside, closed, np.concatenate(beside_of)[order]
        ),
        wrap=True,
        bond_images=np.reshape(images, (-1, 3)),
    )


def _next_to(one: _Closed) -> NDArray[np.int64]:
    """Return the atom that stays which each atom of some caps belongs to."""
    parts = one.block.parts[one.block.atoms.numbers != 0]
    beside = np.zeros(len(parts), dtype=int)
    for i, atom in one.joints:
        beside[parts == parts[i]] = atom
    return beside


def _describe(
    whole: Whole,
    taken: Collection[int],
    closed: Mapping[int, _Closed],
    sources: NDArray[np.int64],
) -> dict[str, Any]:
    """Return ``info`` for a framework without some blocks.

    Parameters
    ----------
    whole : Whole
    taken : collection of int
        The slots without their blocks.
    closed : dict
        What is there instead, by the number of the block.
    sources : numpy.ndarray of int
        For every atom that one of the whole framework that it is, or that its cap is
        bonded to.
    """
    info = dict(whole.framework.info)
    if whole.open_ends:
        info["_open_ends"] = whole.open_ends
    else:
        info.pop("_open_ends", None)
    located = list(info["located_bbs"])
    there: dict[int, list[Block]] = {}
    for number, one in closed.items():
        there.setdefault(whole.blocks[number][0], []).append(one.block)
    for slot, blocks in there.items():
        is_several = isinstance(located[slot], tuple)
        located[slot] = tuple(blocks) if is_several else blocks[0]
    info["located_bbs"] = located

    if "mirrored" in info:
        info["mirrored"] = tuple(k for k in info["mirrored"] if k not in taken)
    if "strains" in info:
        info["strains"] = {
            slot: strain
            for slot, strain in info["strains"].items()
            if slot not in taken
        }
    # Without a linker, the edges of a missing node are no slots without a block.
    nodes = set(whole.net.node_indices.tolist()).intersection(taken)
    cut = set(taken).union(*(edges_of(whole.net, node) for node in nodes))
    if "twist_residuals" in info:
        info["twist_residuals"] = np.array(info["twist_residuals"])
        info["twist_residuals"][sorted(cut)] = np.nan
    if "junctions" in info:
        info["junctions"] = [
            junction
            for junction in info["junctions"]
            if junction.edge not in cut
        ]
    if "copy_of_atom" in info.get("packing", {}):
        copies = np.asarray(info["packing"]["copy_of_atom"])
        info["packing"] = {**info["packing"], "copy_of_atom": copies[sources]}
    return info


def _find_hydrides(
    framework: Framework,
    cuts: Mapping[int, Sequence[Cut]],
    closed: Mapping[int, _Closed],
) -> set[str]:
    """Return the metals that a cap binds with hydrogen."""
    symbols, metals = symbols_of(framework.atoms), set[str]()
    for number, bonds in cuts.items():
        one = closed[number]
        original = one.block.replaces
        assert original is not None
        metals |= {
            symbols[cut.atom]
            for cut, (i, _) in zip(bonds, one.joints, strict=False)
            if one.atoms.symbols[i] == "H"
            and is_at_metal(symbols[cut.atom], original, cut.end)
        }
    return metals
