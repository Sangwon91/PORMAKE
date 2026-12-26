"""Build structures for the web page and put into words what came out."""

import math
import pickle
import tempfile
from collections.abc import Callable, Mapping, Sequence
from itertools import accumulate
from pathlib import Path
from typing import Any, NamedTuple

from ..assembly.builder import Builder
from ..assembly.contacts import CLASH_FRACTION
from ..assembly.doubts import find_doubts
from ..assembly.framework import Framework
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..nets.topology import Topology
from ..rods_sheets.common_period import MAX_REPEATS
from ..rods_sheets.periodic_builder import (
    N_REFINED,
    PeriodicBuilder,
    PeriodicBuildError,
)
from .messages import Facts, SelectionError, allow_more, collect_warnings
from .packings import count_nets, describe_packing
from .selection import (
    Blocks,
    Selection,
    iter_blocks,
    larger_cell,
    write_cells,
)


def check_size(
    topology: Topology, blocks: Blocks, max_atoms: int, copies: int = 1
) -> None:
    """Refuse structures that would keep the server busy for too long.

    Parameters
    ----------
    topology : Topology
        The net.
    blocks : Blocks
        What goes on it.
    max_atoms : int
        Number of atoms that a structure may have.
    copies : int, optional
        How often the packing repeats what is built.

    Raises
    ------
    pormake.web.messages.SelectionError
        If the structure has too many atoms.
    """
    counts = _count_copies(topology, blocks)
    n_atoms = 0.0
    for i, block in iter_blocks(topology, blocks):
        if block is None:
            continue
        size = block.n_atoms
        if blocks.missing and i in blocks.missing.slots:
            n_cap = max(map(_count_cap_atoms, (blocks.cap, blocks.metal_cap)))
            size = block.n_connection_points * n_cap
        n_atoms += size * counts.get(i, 1)
    total = round(n_atoms * copies)
    if total > max_atoms:
        raise SelectionError(
            f"This structure would have about {total} atoms. The web page "
            f"builds at most {max_atoms}." + allow_more("--max-atoms")
        )


def _count_cap_atoms(cap: str | BuildingBlock | None) -> int:
    """Return how many atoms a cap adds, at least one if it is no block."""
    match cap:
        case BuildingBlock():
            return cap.n_atoms - 1
        case str() | None:
            return 1


def _count_copies(topology: Topology, blocks: Blocks) -> dict[int, float]:
    """Return how many copies of its block a slot takes next to rods or sheets.

    This is an estimate, as only the builder finds out what fits. Slots with
    one copy may be left out.
    """
    if not blocks.are_periodic:
        return {}
    chosen = dict(iter_blocks(topology, blocks))
    endless = {i: b for i, b in chosen.items() if isinstance(b, PeriodicBlock)}
    neighbors = topology.neighbor_list
    counts: dict[int, float] = {}
    if topology.periodicity == 3:
        # What lies on a strand is as long as all of its nodes together ask.
        for i, rod in endless.items():
            bonds = sum(
                1 if linker is None else _n_bonds(linker)
                for linker in (chosen[n.index] for n in neighbors[i])
                if not isinstance(linker, PeriodicBlock)
            )
            is_node = topology.node_types[i] >= 0
            counts[i] = is_node * bonds / rod.n_connection_points
        return counts
    # Rods share their connection points among their neighbors.
    shares = {
        i: rod.n_connection_points / len(neighbors[i])
        for i, rod in endless.items()
    }
    usual = sum(shares.values()) / len(shares)
    repeats, on_edge = 1, {}
    for e in topology.edge_indices.tolist():
        ends = [shares[n.index] for n in neighbors[e] if n.index in shares]
        on_edge[e] = max(ends, default=usual)
        linker = chosen[e]
        if linker is not None:
            counts[e] = max(1, round(on_edge[e] / _n_bonds(linker)))
    for i in topology.node_indices.tolist():
        node = chosen[i]
        if node is None or i in endless:
            continue
        bonds = sum(on_edge[n.index] for n in neighbors[i])
        counts[i] = bonds / node.n_connection_points
        # The period grows until there is a whole number of blocks.
        wanted = [
            n for n in range(1, MAX_REPEATS + 1) if (n * counts[i]).is_integer()
        ]
        repeats = math.lcm(repeats, wanted[0] if wanted else 1)
    return {i: repeats * counts.get(i, 1) for i in chosen}


def _n_bonds(linker: Block) -> float:
    """Return how many bonds a linker has on each side."""
    return linker.n_connection_points / 2


class Built(NamedTuple):
    """What a builder returned, before it is packed.

    Attributes
    ----------
    frameworks : list of Framework
        The structure, or the best ways to join rods or sheets.
    n_found : int
        How many ways the builder found.
    warnings : list of str
        What it warned about.
    """

    frameworks: list[Framework]
    n_found: int
    warnings: list[str]


def build(
    selection: Selection,
    topology: Topology,
    blocks: Blocks,
    max_atoms: int,
    max_arrangements: int | None = None,
) -> Facts:
    """Build a structure, pack it and describe it for the page."""
    try:
        built = _run_builder(selection, topology, blocks, max_atoms)
        return _describe(selection, built, blocks, max_atoms, max_arrangements)
    except SelectionError as error:
        return {"error": str(error), "choices": error.choices}


def build_or_pack(
    selection: Selection,
    topology: Topology,
    blocks: Blocks,
    max_atoms: int,
    kept: bytes | None,
) -> Facts:
    """Do what :func:`build` does, but build only if nothing was kept.

    What was built is the entry ``kept`` of the result, to be passed in next
    time.
    """

    def describe(built: Built) -> Facts:
        return _describe(selection, built, blocks, max_atoms)

    return _with_built(describe, selection, topology, blocks, max_atoms, kept)


def count_room(
    selection: Selection,
    topology: Topology,
    blocks: Blocks,
    max_atoms: int,
    kept: bytes | None,
    arrangement: int,
) -> Facts:
    """Tell how many nets like the structure have room, see :func:`count_nets`.

    ``arrangement`` is the way to join rods or sheets, counted from 1. For the
    others see :func:`build_or_pack`.
    """

    def count(built: Built) -> Facts:
        last = len(built.frameworks)
        framework = built.frameworks[min(arrangement, last) - 1]
        return count_nets(framework)

    return _with_built(count, selection, topology, blocks, max_atoms, kept)


def _with_built(
    task: Callable[[Built], Facts],
    selection: Selection,
    topology: Topology,
    blocks: Blocks,
    max_atoms: int,
    kept: bytes | None,
) -> Facts:
    """Run a task with what was built before, or is built now."""
    new: Facts = {}
    try:
        if kept is None:
            built = _run_builder(selection, topology, blocks, max_atoms)
            new = {"kept": pickle.dumps(built)}
        else:
            built = pickle.loads(kept)
        return task(built) | new
    except SelectionError as error:
        return {"error": str(error), "choices": error.choices} | new


def _run_builder(
    selection: Selection, topology: Topology, blocks: Blocks, max_atoms: int
) -> Built:
    """Place the blocks on the net.

    Raises
    ------
    pormake.web.messages.SelectionError
        If something cannot be taken out, or rods and sheets do not fit.
    """
    # A larger cell must not be in the way of the chosen packing.
    max_enlarged_atoms = min(
        selection.options.max_enlarged_atoms,
        max_atoms // selection.packing.most_copies,
    )
    with collect_warnings() as warnings:
        bbs = blocks.by_slot(topology)
        if blocks.are_periodic:
            options = selection.rods_options()
            options["max_enlarged_atoms"] = max_enlarged_atoms
            try:
                frameworks = PeriodicBuilder().build_all(
                    topology, bbs, **options
                )
            except PeriodicBuildError as error:
                raise SelectionError(
                    f"The build found no structure: {error}."
                ) from error
        else:
            options = selection.builder_options()
            options["max_enlarged_atoms"] = max_enlarged_atoms
            frameworks = [
                Builder().build(
                    topology,
                    bbs,
                    permutations=selection.turns_without(
                        blocks.missing.slots if blocks.missing else ()
                    ),
                    **options,
                )
            ]
    n_shown = _count_shown(frameworks, max_atoms)
    return Built(
        frameworks[:n_shown], len(frameworks), list(dict.fromkeys(warnings))
    )


def _count_shown(frameworks: Sequence[Framework], max_atoms: int) -> int:
    """Return how many structures together are no larger than one may be."""
    totals = accumulate(len(framework.atoms) for framework in frameworks)
    return max(1, sum(total <= max_atoms for total in totals))


def _describe(
    selection: Selection,
    built: Built,
    blocks: Blocks,
    max_atoms: int,
    max_arrangements: int | None = None,
) -> Facts:
    """Pack what was built and put it into words."""
    notes = blocks.missing.notes if blocks.missing else []
    if blocks.are_periodic:
        return _describe_arrangements(
            selection, built, max_atoms, max_arrangements, notes
        )
    [framework] = built.frameworks
    with collect_warnings() as warnings:
        packed = selection.packing.apply(framework, max_atoms)
    return {
        **describe_framework(
            packed,
            selection.title(),
            framework,
            [*notes, *built.warnings, *warnings],
        ),
        **_describe_cells(selection, framework),
        "larger_cell": larger_cell(
            selection.net, framework.info["better_supercell"]
        ),
    }


def _describe_cells(selection: Selection, framework: Framework) -> Facts:
    """Return on how many cells of the net a structure was built."""
    repeats = framework.info["supercell"]
    return {
        "cells": write_cells(selection.net, repeats),
        "is_enlarged": repeats != (1, 1, 1),
    }


def _describe_arrangements(
    selection: Selection,
    built: Built,
    max_atoms: int,
    max_arrangements: int | None,
    notes: list[str],
) -> Facts:
    """Pack and describe every way to join rods or sheets.

    Those without room for the packing are left out, unless all are. ``notes`` are
    warnings to add to those of the builder.
    """
    arrangements: list[Facts] = []
    refusals = []
    # What stands at an arrangement already.
    told: set[str] = set()
    n_shown = _count_shown(
        built.frameworks, max_atoms // selection.packing.most_copies
    )
    for number, framework in enumerate(built.frameworks, 1):
        if len(arrangements) == min(n_shown, max_arrangements or n_shown):
            break
        try:
            with collect_warnings() as warnings:
                packed = selection.packing.apply(framework, max_atoms)
        except SelectionError as error:
            refusals.append(error)
            continue
        doubts = [*find_doubts(packed), *warnings]
        told.update(doubts)
        described = describe_arrangement(
            packed, selection.title(number), doubts, framework
        )
        cells = _describe_cells(selection, framework)
        arrangements.append(described | cells | {"number": number})
    if not arrangements:
        raise refusals[0]
    return {
        "title": selection.title(),
        "warnings": [*(w for w in built.warnings if w not in told), *notes],
        "n_arrangements": built.n_found,
        # The builder follows up no more than this many.
        "may_have_more": built.n_found >= N_REFINED,
        "n_without_room": len(refusals),
        "arrangements": arrangements,
    }


def _describe_atoms(packed: Framework, framework: Framework) -> Facts:
    """Return what is in a cell, and on which slots of the chosen net.

    ``owners`` holds the slot of every atom, or nothing if the packing has
    taken the cell apart. If the builder took several cells of the net, their
    slots follow one after the other.
    """
    n_slots = framework.info["topology"].n_slots
    owners = []
    if packed is framework:
        owners = framework.atom_slots.tolist()
    elif (
        packed.info["topology"].n_slots
        == packed.info["packing"]["copies"] * n_slots
    ):
        # One copy after the other has all slots of the net.
        owners = (packed.atom_slots % n_slots).tolist()
    return {
        "n_atoms": len(packed.atoms),
        "mass": _total_mass(packed),
        "formula": packed.atoms.get_chemical_formula(),
        "charge": _total_charge(packed),
        "owners": owners,
        "slots": _describe_slots(framework),
    }


def _total_mass(framework: Framework) -> float:
    """Return the mass of a cell in atomic mass units."""
    return round(float(framework.atoms.get_masses().sum()), 3)


def _total_charge(framework: Framework) -> float | None:
    """Return the sum of the partial charges, ``None`` without any."""
    charges = framework.atoms.get_initial_charges()
    # Adding 0 turns -0.0 into 0.0.
    return round(float(charges.sum()), 4) + 0.0 if charges.any() else None


def describe_arrangement(
    framework: Framework,
    title: str,
    warnings: list[str],
    unpacked: Framework | None = None,
) -> Facts:
    """Return the CIF text and the fit of one way to join rods or sheets.

    ``unpacked`` is what the builder returned, if that was packed afterwards.
    """
    info = framework.info
    return {
        "title": title,
        "cif": _cif_text(framework, title),
        "packing": describe_packing(framework),
        **_describe_atoms(framework, unpacked or framework),
        "cell": framework.atoms.cell.cellpar().round(3).tolist(),
        "max_joint_length": round(float(info["max_joint_length"]), 3),
        "max_gap": round(float(info["max_gap"]), 4),
        "max_bend": round(float(info["max_bend"]), 2),
        **_describe_contacts(info),
        "max_twist": _finite(info["max_twist"]),
        "strain": round(
            max(map(abs, info["strains"].values()), default=0.0), 5
        ),
        "relax_obj": round(float(info["relax_obj"]), 4),
        "max_rmsd": round(float(info["max_rmsd"]), 4),
        "mean_rmsd": round(float(info["mean_rmsd"]), 4),
        "warnings": warnings,
    }


def describe_alone(
    framework: Framework, title: str, warnings: list[str]
) -> Facts:
    """Describe a structure that was not built from a selection.

    ``warnings`` are those of the builder.
    """
    if "junctions" not in framework.info:
        described = describe_framework(framework, title, warnings=warnings)
        return described | {"larger_cell": None}
    doubts = find_doubts(framework)
    arrangement = describe_arrangement(framework, title, doubts)
    return {
        "title": title,
        "warnings": [w for w in warnings if w not in doubts],
        "n_arrangements": 1,
        "may_have_more": False,
        "n_without_room": 0,
        "arrangements": [arrangement | {"number": 1}],
    }


def _describe_contacts(info: Mapping[str, Any]) -> Facts:
    """Return how close atoms come and which blocks are mirrored.

    Builder does not tell this in every version.
    """
    described: Facts = {}
    if "min_contact" in info:
        contact = float(info["min_contact"])
        # Atoms that are far apart from all others have no contact.
        described["min_contact"] = _finite(contact, 4)
        described["overlaps"] = contact < CLASH_FRACTION
    if "mirrored" in info:
        held = [info["located_bbs"][slot] for slot in info["mirrored"]]
        described["mirrored"] = sorted(
            {
                block.name
                for blocks in held
                for block in (blocks if isinstance(blocks, tuple) else [blocks])
            }
        )
    return described


def _describe_settling(info: Mapping[str, Any]) -> Facts:
    """Return whether the blocks settled and what it did to their bonds."""
    return {
        "settled": bool(info["settled"]),
        "settled_symmetry": info["settled_symmetry"],
        "joint_strain": _finite(info["strain"], 4),
        "joint_strain_before": _finite(info["strain_before"], 4),
        "folded": bool(info["folded"]),
    }


def _describe_exact_blocks(info: Mapping[str, Any]) -> list[Facts]:
    """Return the point groups of blocks that were made symmetric for it."""
    return [
        {"block": name, "group": group, "shift": _finite(shift, 3)}
        for name, (group, shift) in sorted(info["symmetrized"].items())
    ]


def describe_framework(
    framework: Framework,
    title: str,
    unpacked: Framework | None = None,
    warnings: Sequence[str] = (),
) -> Facts:
    """Return the CIF text of a structure and the facts to judge it by.

    ``unpacked`` is what the builder returned, if that was packed afterwards.
    """
    return {
        "title": title,
        "cif": _cif_text(framework, title),
        "packing": describe_packing(framework),
        **_describe_atoms(framework, unpacked or framework),
        "cell": framework.atoms.cell.cellpar().round(3).tolist(),
        "max_rmsd": round(float(framework.info["max_rmsd"]), 4),
        "mean_rmsd": round(float(framework.info["mean_rmsd"]), 4),
        "max_joint_length": round(float(framework.info["max_joint_length"]), 3),
        "relax_obj": round(float(framework.info["relax_obj"]), 4),
        "max_twist": _finite(framework.info["max_twist"]),
        "mean_twist": _finite(framework.info["mean_twist"]),
        **_describe_settling(framework.info),
        "exact_blocks": _describe_exact_blocks(framework.info),
        **_describe_contacts(framework.info),
        "warnings": list(warnings),
    }


def _describe_slots(framework: Framework) -> list[Facts]:
    """Return which block every slot got and how it was put there."""
    info = framework.info
    net = info["topology"]
    units = info.get("units")
    turns = info.get("permutations")
    twists = info.get("twist_residuals")
    described: list[Facts] = []
    for i, block in enumerate(info["located_bbs"]):
        copies = block if isinstance(block, tuple) else (block,)
        entry: Facts = {
            "slot": i,
            "type": int(net.node_types[i]),
            "block": None if copies[0] is None else copies[0].name,
        }
        if units is not None and units[i] is not None:
            names = units[i] if isinstance(units[i], tuple) else [units[i]]
            entry["unit"] = ", ".join(names)
        if turns is not None and turns[i] is not None:
            entry["turn"] = [int(n) for n in turns[i]]
        if twists is not None and net.node_types[i] < 0:
            entry["twists"] = [_finite(value) for value in twists[i]]
        described.append(entry)
    return described


def _finite(value: float, digits: int = 2) -> float | None:
    """Return a rounded number, or ``None`` for what JSON cannot express."""
    return round(float(value), digits) if math.isfinite(value) else None


def _cif_text(framework: Framework, title: str) -> str:
    """Return what the CIF file of a structure contains."""
    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        path = Path(directory) / f"{title}.cif"
        framework.write_cif(path)
        return path.read_text(encoding="utf-8")
