"""Build structures for the web page and put into words what came out."""

import math
import pickle
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from ..assembly.builder import MAX_ENLARGED_ATOMS, Builder
from ..assembly.contacts import CLASH_FRACTION
from ..assembly.framework import Framework
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import PeriodicBlock
from ..nets.topology import Topology
from ..rods_sheets.common_period import MAX_REPEATS
from ..rods_sheets.periodic_builder import (
    N_REFINED,
    PeriodicBuilder,
    PeriodicBuildError,
    find_doubts,
)
from .blocks import Block
from .messages import SelectionError, allow_more, collect_warnings
from .packings import count_nets, describe_packing
from .selection import (
    MIRROR,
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
    n_atoms = 0
    for i, block in iter_blocks(topology, blocks):
        if block is None:
            continue
        size = block.n_atoms
        if blocks.missing and i in blocks.missing.slots:
            cap = blocks.cap
            n_cap = cap.n_atoms - 1 if isinstance(cap, BuildingBlock) else 1
            size = block.n_connection_points * n_cap
        n_atoms += size * counts.get(i, 1)
    n_atoms = round(n_atoms * copies)
    if n_atoms > max_atoms:
        raise SelectionError(
            f"This structure would have about {n_atoms} atoms. The web page "
            f"builds at most {max_atoms}." + allow_more("--max-atoms")
        )


def _count_copies(topology: Topology, blocks: Blocks) -> dict[int, float]:
    """Return how many copies of its block a slot takes next to rods or sheets.

    This is an estimate, as only the builder finds out what fits. Slots with
    one copy may be left out.
    """
    if not blocks.are_periodic:
        return {}
    chosen = dict(iter_blocks(topology, blocks))
    endless = {i for i, b in chosen.items() if isinstance(b, PeriodicBlock)}
    neighbors = topology.neighbor_list
    counts = {}
    if topology.periodicity == 3:
        # What lies on a strand is as long as all of its nodes together ask.
        for i in endless:
            bonds = sum(
                1 if chosen[n.index] is None else _n_bonds(chosen[n.index])
                for n in neighbors[i]
                if n.index not in endless
            )
            is_node = topology.node_types[i] >= 0
            counts[i] = is_node * bonds / chosen[i].n_connection_points
        return counts
    # Rods share their connection points among their neighbors.
    shares = {
        i: chosen[i].n_connection_points / len(neighbors[i]) for i in endless
    }
    usual = sum(shares.values()) / len(shares)
    repeats, on_edge = 1, {}
    for e in topology.edge_indices.tolist():
        ends = [shares[n.index] for n in neighbors[e] if n.index in shares]
        on_edge[e] = max(ends, default=usual)
        if chosen[e] is not None:
            counts[e] = max(1, round(on_edge[e] / _n_bonds(chosen[e])))
    for i in set(topology.node_indices.tolist()) - endless:
        bonds = sum(on_edge[n.index] for n in neighbors[i])
        counts[i] = bonds / chosen[i].n_connection_points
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
) -> dict:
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
) -> dict:
    """Do what :func:`build` does, but build only if nothing was kept.

    What was built is the entry ``kept`` of the result, to be passed in next
    time.
    """

    def describe(built):
        return _describe(selection, built, blocks, max_atoms)

    return _with_built(describe, selection, topology, blocks, max_atoms, kept)


def count_room(
    selection: Selection,
    topology: Topology,
    blocks: Blocks,
    max_atoms: int,
    kept: bytes | None,
    arrangement: int,
) -> dict:
    """Tell as ``room_for`` how many nets like the structure have room.

    ``arrangement`` is the way to join rods or sheets, counted from 1. For the
    others see :func:`build_or_pack`.
    """

    def count(built):
        last = len(built.frameworks)
        framework = built.frameworks[min(arrangement, last) - 1]
        return {"room_for": count_nets(framework)}

    return _with_built(count, selection, topology, blocks, max_atoms, kept)


def _with_built(
    task: Callable[[Built], dict],
    selection: Selection,
    topology: Topology,
    blocks: Blocks,
    max_atoms: int,
    kept: bytes | None,
) -> dict:
    """Run a task with what was built before, or is built now."""
    new = {}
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
    with collect_warnings() as warnings:
        bbs = blocks.by_slot(topology)
        if blocks.are_periodic:
            try:
                frameworks = PeriodicBuilder().build_all(
                    topology, bbs, mirror=MIRROR[selection.mirror]
                )
            except PeriodicBuildError as error:
                raise SelectionError(
                    f"The build found no structure: {error}."
                ) from error
        else:
            options = selection.builder_options()
            # A larger cell must not be in the way of the chosen packing.
            options["max_enlarged_atoms"] = min(
                options.get("max_enlarged_atoms", MAX_ENLARGED_ATOMS),
                max_atoms // selection.packing.most_copies,
            )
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
    # Together they are no larger than the largest single structure.
    n_shown = max(1, max_atoms // len(frameworks[0].atoms))
    return Built(
        frameworks[:n_shown], len(frameworks), list(dict.fromkeys(warnings))
    )


def _describe(
    selection: Selection,
    built: Built,
    blocks: Blocks,
    max_atoms: int,
    max_arrangements: int | None = None,
) -> dict:
    """Pack what was built and put it into words."""
    if blocks.are_periodic:
        described = _describe_arrangements(
            selection, built, max_atoms, max_arrangements
        )
        if blocks.missing:
            described["warnings"] += blocks.missing.notes
        return described
    [framework] = built.frameworks
    with collect_warnings() as warnings:
        packed = selection.packing.apply(framework, max_atoms)
    result = describe_framework(packed, selection.title(), framework)
    repeats = framework.info["supercell"]
    result["cells"] = write_cells(selection.net, repeats)
    result["is_enlarged"] = repeats != (1, 1, 1)
    result["larger_cell"] = larger_cell(
        selection.net, framework.info["better_supercell"]
    )
    notes = blocks.missing.notes if blocks.missing else []
    result["warnings"] += [*notes, *built.warnings, *warnings]
    return result


def _describe_arrangements(
    selection: Selection,
    built: Built,
    max_atoms: int,
    max_arrangements: int | None,
) -> dict:
    """Pack and describe every way to join rods or sheets.

    Those without room for the packing are left out, unless all are.
    """
    shown, arrangements, refusals = [], [], []
    n_atoms = len(built.frameworks[0].atoms) * selection.packing.most_copies
    n_shown = max(1, max_atoms // n_atoms)
    for number, framework in enumerate(built.frameworks, 1):
        if len(arrangements) == min(n_shown, max_arrangements or n_shown):
            break
        try:
            with collect_warnings() as warnings:
                packed = selection.packing.apply(framework, max_atoms)
        except SelectionError as error:
            refusals.append(error)
            continue
        title = selection.title(number)
        described = describe_arrangement(packed, title) | {"number": number}
        described["warnings"] += warnings
        arrangements.append(described)
        shown.append((packed, framework))
    if not shown:
        raise refusals[0]
    # What the builder says of the best arrangement stands there already.
    told = {w for each in arrangements for w in each["warnings"]}
    return {
        "title": selection.title(),
        **_describe_atoms(*shown[0]),
        "warnings": [w for w in built.warnings if w not in told],
        "n_arrangements": built.n_found,
        # The builder follows up no more than this many.
        "may_have_more": built.n_found >= N_REFINED,
        "n_without_room": len(refusals),
        "arrangements": arrangements,
    }


def _describe_atoms(packed: Framework, framework: Framework) -> dict:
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


def describe_arrangement(framework: Framework, title: str) -> dict:
    """Return the CIF text and the fit of one way to join rods or sheets."""
    info = framework.info
    return {
        "title": title,
        "cif": _cif_text(framework, title),
        "packing": describe_packing(framework),
        "cell": framework.atoms.cell.cellpar().round(3).tolist(),
        "max_gap": round(float(info["max_gap"]), 4),
        "max_bend": round(float(info["max_bend"]), 2),
        **_describe_contacts(info),
        "max_twist": _finite(info["max_twist"]),
        "strain": round(max(map(abs, info["strains"].values())), 5),
        "relax_obj": round(float(info["relax_obj"]), 4),
        "max_rmsd": round(float(info["max_rmsd"]), 4),
        "mean_rmsd": round(float(info["mean_rmsd"]), 4),
        "warnings": find_doubts(framework),
    }


def describe_alone(framework: Framework, title: str) -> dict:
    """Describe a structure that was not built from a selection."""
    if "junctions" not in framework.info:
        described = describe_framework(framework, title)
        return described | {"larger_cell": None}
    arrangement = describe_arrangement(framework, title) | {"number": 1}
    return {
        "title": title,
        **_describe_atoms(framework, framework),
        "warnings": [],
        "n_arrangements": 1,
        "may_have_more": False,
        "n_without_room": 0,
        "arrangements": [arrangement],
    }


def _describe_contacts(info: dict) -> dict:
    """Return how close atoms come and which blocks are mirrored.

    Builder does not tell this in every version.
    """
    described = {}
    if "min_contact" in info:
        contact = float(info["min_contact"])
        # Atoms that are far apart from all others have no contact.
        described["min_contact"] = _finite(contact, 4)
        described["overlaps"] = contact < CLASH_FRACTION
    if "mirrored" in info:
        described["mirrored"] = sorted(
            {info["located_bbs"][i].name for i in info["mirrored"]}
        )
    return described


def _describe_settling(info: dict) -> dict:
    """Return whether the blocks settled and what it did to their bonds."""
    return {
        "settled": bool(info["settled"]),
        "settled_symmetry": info["settled_symmetry"],
        "joint_strain": _finite(info["strain"], 4),
        "joint_strain_before": _finite(info["strain_before"], 4),
        "folded": bool(info["folded"]),
    }


def _describe_exact_blocks(info: dict) -> list[dict]:
    """Return the point groups of blocks that were made symmetric for it."""
    return [
        {"block": name, "group": group, "shift": _finite(shift, 3)}
        for name, (group, shift) in sorted(info["symmetrized"].items())
    ]


def describe_framework(
    framework: Framework, title: str, unpacked: Framework | None = None
) -> dict:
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
        "warnings": [],
    }


def _describe_slots(framework: Framework) -> list[dict]:
    """Return which block every slot got and how it was put there."""
    info = framework.info
    net = info["topology"]
    turns = info.get("permutations")
    twists = info.get("twist_residuals")
    described = []
    for i, block in enumerate(info["located_bbs"]):
        copies = block if isinstance(block, tuple) else (block,)
        entry = {
            "slot": i,
            "type": int(net.node_types[i]),
            "block": None if copies[0] is None else copies[0].name,
        }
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
