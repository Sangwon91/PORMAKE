"""Build structures for the web page and put into words what came out."""

import math
import tempfile
from pathlib import Path

import numpy as np

from ..builder import Builder
from ..building_block import BuildingBlock
from ..contacts import CLASH_FRACTION
from ..framework import Framework
from ..periodic_builder import (
    N_REFINED,
    PeriodicBuilder,
    PeriodicBuildError,
    find_doubts,
)
from ..topology import Topology
from .blocks import GOOD_FIT, Block
from .messages import SelectionError, allow_more, collect_warnings
from .nets import node_coordination
from .selection import (
    MIRROR,
    Blocks,
    Selection,
    iter_blocks,
    larger_cell,
)


def check_size(topology: Topology, blocks: Blocks, max_atoms: int) -> None:
    """Refuse structures that would keep the server busy for too long.

    Raises
    ------
    pormake.web.messages.SelectionError
        If the structure has too many atoms.
    """
    coordination = node_coordination(topology)
    ends = topology.edge_types.tolist()
    n_atoms = 0
    for i, block in iter_blocks(topology, blocks):
        if block is None:
            continue
        if blocks.missing and i in blocks.missing.slots:
            cap = blocks.cap
            n_cap = cap.n_atoms - 1 if isinstance(cap, BuildingBlock) else 1
            n_atoms += block.n_connection_points * n_cap
            continue
        copies = 1
        if topology.node_types[i] < 0:
            node_type = ends[i][0]
            copies = _count_linkers(
                blocks.nodes[node_type], coordination[node_type], block
            )
        n_atoms += block.n_atoms * copies
    if n_atoms > max_atoms:
        raise SelectionError(
            f"This structure would have about {n_atoms} atoms. The web page "
            f"builds at most {max_atoms}." + allow_more("--max-atoms")
        )


def _count_linkers(node: Block, neighbors: int, linker: Block) -> int:
    """Return how many linkers one edge takes, one if the node is finite."""
    points = node.n_connection_points / neighbors
    return max(1, round(points / (linker.n_connection_points / 2)))


def build(
    selection: Selection,
    topology: Topology,
    blocks: Blocks,
    max_atoms: int,
    max_arrangements: int | None = None,
) -> dict:
    """Build a structure and describe it for the page."""
    with collect_warnings() as warnings:
        try:
            bbs = blocks.by_slot(topology)
        except SelectionError as error:
            return {"error": str(error)}
        if blocks.are_periodic:
            result = _build_periodic(
                selection, topology, bbs, max_atoms, max_arrangements
            )
        else:
            framework = Builder().build(
                topology,
                bbs,
                permutations=selection.turns_without(
                    blocks.missing.slots if blocks.missing else ()
                ),
                **selection.builder_options(),
            )
            result = describe_framework(framework, selection.title())
            result["larger_cell"] = larger_cell(
                selection.net, framework.info["better_supercell"]
            )
    if "error" not in result:
        # What the builder says of the best arrangement stands there already.
        arrangements = result.get("arrangements", [])
        told = {w for each in arrangements for w in each["warnings"]}
        result["warnings"] += [
            w for w in dict.fromkeys(warnings) if w not in told
        ]
    return result


def _build_periodic(
    selection: Selection,
    topology: Topology,
    bbs: list,
    max_atoms: int,
    max_arrangements: int | None,
) -> dict:
    """Join rods or sheets in every way that fits."""
    try:
        frameworks = PeriodicBuilder().build_all(
            topology, bbs, mirror=MIRROR[selection.mirror]
        )
    except PeriodicBuildError as error:
        return {"error": f"The build found no structure: {error}."}
    # Together they are no larger than the largest single structure.
    n_atoms = len(frameworks[0].atoms)
    shown = frameworks[: max(1, max_atoms // n_atoms)][:max_arrangements]
    return {
        "title": selection.title(),
        "n_atoms": n_atoms,
        "mass": _total_mass(frameworks[0]),
        "formula": frameworks[0].atoms.get_chemical_formula(),
        "charge": _total_charge(frameworks[0]),
        "owners": list_owners(frameworks[0]),
        "slots": _describe_slots(frameworks[0]),
        "warnings": [],
        "n_arrangements": len(frameworks),
        # The builder follows up no more than this many.
        "may_have_more": len(frameworks) >= N_REFINED,
        "arrangements": [
            describe_arrangement(framework, selection.title(i))
            for i, framework in enumerate(shown, 1)
        ],
    }


def list_owners(framework: Framework) -> list[int]:
    """Return the slot that every atom of a structure belongs to.

    Builders put the blocks of the nodes first in one case and go by the
    number of the slot in the other.
    """
    info = framework.info
    net, placed = info["topology"], info["located_bbs"]
    if "junctions" in info:
        slots = [*net.node_indices.tolist(), *net.edge_indices.tolist()]
    else:
        slots = range(net.n_slots)
    owners = []
    for i in slots:
        block = placed[i]
        # One edge between rods or sheets takes several linkers.
        copies = block if isinstance(block, tuple) else [block]
        n_atoms = sum(
            np.count_nonzero(copy.atoms.numbers)
            for copy in copies
            if copy is not None
        )
        owners += [i] * n_atoms
    return owners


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


def describe_framework(framework: Framework, title: str) -> dict:
    """Return the CIF text of a structure and the facts to judge it by."""
    worst = float(framework.info["max_rmsd"])
    warnings = []
    if worst > GOOD_FIT:
        warnings.append(
            f"At least one node fits its building block poorly (RMSD "
            f"{worst:.2f}). Above {GOOD_FIT} structures are often "
            "distorted. Choose a block with a better fit."
        )
    return {
        "title": title,
        "cif": _cif_text(framework, title),
        "n_atoms": len(framework.atoms),
        "mass": _total_mass(framework),
        "formula": framework.atoms.get_chemical_formula(),
        "cell": framework.atoms.cell.cellpar().round(3).tolist(),
        "max_rmsd": round(worst, 4),
        "mean_rmsd": round(float(framework.info["mean_rmsd"]), 4),
        "max_joint_length": round(float(framework.info["max_joint_length"]), 3),
        "relax_obj": round(float(framework.info["relax_obj"]), 4),
        "max_twist": _finite(framework.info["max_twist"]),
        "mean_twist": _finite(framework.info["mean_twist"]),
        **_describe_contacts(framework.info),
        "charge": _total_charge(framework),
        "owners": list_owners(framework),
        "slots": _describe_slots(framework),
        "warnings": warnings,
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
