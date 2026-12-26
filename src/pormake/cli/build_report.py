"""What ``pormake build`` prints about a finished structure."""

import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..assembly.framework import Framework
    from ..web.defects import Missing
    from ..web.selection import Blocks, Selection


def print_report(
    framework: "Framework",
    selection: "Selection",
    blocks: "Blocks",
    *,
    path: Path,
    larger: str | None,
    arrangement: int,
    n_found: int,
) -> None:
    """Print what was built, and what to look at before using it.

    Parameters
    ----------
    framework : pormake.assembly.framework.Framework
        The finished structure.
    selection : pormake.web.selection.Selection
        What was asked for.
    blocks : pormake.web.selection.Blocks
        The building blocks that this meant.
    path : pathlib.Path
        The file that was written.
    larger : str or None
        A supercell in which the blocks may arrange better.
    arrangement, n_found : int
        Which of the ways to join rods or sheets this is, and how many there are.
    """
    from ..platform.cif import cif_path
    from ..web.selection import write_cells

    cell = framework.atoms.cell.cellpar()
    print(f"Wrote {cif_path(path)}")
    print(
        f"  atoms: {len(framework.atoms)} "
        f"({framework.atoms.get_chemical_formula()})"
    )
    print(
        "  cell:  {:.2f} {:.2f} {:.2f} Å, {:.1f} {:.1f} {:.1f}°".format(*cell)
    )
    repeats = framework.info.get("supercell", (1, 1, 1))
    if repeats != (1, 1, 1):
        print(
            f"  built on {write_cells(selection.net, repeats)} cells of the "
            "net, as the blocks arrange better there"
        )
    if blocks.missing:
        _report_missing(blocks.missing, math.prod(repeats))
    if selection.packing:
        _report_packing(framework)
    if blocks.are_periodic:
        _report_arrangement(framework, arrangement, n_found)
        return
    worst = framework.info["max_rmsd"]
    print(f"  RMSD:  {framework.info['mean_rmsd']:.3f} mean, {worst:.3f} max")
    print(f"  {_describe_joints(framework)}")
    _report_settled(framework.info)
    _report_symmetrized(framework.info)
    if "min_contact" in framework.info:
        print(f"  {_describe_contact(framework)}")
    _report_mirrored(framework)
    if larger:
        print(
            "  Neighboring blocks may arrange better in a larger cell. To "
            f"compare, add\n  --supercell {larger}"
        )


def _report_packing(framework: "Framework") -> None:
    """Print how the structure was packed."""
    from ..web.packings import name_pieces

    packing = framework.info["packing"]
    print(f"  packing: {packing['summary']}")
    if packing.get("slip"):
        print(
            f"  each layer slips by {packing['slip']:.2f} Å, "
            f"{packing['direction']:.0f}° from a"
        )
    if packing["room"] < math.inf:
        print(
            f"  closest atoms of different {name_pieces(packing['kind'])}: "
            f"{100 * packing['room']:.0f}% of the van der Waals distance"
        )


def _report_missing(missing: "Missing", n_repeats: int) -> None:
    """Print what was left out, in each repeat of the chosen net."""
    from ..web.defects import is_node_type
    from ..web.nets import format_edge_type

    each = f", in each of {n_repeats} repeats" if n_repeats > 1 else ""
    if chosen := [*missing.nodes, *missing.linkers]:
        print(f"  left out: slots {', '.join(map(str, chosen))}{each}")
    for place_type, slots in missing.drawn.items():
        what = "nodes of" if is_node_type(place_type) else "linkers of edge"
        print(
            f"  left out: {missing.counts[place_type]} of "
            f"{missing.pools[place_type]} {what} type "
            f"{format_edge_type(place_type)}"
            + (f", slots {', '.join(map(str, slots))}" if slots else "")
            + each
        )
    for note in missing.notes:
        print(f"pormake: warning: {note}", file=sys.stderr)


def _describe_contact(framework: "Framework") -> str:
    """Say how close atoms come that are not bonded."""
    contact = framework.info["min_contact"]
    return f"closest contact {100 * contact:.0f}% of the van der Waals distance"


def _report_settled(info: dict[str, Any]) -> None:
    """Print what the blocks gained when they settled, if they did."""
    if info["settled"]:
        print(
            f"  blocks settled: strain per bond between them "
            f"{info['strain_before']:.2f} -> {info['strain']:.2f}"
        )


def _report_symmetrized(info: dict[str, Any]) -> None:
    """Print the point groups of blocks that were made symmetric, if any."""
    for name, (group, shift) in sorted(info["symmetrized"].items()):
        print(
            f"  {name} is exactly {group}: atoms moved by up to {shift:.2f} Å"
        )


def _describe_joints(framework: "Framework") -> str:
    """Tell how long the bonds between blocks are."""
    longest = framework.info["max_joint_length"]
    return f"bonds between blocks: at most {longest:.2f} Å"


def _report_mirrored(framework: "Framework") -> None:
    """Print which blocks were placed as their mirror images, if any."""
    info = framework.info
    mirrored = {info["located_bbs"][i].name for i in info.get("mirrored", ())}
    if mirrored:
        print(f"  contains mirror images of {', '.join(sorted(mirrored))}")


def _report_arrangement(
    framework: "Framework", number: int, n_found: int
) -> None:
    """Print how well rods or sheets fit together."""
    from ..assembly.doubts import find_doubts

    info = framework.info
    print(
        f"  fit:   gap {info['max_gap']:.2f} Å, bend {info['max_bend']:.1f}°, "
        f"{_describe_contact(framework)}"
    )
    print(f"  {_describe_joints(framework)}")
    _report_mirrored(framework)
    if n_found > 1:
        print(
            f"  arrangement {number} of {n_found}, best first; choose with "
            "--arrangement"
        )
    # The builder has already said what is wrong with the first one.
    for doubt in find_doubts(framework) if number > 1 else []:
        print(f"pormake: warning: {doubt}", file=sys.stderr)
