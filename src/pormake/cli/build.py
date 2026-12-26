"""``pormake build``: build a structure and write it as CIF."""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from . import arguments
from .build_report import print_report
from .messages import UsageError, explain, show_only_warnings

if TYPE_CHECKING:
    from ..assembly.framework import Framework
    from ..blocks.building_block import BuildingBlock
    from ..blocks.periodic_block import PeriodicBlock
    from ..nets.topology import Topology
    from ..web.defects import Defects, PlaceType
    from ..web.packings import Packing
    from ..web.selection import Selection


def add_to(commands: arguments.Commands) -> None:
    """Describe ``pormake build`` and its options to the parser of the commands."""
    build = commands.add_parser(
        "build",
        help="build a structure and write it as CIF",
        description="Build a structure and write it as CIF. A BLOCK is the "
        "name of a building block in the database, of a bundled rod or sheet, "
        "or a file ending in .xyz.",
    )
    build.add_argument(
        "topology",
        metavar="NET",
        help="name of the net: a layer such as hcb for rods, stack for sheets",
    )
    build.add_argument(
        "-n",
        "--node",
        metavar="TYPE=BLOCK",
        action="append",
        default=[],
        help="building block for a node type, such as 0=N10; every node type "
        "needs one",
    )
    build.add_argument(
        "-e",
        "--edge",
        metavar="TYPE=BLOCK",
        action="append",
        default=[],
        help="linker for an edge type, such as 0-1=E41; edges without one "
        "join their nodes directly",
    )
    build.add_argument(
        "-s",
        "--supercell",
        metavar="N",
        default="1",
        help="repeat the cell of the net first, such as 2 or 2x2x1",
    )
    build.add_argument(
        "--max-enlarged-atoms",
        metavar="N",
        type=arguments.seed,
        default=5000,
        help="repeat the cell as often as the blocks need it to arrange "
        "clearly better, unless it gets more atoms than this; 0 never does "
        "(default: %(default)s)",
    )
    build.add_argument(
        "--remove",
        metavar="SLOT,...",
        action="append",
        default=[],
        help="leave out the linkers or nodes with these numbers, such as "
        "5,12, and close what they leave open; a node takes its linkers "
        "along. 'pormake topology NET' lists the slots of one cell",
    )
    build.add_argument(
        "--remove-linkers",
        metavar="TYPE=AMOUNT",
        action="append",
        default=[],
        help="leave out linkers of an edge type at random, such as 0-1=10%% "
        "or 0-1=5; types with the same share are rounded together",
    )
    build.add_argument(
        "--remove-nodes",
        metavar="TYPE=AMOUNT",
        action="append",
        default=[],
        help="leave out nodes of a type at random, such as 0=10%% or 0=5, with "
        "their linkers; a rod or sheet counts as one",
    )
    build.add_argument(
        "--seed",
        metavar="N",
        type=arguments.seed,
        default=1,
        help="another number draws other linkers and nodes, the same one draws "
        "the same (default: %(default)s)",
    )
    build.add_argument(
        "--cap",
        metavar="CAP",
        default="H",
        help="what closes the open ends: an element, or a BLOCK with one "
        "connection point, such as C_water for metal atoms (default: "
        "%(default)s)",
    )
    build.add_argument(
        "--metal-cap",
        metavar="CAP",
        default="",
        help="what closes the ends at metal atoms instead of --cap, such as "
        "C_water (default: the same)",
    )
    packing = build.add_argument_group(
        "packing",
        "How the layers of the structure, or several nets of it, lie next to "
        "each other. Which of them a material adopts is not predicted.",
    )
    packing.add_argument(
        "--stacking",
        choices=["eclipsed", "inclined", "serrated", "staggered", "abc"],
        help="stack the layers in another way: inclined moves each a little "
        "further, serrated a little back and forth, staggered and abc put "
        "nodes above pores",
    )
    packing.add_argument(
        "--slip",
        metavar="A",
        type=arguments.length,
        help="how far inclined and serrated move a layer in angstrom "
        "(default: 1.7)",
    )
    packing.add_argument(
        "--direction",
        metavar="DEG",
        type=float,
        help="direction of the slip in degrees from the first cell vector "
        "(default: where atoms avoid each other the most)",
    )
    packing.add_argument(
        "--spacing",
        metavar="A",
        type=arguments.amount,
        help="distance from one layer to the next in angstrom (default: as "
        "built)",
    )
    packing.add_argument(
        "--interpenetrate",
        metavar="N",
        type=arguments.position,
        default=1,
        help="put N nets like this one into each other; if there is no room, "
        "the message says how many have it",
    )
    packing.add_argument(
        "--inverted",
        action="store_true",
        help="invert every second one of these nets",
    )
    build.add_argument(
        "--mirror",
        choices=["auto", "allow", "forbid"],
        default="auto",
        help="whether rods and sheets may be placed as their mirror images; "
        "auto leaves those with stereocenters as they are (default: "
        "%(default)s)",
    )
    build.add_argument(
        "--no-settle",
        dest="settle",
        action="store_false",
        help="leave the blocks where the scaled net has them. By default they "
        "move and turn in the end, together with the cell, until the bonds "
        "between them are as good as they can be; rods and sheets never do",
    )
    build.add_argument(
        "--symmetrize",
        action="store_true",
        help="make every block exactly symmetric first, which moves an atom "
        "by up to 0.1 Å, so that the structure can have the full symmetry of "
        "its net",
    )
    build.add_argument(
        "--arrangement",
        metavar="N",
        type=arguments.position,
        default=1,
        help="which of the ways to join rods or sheets to write, counted "
        "from the best (default: %(default)s)",
    )
    build.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        required=True,
        type=Path,
        help="CIF file to write; an existing file is replaced",
    )
    build.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="show every step of the build",
    )
    build.set_defaults(run=run)


def run(args: argparse.Namespace) -> None:
    """Run ``pormake build``."""
    # Checked first: a build can take minutes.
    if not args.output.absolute().parent.is_dir():
        raise UsageError(f"there is no directory {args.output.parent}")
    if args.output.is_dir():
        raise UsageError(f"{args.output} is a directory")

    from ..assembly.builder import Builder
    from ..database import Database
    from ..web import nets
    from ..web import selection as s
    from ..web.blocks import load_block
    from ..web.messages import SelectionError

    if not args.verbose:
        show_only_warnings()

    database = Database()
    try:
        selection = s.Selection(
            nets.Net(args.topology, nets.parse_supercell(args.supercell)),
            nodes=arguments.split_pairs(args.node, s.parse_node_type),
            edges=arguments.split_pairs(args.edge, s.parse_edge_type),
            options=s.Options(
                settle=args.settle,
                max_enlarged_atoms=args.max_enlarged_atoms,
                symmetrize=args.symmetrize,
            ),
            mirror=args.mirror,
            defects=_read_defects(args),
            packing=_read_packing(args),
        )
        topology = nets.load_base(database, selection.net)
        topology = nets.take_steps(topology, selection.net).topology
        blocks = s.resolve_blocks(
            selection, topology, lambda name: load_block(database, name)
        )
        periodic = blocks.are_periodic
        if args.arrangement > 1 and not periodic:
            raise SelectionError(
                "only rods and sheets can be joined in several arrangements"
            )
        if blocks.missing and any(
            blocks.missing.pools[t] == 0
            for t in selection.defects.drawn_linkers
        ):
            raise SelectionError(
                "--remove-linkers is about an edge type without linkers that "
                "could still be left out. Choose one with --edge, or leave "
                "out less"
            )
        bbs = blocks.by_slot(topology)
    except SelectionError as error:
        raise explain(error) from error

    if periodic:
        frameworks = _arrange(topology, bbs, selection)
        if args.arrangement > len(frameworks):
            raise UsageError(
                f"arrangement {args.arrangement} does not exist, as the "
                f"builder found only {len(frameworks)}"
            )
        framework = frameworks[args.arrangement - 1]
    else:
        framework = Builder().build(
            topology, bbs, **selection.builder_options()
        )
    larger = s.larger_cell(
        selection.net, framework.info.get("better_supercell")
    )
    framework = _pack(framework, selection.packing)
    try:
        framework.write_cif(args.output)
    except OSError as error:
        raise UsageError(f"cannot write the CIF file: {error}") from error

    print_report(
        framework,
        selection,
        blocks,
        path=args.output,
        larger=larger,
        arrangement=args.arrangement,
        n_found=len(frameworks) if periodic else 1,
    )


def _read_defects(args: argparse.Namespace) -> "Defects":
    """Read what is to be left out."""
    from ..web.defects import Defects, parse_amount
    from ..web.selection import parse_edge_type, parse_node_type, parse_slot

    slots = [
        parse_slot(text.strip())
        for item in args.remove
        for text in item.split(",")
    ]
    amounts: dict[PlaceType, str] = {
        **arguments.split_pairs(args.remove_nodes, parse_node_type, "AMOUNT"),
        **arguments.split_pairs(args.remove_linkers, parse_edge_type, "AMOUNT"),
    }
    return Defects(
        slots=tuple(slots),
        drawn={t: parse_amount(text) for t, text in amounts.items()},
        seed=args.seed,
        cap=args.cap,
        metal_cap=args.metal_cap,
    )


def _read_packing(args: argparse.Namespace) -> "Packing":
    """Read how the structure is to be packed."""
    from ..web.packings import SLIP, Packing

    return Packing(
        stacking=args.stacking or "",
        slip=SLIP if args.slip is None else args.slip,
        direction=args.direction,
        spacing=args.spacing,
        nets=args.interpenetrate,
        inverted=args.inverted,
    )


def _pack(framework: "Framework", packing: "Packing") -> "Framework":
    """Pack the structure that the builder returned."""
    from ..web.messages import SelectionError

    try:
        # Whoever types a command may use all of the computer.
        return packing.apply(framework, max_atoms=sys.maxsize)
    except SelectionError as error:
        raise explain(error) from error


def _arrange(
    topology: "Topology",
    bbs: "list[BuildingBlock | PeriodicBlock | None]",
    selection: "Selection",
) -> "list[Framework]":
    """Join rods or sheets in every way that fits."""
    from ..rods_sheets.periodic_builder import (
        PeriodicBuilder,
        PeriodicBuildError,
    )

    try:
        frameworks: list[Framework] = PeriodicBuilder().build_all(
            topology, bbs, **selection.rods_options()
        )
    except PeriodicBuildError as error:
        raise UsageError(error) from error
    return frameworks
