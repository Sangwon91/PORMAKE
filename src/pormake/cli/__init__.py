"""Command line of PORMAKE: ``pormake build``, ``topology`` and ``web``.

A thin client of the Python API. Everything that needs the rest of the
package is imported when a command runs, so that ``--help`` stays fast.
"""

import argparse
import importlib.metadata
import logging
import math
import os
import sys
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

DEFAULT_PORT = 8357

_EPILOG = """\
examples:
  pormake nets 3 4
  pormake topology tbo
  pormake build tbo --node 0=N10 --node 1=N409 -o HKUST-1.cif
  pormake build tbo --node 0=N10 --node 1=N409 --edge 0-1=E41 -o MOF.cif
  pormake build pcu --node 0=N16 --edge 0-0=E14 -s 3 \\
      --remove-linkers 0-0=10% -o MOF-5-defects.cif
  pormake build hcb --node 0=Zn-MOF-74 --edge 0-0=dobdc-ring -o MOF-74.cif
  pormake web
"""

# How many rods or sheets ``pormake topology`` lists for a node, if not asked for more.
_MOST_LISTED = 20


class _UsageError(Exception):
    """A mistake that is reported in one line, without a traceback."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command and return the exit code.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name, from ``sys.argv`` by default.

    Returns
    -------
    int
        0 on success, 1 if the command failed. Arguments that cannot be
        parsed end the program with 2, as usual for :mod:`argparse`.
    """
    args = _make_parser().parse_args(argv)
    try:
        args.run(args)
    except _UsageError as error:
        print(f"pormake: error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("pormake: interrupted", file=sys.stderr)
        return 130
    return 0


def _make_parser() -> argparse.ArgumentParser:
    """Describe the commands and their options."""
    parser = argparse.ArgumentParser(
        prog="pormake",
        description="Build porous materials by placing building blocks on "
        "the nodes and edges of a net.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action=_VersionAction)
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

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
        type=_seed,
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
        "--seed",
        metavar="N",
        type=_seed,
        default=1,
        help="another number draws other linkers, the same one draws the "
        "same (default: %(default)s)",
    )
    build.add_argument(
        "--cap",
        metavar="CAP",
        default="H",
        help="what closes the open ends: an element, or a BLOCK with one "
        "connection point (default: %(default)s)",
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
        type=_length,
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
        type=_amount,
        help="distance from one layer to the next in angstrom (default: as "
        "built)",
    )
    packing.add_argument(
        "--interpenetrate",
        metavar="N",
        type=_position,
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
        type=_position,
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
    build.set_defaults(run=_build)

    topology = commands.add_parser(
        "topology",
        help="describe a net and the building blocks that fit it",
        description="Describe a net and list, for each node type, the "
        "building blocks that fit best.",
    )
    topology.add_argument("topology", metavar="NET", help="name of the net")
    topology.add_argument(
        "--fits",
        metavar="N",
        type=_count,
        default=5,
        help="number of building blocks to list per node type; 0 skips the "
        "comparison, which can take a minute (default: %(default)s)",
    )
    topology.set_defaults(run=_describe)

    nets = commands.add_parser(
        "nets",
        help="find the nets that building blocks can go on",
        description="List the nets whose nodes have as many neighbors as "
        "your building blocks have connection points. Nets with the fewest "
        "types of nodes and edges come first. 'pormake topology NET' tells "
        "which blocks suit the shape of one.",
    )
    nets.add_argument(
        "numbers",
        metavar="N",
        type=_position,
        nargs="+",
        help="connection points of a block, such as 6 for one kind of block "
        "or 3 4 for two kinds",
    )
    nets.add_argument(
        "--periodicity",
        type=int,
        choices=(1, 2, 3),
        help="only layers (2), rods (1), or nets that repeat in all "
        "directions (3)",
    )
    nets.add_argument(
        "--show",
        metavar="N",
        type=_position,
        default=30,
        help="how many to list (default: %(default)s)",
    )
    nets.set_defaults(run=_find_nets)

    web = commands.add_parser(
        "web",
        help="open the web page",
        description="Serve the web page on this computer and open it in the "
        "browser. Press Ctrl+C to stop.",
    )
    web.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on. Anyone who can reach it can use the "
        "page, as there is no login (default: %(default)s, this computer "
        "only)",
    )
    web.add_argument(
        "--port",
        type=_port,
        default=DEFAULT_PORT,
        help="port to listen on (default: %(default)s)",
    )
    web.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open the browser",
    )
    contents = web.add_argument_group("nets and building blocks")
    contents.add_argument(
        "--nets",
        metavar="DIR",
        type=_directory,
        help="use the .cgd files in this directory instead of the bundled "
        "ones; the nets of RCSR stay available",
    )
    contents.add_argument(
        "--building-blocks",
        metavar="DIR",
        type=_directory,
        help="use the .xyz files in this directory instead of the bundled "
        "building blocks",
    )
    contents.add_argument(
        "--offline",
        action="store_true",
        help="never download nets from RCSR; those that are cached stay "
        "available",
    )
    limits = web.add_argument_group(
        "limits", "For every structure, so that none can stall the computer."
    )
    limits.add_argument(
        "--max-atoms",
        metavar="N",
        type=_position,
        help="size of the largest structure to build (default: 30000)",
    )
    limits.add_argument(
        "--max-memory",
        metavar="GB",
        type=_amount,
        help="memory that building one may take (default: 2)",
    )
    limits.add_argument(
        "--max-seconds",
        metavar="S",
        type=_amount,
        help="time that building one may take (default: 300)",
    )
    web.set_defaults(run=_serve)
    return parser


class _VersionAction(argparse.Action):
    """Print the installed version; looked up only when asked for."""

    def __init__(self, option_strings, dest):
        super().__init__(
            option_strings, dest, nargs=0, help="show the version and exit"
        )

    def __call__(self, parser, *args):
        print(f"pormake {importlib.metadata.version('pormake')}")
        parser.exit()


def _count(text: str) -> int:
    """Parse a number of building blocks."""
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of blocks")
    return int(text)


def _position(text: str) -> int:
    """Parse the place of an arrangement in the list."""
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number from 1")
    return int(text)


def _seed(text: str) -> int:
    """Parse a number that chance starts from."""
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number")
    return int(text)


def _amount(text: str) -> float:
    """Parse a limit, which has to leave room for something."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value < math.inf:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number above 0")
    return value


def _length(text: str) -> float:
    """Parse a length, which may be 0."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 <= value < math.inf:
        raise argparse.ArgumentTypeError(f"{text!r} is not a length")
    return value


def _directory(text: str) -> Path:
    """Parse a directory that has to be there."""
    if not Path(text).is_dir():
        raise argparse.ArgumentTypeError(f"there is no directory {text!r}")
    return Path(text)


def _port(text: str) -> int:
    """Parse a TCP port."""
    if not text.isdecimal() or int(text) > 65535:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a port from 0 to 65535"
        )
    return int(text)


def _explain(error: Exception) -> _UsageError:
    """Turn a problem with the selection into a message for the terminal."""
    from ..web.messages import NetUnavailableError

    if isinstance(error, NetUnavailableError):
        return _UsageError(f"{error} Reason: {error.__cause__}")
    return _UsageError(error)


def _split_pairs(
    items: list[str], parse_type: Callable, what: str = "BLOCK"
) -> dict:
    """Read options such as ``TYPE=BLOCK`` into a dictionary."""
    from ..web.messages import SelectionError

    pairs = {}
    for item in items:
        key, equals, block = item.partition("=")
        if not (equals and block):
            raise SelectionError(f"{item!r} does not have the form TYPE={what}")
        node_or_edge_type = parse_type(key)
        if node_or_edge_type in pairs:
            raise SelectionError(f"type {key} is given more than once")
        pairs[node_or_edge_type] = block
    return pairs


def _read_defects(args: argparse.Namespace):
    """Read what is to be left out."""
    from ..web.defects import Defects, parse_amount
    from ..web.selection import parse_edge_type, parse_slot

    slots = [
        parse_slot(text.strip())
        for item in args.remove
        for text in item.split(",")
    ]
    amounts = _split_pairs(args.remove_linkers, parse_edge_type, "AMOUNT")
    return Defects(
        slots=tuple(slots),
        drawn={t: parse_amount(text) for t, text in amounts.items()},
        seed=args.seed,
        cap=args.cap,
    )


def _read_packing(args: argparse.Namespace):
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


def _pack(framework, packing):
    """Pack the structure that the builder returned."""
    from ..web.messages import SelectionError

    try:
        # Whoever types a command may use all of the computer.
        return packing.apply(framework, max_atoms=math.inf)
    except SelectionError as error:
        raise _explain(error) from error


def _report_packing(framework) -> None:
    """Print how the structure was packed."""
    packing = framework.info["packing"]
    print(f"  packing: {packing['summary']}")
    if packing.get("slip"):
        print(
            f"  each layer slips by {packing['slip']:.2f} Å, "
            f"{packing['direction']:.0f}° from a"
        )
    if packing["room"] < math.inf:
        pieces = "layers" if packing["kind"] == "layers" else "nets"
        print(
            f"  closest atoms of different {pieces}: "
            f"{100 * packing['room']:.0f}% of the van der Waals distance"
        )


def _report_missing(missing, n_repeats) -> None:
    """Print what was left out, in each repeat of the chosen net."""
    from ..web.nets import format_edge_type

    each = f", in each of {n_repeats} repeats" if n_repeats > 1 else ""
    if chosen := [*missing.nodes, *missing.linkers]:
        print(f"  left out: slots {', '.join(map(str, chosen))}{each}")
    for edge_type, slots in missing.drawn.items():
        print(
            f"  left out: {len(slots)} of {missing.pools[edge_type]} linkers "
            f"of edge type {format_edge_type(edge_type)}"
            + (f", slots {', '.join(map(str, slots))}" if slots else "")
            + each
        )
    for note in missing.notes:
        print(f"pormake: warning: {note}", file=sys.stderr)


def _show_only_warnings() -> None:
    """Hide progress messages and warnings meant for developers."""
    from ..platform.log import console_log_handler

    console_log_handler.setLevel(logging.WARNING)
    warnings.simplefilter("ignore")


def _build(args: argparse.Namespace) -> None:
    """Run ``pormake build``."""
    # Checked first: a build can take minutes.
    if not args.output.absolute().parent.is_dir():
        raise _UsageError(f"there is no directory {args.output.parent}")
    if args.output.is_dir():
        raise _UsageError(f"{args.output} is a directory")

    from ..assembly.builder import Builder
    from ..database import Database
    from ..platform.cif import cif_path
    from ..web import nets
    from ..web import selection as s
    from ..web.blocks import load_block
    from ..web.messages import SelectionError

    if not args.verbose:
        _show_only_warnings()

    database = Database()
    try:
        selection = s.Selection(
            nets.Net(args.topology, nets.parse_supercell(args.supercell)),
            nodes=_split_pairs(args.node, s.parse_node_type),
            edges=_split_pairs(args.edge, s.parse_edge_type),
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
        if blocks.missing and 0 in blocks.missing.pools.values():
            raise SelectionError(
                "--remove-linkers is about an edge type without linkers that "
                "could still be left out. Choose one with --edge, or leave "
                "out less"
            )
        bbs = blocks.by_slot(topology)
    except SelectionError as error:
        raise _explain(error) from error

    if periodic:
        frameworks = _arrange(topology, bbs, selection.mirror)
        if args.arrangement > len(frameworks):
            raise _UsageError(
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
        raise _UsageError(f"cannot write the CIF file: {error}") from error

    cell = framework.atoms.cell.cellpar()
    print(f"Wrote {cif_path(args.output)}")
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
            f"  built on {s.write_cells(selection.net, repeats)} cells of the "
            "net, as the blocks arrange better there"
        )
    if blocks.missing:
        _report_missing(blocks.missing, math.prod(repeats))
    if selection.packing:
        _report_packing(framework)
    if periodic:
        _report_arrangement(framework, args.arrangement, len(frameworks))
        return
    worst = framework.info["max_rmsd"]
    print(f"  RMSD:  {framework.info['mean_rmsd']:.3f} mean, {worst:.3f} max")
    longest = framework.info["max_joint_length"]
    print(f"  bonds between blocks: at most {longest:.2f} Å")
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


def _arrange(topology, bbs, mirror: str) -> list:
    """Join rods or sheets in every way that fits."""
    from ..rods_sheets.periodic_builder import (
        PeriodicBuilder,
        PeriodicBuildError,
    )
    from ..web.selection import MIRROR

    try:
        return PeriodicBuilder().build_all(topology, bbs, mirror=MIRROR[mirror])
    except PeriodicBuildError as error:
        raise _UsageError(error) from error


def _describe_contact(framework) -> str:
    """Say how close atoms come that are not bonded."""
    contact = framework.info["min_contact"]
    return f"closest contact {100 * contact:.0f}% of the van der Waals distance"


def _report_settled(info: dict) -> None:
    """Print what the blocks gained when they settled, if they did."""
    if info["settled"]:
        print(
            f"  blocks settled: strain per bond between them "
            f"{info['strain_before']:.2f} -> {info['strain']:.2f}"
        )


def _report_symmetrized(info: dict) -> None:
    """Print the point groups of blocks that were made symmetric, if any."""
    for name, (group, shift) in sorted(info["symmetrized"].items()):
        print(
            f"  {name} is exactly {group}: atoms moved by up to {shift:.2f} Å"
        )


def _report_mirrored(framework) -> None:
    """Print which blocks were placed as their mirror images, if any."""
    info = framework.info
    mirrored = {info["located_bbs"][i].name for i in info.get("mirrored", ())}
    if mirrored:
        print(f"  contains mirror images of {', '.join(sorted(mirrored))}")


def _report_arrangement(framework, number: int, n_found: int) -> None:
    """Print how well rods or sheets fit together."""
    from ..rods_sheets.periodic_builder import find_doubts

    info = framework.info
    print(
        f"  fit:   gap {info['max_gap']:.2f} Å, bend {info['max_bend']:.1f}°, "
        f"{_describe_contact(framework)}"
    )
    _report_mirrored(framework)
    if n_found > 1:
        print(
            f"  arrangement {number} of {n_found}, best first; choose with "
            "--arrangement"
        )
    # The builder has already said what is wrong with the first one.
    for doubt in find_doubts(framework) if number > 1 else []:
        print(f"pormake: warning: {doubt}", file=sys.stderr)


def _find_nets(args: argparse.Namespace) -> None:
    """Run ``pormake nets``."""
    from ..database import Database

    _show_only_warnings()
    found = Database().find_topologies(
        args.numbers, periodicity=args.periodicity
    )
    numbers = " and ".join(map(str, sorted(set(args.numbers))))
    print(f"{len(found)} nets whose nodes have {numbers} neighbors")
    if not found:
        return
    rows = [("net", "CN of the node types", "edge types", "repeats in")]
    for net in found[: args.show]:
        directions = "direction" if net.periodicity == 1 else "directions"
        rows.append(
            (
                net.name,
                ", ".join(map(str, net.coordination_numbers)),
                str(net.n_edge_types or "?"),
                f"{net.periodicity} {directions}",
            )
        )
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for row in rows:
        cells = [
            f"{cell:<{width}}" for cell, width in zip(row, widths, strict=True)
        ]
        print(("  " + "  ".join(cells)).rstrip())
    if len(found) > args.show:
        print(f"  and {len(found) - args.show} more, see --show")


def _describe(args: argparse.Namespace) -> None:
    """Run ``pormake topology``."""
    from ..database import Database
    from ..web import nets
    from ..web.messages import SelectionError

    _show_only_warnings()
    database = Database()
    try:
        topology = nets.load_base(database, nets.Net(args.topology))
    except SelectionError as error:
        raise _explain(error) from error
    topology.describe(file=sys.stdout)
    if args.fits:
        _print_fits(database, topology, args.fits)
    if topology.periodicity < 3:
        _print_periodic_blocks(topology, max(args.fits, _MOST_LISTED))


def _print_fits(database, topology, n_shown: int) -> None:
    """List the ordinary building blocks that fit best."""
    from ..assembly.builder import GOOD_FIT
    from ..web.blocks import iter_fits
    from ..web.nets import node_coordination

    print(f"\nBest fitting building blocks (RMSD, good below {GOOD_FIT})")
    print("-" * 79, flush=True)
    blocks = [
        database.get_building_block(name)
        for name in database.building_block_list
    ]
    for t, cn in node_coordination(topology).items():
        fits = sorted(iter_fits(topology, t, blocks), key=lambda f: f[1])
        print(f"Node type: {t}, CN: {cn}, {len(fits)} building blocks")
        shown = fits[:n_shown]
        width = max((len(name) for name, _ in shown), default=0)
        for name, rmsd in shown:
            print(f"  {name:<{width}}  {rmsd:.3f}")
        sys.stdout.flush()
    n_linkers = sum(block.is_edge for block in blocks)
    print(f"Edge types: any of {n_linkers} linkers, or none")


def _print_periodic_blocks(topology, n_shown: int) -> None:
    """List the bundled rods or sheets that can go on the nodes."""
    from ..blocks.periodic_index import find_periodic_blocks
    from ..web.nets import node_coordination

    kind = "rod" if topology.periodicity == 2 else "sheet"
    print(f"\nBundled {kind}s, for all nodes instead of building blocks")
    print("-" * 79)
    for t, cn in node_coordination(topology).items():
        # Those that share their connection points equally come first.
        fitting = sorted(
            (
                entry
                for entry in find_periodic_blocks(kind=kind)
                if entry.n_connection_points >= cn
            ),
            key=lambda entry: (
                entry.n_connection_points % cn > 0,
                topology.name not in entry.nets,
            ),
        )
        print(f"Node type: {t}, CN: {cn}, {len(fitting)} {kind}s")
        for entry in fitting[:n_shown]:
            n = entry.n_connection_points
            periods = " x ".join(f"{period:.2f}" for period in entry.periods)
            share = "" if n % cn == 0 else ", an unequal share per edge"
            print(
                f"  {entry.name:<14} {entry.formula:<22} {n} connection points "
                f"per {periods} Å{share}"
            )
        if len(fitting) > n_shown:
            print(
                f"  and {len(fitting) - n_shown} others, see "
                "pormake.find_periodic_blocks in Python"
            )
    linkers = [entry.name for entry in find_periodic_blocks(kind="linker")]
    print(
        f"Edge types: {', '.join(linkers)}, none, or any building block\nwith "
        "an even number of connection points"
    )


def _serve(args: argparse.Namespace) -> None:
    """Run ``pormake web``."""
    from ..database import Database
    from ..web.app import Limits
    from ..web.server import serve

    _show_only_warnings()
    if args.offline:
        # Also for the processes that the page starts.
        os.environ["PORMAKE_OFFLINE"] = "1"
    given = {
        "atoms": args.max_atoms,
        "bytes": args.max_memory and args.max_memory * 2**30,
        "seconds": args.max_seconds,
    }
    try:
        serve(
            args.host,
            args.port,
            open_browser=not args.no_browser,
            database=Database(args.nets, args.building_blocks),
            limits=Limits(**{k: v for k, v in given.items() if v is not None}),
        )
    except OSError as error:
        raise _UsageError(
            f"cannot listen on {args.host}, port {args.port}: "
            f"{error.strerror or error}. Choose another port with --port."
        ) from error
