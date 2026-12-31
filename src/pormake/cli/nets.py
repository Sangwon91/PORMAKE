"""``pormake nets``: find the nets that building blocks can go on."""

import argparse
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .arguments import Commands, position
from .messages import UsageError, explain, show_only_warnings

if TYPE_CHECKING:
    from ..blocks.periodic_block import Block
    from ..database import Database


def add_to(commands: Commands) -> None:
    """Describe ``pormake nets`` and its options to the parser of the commands."""
    nets = commands.add_parser(
        "nets",
        help="find the nets that suit building blocks",
        description="Rank the nets by how well they suit the shapes of your "
        "building blocks. This tries many nets and takes a few minutes. With "
        "numbers instead of names, list the nets whose nodes have these numbers "
        "of neighbors, up to the number given by --show, those with the fewest node types and symmetry edge "
        "classes first.",
    )
    nets.add_argument(
        "blocks",
        metavar="BLOCK",
        nargs="+",
        help="the building blocks on the nodes, such as N10 N409, one rod "
        "or sheet such as Zn-MOF-74 or Zn2-bdc2, or only how "
        "many connection points they have, such as 3 4",
    )
    nets.add_argument(
        "--linker",
        metavar="BLOCK",
        help="the building block on the edges, such as E14; without it, the "
        "blocks on the nodes are bonded to each other",
    )
    nets.add_argument(
        "--periodicity",
        type=int,
        choices=(1, 2, 3),
        help="only nets that repeat in 1 direction (rods), 2 directions "
        "(layers), or 3 directions",
    )
    nets.add_argument(
        "--show",
        metavar="N",
        type=position,
        default=30,
        help="how many to list (default: %(default)s)",
    )
    nets.set_defaults(run=run)


def run(args: argparse.Namespace) -> None:
    """Run ``pormake nets``."""
    from ..database import Database

    show_only_warnings()
    are_numbers = {text.isdecimal() for text in args.blocks}
    if len(are_numbers) > 1:
        raise UsageError(
            "give the names of all blocks, or the number of connection points "
            "of each"
        )
    if are_numbers == {False}:
        _rank(Database(), args)
    elif args.linker:
        raise UsageError(
            "--linker needs the names of the blocks on the nodes, as only "
            "their shapes tell which nets suit it"
        )
    else:
        _list(Database(), args)


def _list(database: "Database", args: argparse.Namespace) -> None:
    """List the nets with the right numbers of neighbors."""
    try:
        wanted = [position(text) for text in args.blocks]
    except argparse.ArgumentTypeError as error:
        raise UsageError(error) from None
    found = database.find_topologies(wanted, periodicity=args.periodicity)
    numbers = " and ".join(map(str, sorted(set(wanted))))
    print(f"{len(found)} nets whose nodes have {numbers} neighbors")
    if not found:
        return
    rows = [
        ("net", "CN of the node types", "symmetry edge classes", "repeats in")
    ]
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
    _print_table(rows)
    if len(found) > args.show:
        print(f"  and {len(found) - args.show} more, see --show")


def _rank(database: "Database", args: argparse.Namespace) -> None:
    """List the nets that suit the shapes of the blocks."""
    from ..blocks.building_block import BuildingBlock
    from ..blocks.periodic_block import PeriodicBlock
    from ..ranking.nets import rank_nets

    blocks = [_load(database, name) for name in args.blocks]
    linker = _load(database, args.linker) if args.linker else None
    joined = f" joined by {args.linker}" if linker else ""
    names = " and ".join(dict.fromkeys(args.blocks))
    print(
        f"Trying nets for {names}{joined}, which takes several minutes",
        flush=True,
    )
    try:
        fits = rank_nets(
            blocks, linker, database=database, periodicity=args.periodicity
        )
    except ValueError as error:
        raise UsageError(error) from None
    if not fits:
        match blocks[0]:
            case PeriodicBlock():
                raise UsageError("none of the nets tried suits these blocks")
            case BuildingBlock():
                raise UsageError(
                    "there is no net whose nodes have as many neighbors as "
                    "these blocks have connection points"
                )
    # A block from a file is named by its path, as in "pormake build".
    given = dict(zip(map(id, blocks), args.blocks, strict=True))
    rows = [("net", "strain", "closest atoms", "RMSD", "blocks by node type")]
    rows += [
        (
            fit.name,
            "-" if fit.strain is None else f"{fit.strain:.2f}",
            "-" if fit.contact is None else f"{fit.contact:.0%}",
            f"{fit.rmsd:.2f}",
            " ".join(f"{t}={given[id(b)]}" for t, b in fit.nodes.items()),
        )
        for fit in fits[: args.show]
    ]
    _print_table(rows)
    best = fits[0]
    options = [f"-n {t}={given[id(b)]}" for t, b in best.nodes.items()]
    if linker:
        options += [
            f"-e {i}-{j}={args.linker}"
            for i, j in best.topology.unique_edge_types
        ]
    print(
        "\nstrain: average distortion of the bonds between blocks, 0 is ideal"
        "\nclosest atoms: their distance, in % of the sum of their van der Waals "
        "radii"
        "\nto build the first one:"
        f"\n  pormake build {best.name} {' '.join(options)} -o {best.name}.cif"
    )


def _load(database: "Database", name: str) -> "Block":
    """Return a block that can go on a net together with others."""
    from ..web.blocks import load_block
    from ..web.messages import SelectionError

    try:
        return load_block(database, name)
    except SelectionError as error:
        raise explain(error) from error


def _print_table(rows: Sequence[tuple[str, ...]]) -> None:
    """Print rows of text below each other, the first one as the head."""
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for row in rows:
        cells = [
            f"{cell:<{width}}" for cell, width in zip(row, widths, strict=True)
        ]
        print(("  " + "  ".join(cells)).rstrip())
