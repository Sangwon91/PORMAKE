"""``pormake nets``: find the nets that building blocks can go on."""

import argparse

from . import arguments
from .messages import show_only_warnings


def add_to(commands: arguments.Commands) -> None:
    """Describe ``pormake nets`` and its options to the parser of the commands."""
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
        type=arguments.position,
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
        type=arguments.position,
        default=30,
        help="how many to list (default: %(default)s)",
    )
    nets.set_defaults(run=run)


def run(args: argparse.Namespace) -> None:
    """Run ``pormake nets``."""
    from ..database import Database

    show_only_warnings()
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
