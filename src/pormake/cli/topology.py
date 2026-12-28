"""``pormake topology``: describe a net and the building blocks that fit it."""

import argparse
import sys
from typing import TYPE_CHECKING

from .arguments import Commands, add_copies, count
from .messages import explain, show_only_warnings

if TYPE_CHECKING:
    from ..database import Database
    from ..nets.topology import Topology


# How many rods or sheets are listed for a node, if not asked for more.
_MOST_LISTED = 20


def add_to(commands: Commands) -> None:
    """Describe ``pormake topology`` and its options to the parser of the commands."""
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
        type=count,
        default=5,
        help="number of building blocks to list per node type; 0 skips the "
        "comparison, which can take a minute (default: %(default)s)",
    )
    add_copies(topology)
    topology.set_defaults(run=run)


def run(args: argparse.Namespace) -> None:
    """Run ``pormake topology``."""
    from ..database import Database
    from ..web import nets
    from ..web.messages import SelectionError

    show_only_warnings()
    database = Database()
    try:
        net = nets.Net(args.topology, copies=args.copies)
        topology = nets.load_base(database, net)
    except SelectionError as error:
        raise explain(error) from error
    topology.describe(file=sys.stdout)
    if args.fits:
        _print_fits(database, topology, args.fits)
    if topology.periodicity < 3:
        _print_periodic_blocks(topology, max(args.fits, _MOST_LISTED))


def _print_fits(
    database: "Database", topology: "Topology", n_shown: int
) -> None:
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


def _print_periodic_blocks(topology: "Topology", n_shown: int) -> None:
    """List the bundled rods or sheets that can go on the nodes."""
    from ..blocks.periodic_index import find_periodic_blocks
    from ..web.nets import node_coordination

    kind = "rod" if topology.periodicity == 2 else "sheet"
    print(f"\nBundled {kind}s, for all nodes instead of finite building blocks")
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
                not entry.goes_with(topology.name),
                topology.name not in entry.nets,
            ),
        )
        print(f"Node type: {t}, CN: {cn}, {len(fitting)} {kind}s")
        for entry in fitting[:n_shown]:
            n = entry.n_connection_points
            periods = " x ".join(f"{period:.2f}" for period in entry.periods)
            share = (
                ""
                if n % cn == 0
                else ", unequal numbers of connection points per edge"
            )
            if entry.hydrogen_note:
                share += f"; {entry.hydrogen_note}"
            if good := [
                linker
                for net, linker in entry.combinations
                if net == topology.name
            ]:
                share += f"; builds with {', '.join(good)}"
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
