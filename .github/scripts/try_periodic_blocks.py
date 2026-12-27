"""Find out which of the bundled rods and sheets can be built as their index says.

The index lists the nets and the linkers of the crystals in which a block occurs. That does
not mean that the block, a net and a linker make a structure: many crystals have a second
linker, or a bent form of the block. This script builds every combination and writes those
that leave no doubts into the column ``combinations``:

    make data-combinations                 # all of them, 10 minutes on 4 processors
    make data-combinations ARGS="R1 R2"    # those of some blocks
    make check-combinations                # whether those in the column still work

Run it after a change of the blocks, or of the way in which rods and sheets are joined.
"""

import argparse
import logging
import multiprocessing
import sys
from dataclasses import replace

from add_periodic_blocks import write_index

import pormake as pm
from pormake.assembly.doubts import find_doubts
from pormake.blocks.periodic_index import (
    load_periodic_block,
    periodic_block_index,
)
from pormake.platform.log import only_messages_from
from pormake.rods_sheets.periodic_builder import STACK


def works(combination):
    """Return whether a block, a net and a linker make a structure without doubts."""
    name, net, linker = combination
    database = pm.Database()
    topology = pm.stack() if net == STACK else database.get_topology(net)
    blocks = dict.fromkeys(
        topology.unique_node_types.tolist(), load_periodic_block(name)
    )
    edges = map(tuple, topology.unique_edge_types.tolist())
    linkers = dict.fromkeys(edges, database.get_bb(linker))
    try:
        with only_messages_from(logging.CRITICAL):
            framework = pm.PeriodicBuilder().build_by_type(
                topology, blocks, linkers
            )
    except ValueError:
        return False
    return not find_doubts(framework)


def main():
    """Build the combinations, and write or compare them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="blocks, all by default")
    parser.add_argument(
        "--check",
        action="store_true",
        help="only build those that are in the column, and write nothing",
    )
    parser.add_argument("--processes", type=int, help="one for each processor")
    given = parser.parse_args()
    index = periodic_block_index()
    tried = [
        (entry.name, *pair)
        for entry in index.values()
        if entry.kind != "linker" and entry.name in (given.names or index)
        for pair in (
            entry.combinations
            if given.check
            else [(net, one) for net in entry.nets for one in entry.linkers]
        )
    ]
    good = []
    with multiprocessing.Pool(given.processes) as pool:
        for n, (one, is_good) in enumerate(
            zip(tried, pool.imap(works, tried), strict=True), 1
        ):
            if is_good:
                good.append(one)
            if n % 50 == 0:
                print(n, "of", len(tried), "done", flush=True)
    print(len(good), "of", len(tried), "can be built")
    if given.check:
        lost = sorted(set(tried) - set(good))
        print(*(" ".join(one) for one in lost), sep="\n")
        sys.exit(bool(lost))
    write_index(
        index
        | {
            name: replace(
                index[name],
                combinations=tuple(
                    tuple(pair) for own, *pair in good if own == name
                ),
            )
            for name in {name for name, *_ in tried}
        }
    )


if __name__ == "__main__":
    main()
