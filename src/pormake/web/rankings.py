"""Tell which nets suit building blocks best."""

import math

from ..assembly.contacts import CLASH_FRACTION
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..database import Database
from ..nets.rcsr import RcsrError
from ..ranking.nets import check_blocks, rank_nets
from .blocks import kind_of
from .identity import known_nets
from .messages import (
    Facts,
    NetUnavailableError,
    SelectionError,
    collect_warnings,
)


def check_wanted(
    blocks: dict[str, Block], linker: Block | None
) -> tuple[dict[str, Block], BuildingBlock | None]:
    """Return the blocks if there can be nets for them.

    Parameters
    ----------
    blocks : dict of str to Block
        Those on the nodes, by how the visitor names them.
    linker : Block or None
        The one on the edges.

    Raises
    ------
    SelectionError
        If there cannot.
    """
    match linker:
        case BuildingBlock() | None:
            joint = linker
        case PeriodicBlock():
            raise SelectionError(f"A {kind_of(linker)} does not go on an edge.")
    try:
        check_blocks(list(blocks.values()), joint)
    except ValueError as error:
        raise SelectionError(str(error)) from None
    return blocks, joint


def for_ranking(database: Database, blocks: dict[str, Block]) -> Database:
    """Read the data needed for the search before the worker starts."""
    match next(iter(blocks.values())):
        case BuildingBlock():
            return known_nets(database)
        case PeriodicBlock() as block:
            if block.periodicity == 2:
                return database
    message = (
        "Rods need the layers of RCSR (2dall.txt). They are not available."
    )
    try:
        if database.download and database.rcsr.names(2):
            return database
    except RcsrError as error:
        raise NetUnavailableError(message) from error
    raise NetUnavailableError(message)


def rank(
    blocks: dict[str, Block],
    linker: BuildingBlock | None,
    database: Database,
    periodicity: int | None,
) -> Facts:
    """List the nets that were tried for blocks, the best first.

    This takes some minutes, so call it in a process with limits.

    Returns
    -------
    dict
        ``nets`` has the ``name`` of each net, the ``strain`` and closest ``contact`` of the
        structure on it, ``overlaps`` if atoms do, the ``rmsd``, the block for each
        type of ``nodes``, and the types of ``edges``.
        ``is_complete`` says whether the search had all the data it needed.
    """
    names = {id(block): name for name, block in blocks.items()}
    match next(iter(blocks.values())):
        case PeriodicBlock():
            complete = True
        case BuildingBlock():
            complete = database.download
    with collect_warnings() as warnings:
        fits = rank_nets(
            blocks.values(), linker, database=database, periodicity=periodicity
        )
    return {
        "nets": [
            {
                "name": fit.name,
                "strain": fit.strain,
                "contact": fit.contact,
                "overlaps": fit.contact < CLASH_FRACTION,
                "rmsd": fit.rmsd,
                "nodes": {t: names[id(b)] for t, b in fit.nodes.items()},
                "edges": [
                    f"{i}-{j}" for i, j in fit.topology.unique_edge_types
                ],
            }
            for fit in fits
            # Without a number, the blocks have no room there at all.
            if fit.strain is not None
            and fit.contact is not None
            and math.isfinite(fit.strain)
        ],
        "is_complete": complete and not warnings,
    }
