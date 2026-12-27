"""Tell which nets suit building blocks best."""

import math

from ..assembly.contacts import CLASH_FRACTION
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..database import Database
from ..ranking.nets import check_blocks, rank_nets
from .blocks import kind_of
from .messages import Facts, SelectionError, collect_warnings


def check_wanted(
    blocks: dict[str, Block], linker: Block | None
) -> tuple[dict[str, BuildingBlock], BuildingBlock | None]:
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
    rigid = {}
    for name, block in blocks.items():
        match block:
            case BuildingBlock():
                rigid[name] = block
            case PeriodicBlock():
                raise SelectionError(
                    f"{name} is a {kind_of(block)}. Nets are only ranked for "
                    "blocks that end on all sides."
                )
    match linker:
        case BuildingBlock() | None:
            joint = linker
        case PeriodicBlock():
            raise SelectionError(f"A {kind_of(linker)} does not go on an edge.")
    try:
        check_blocks(list(rigid.values()), joint)
    except ValueError as error:
        raise SelectionError(str(error)) from None
    return rigid, joint


def rank(
    blocks: dict[str, BuildingBlock],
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
        ``is_complete`` says whether the nets of RCSR were among those tried.
    """
    names = {id(block): name for name, block in blocks.items()}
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
        "is_complete": database.download and not warnings,
    }
