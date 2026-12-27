"""Tell which blocks suit the place of a unit of a crystal."""

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from ..blocks.periodic_block import Block
from ..decomposer import BlockFit, StartingNet
from .decompositions import (
    Options,
    check_framework,
    check_size,
    find_framework,
    read_parts,
)
from .messages import Facts, SelectionError


@dataclass(frozen=True)
class Place:
    """Where a block is to go.

    Attributes
    ----------
    unit : str
        Name of the unit that makes way for it.
    blocks : dict of str to Block
        What else is exchanged, by the names of the units.
    net : {"ideal", "crystal"}
        See :meth:`pormake.decomposer.Design.build`.
    framework : int or None
        Which of several separate frameworks to build, counted from 0.
    """

    unit: str
    blocks: Mapping[str, Block]
    net: StartingNet
    framework: int | None


def rank(
    filename: str,
    text: str,
    options: Options,
    max_atoms: int,
    place: Place,
    candidates: dict[str, Block],
) -> Iterator[Facts]:
    """Yield the blocks, the best first, and again after each that was tried.

    Parameters
    ----------
    filename, text, options, max_atoms
        See :func:`pormake.web.decompositions.take_apart`.
    place : Place
        Where the block is to go.
    candidates : dict of str to Block
        The blocks, by how the visitor names them.
    """
    try:
        parts = read_parts(filename, text, options, max_atoms)
        check_framework(parts, place.framework)
        design = parts.replace(place.blocks)
        chosen, too_large = {}, []
        for name, block in candidates.items():
            blocks = {**place.blocks, place.unit: block}
            try:
                check_size(
                    parts,
                    find_framework(place.net, place.framework),
                    blocks,
                    max_atoms,
                    1,
                )
            except SelectionError as error:
                too_large.append(
                    {
                        "name": name,
                        "is_built": False,
                        "doubts": [],
                        "refusal": str(error),
                    }
                )
            else:
                chosen[id(block)] = name
        for fits in design.rank_blocks_in_steps(
            place.unit,
            [b for b in candidates.values() if id(b) in chosen],
            net=place.net,
            framework=place.framework,
        ):
            yield {
                "fits": [_describe(chosen[id(fit.block)], fit) for fit in fits]
                + too_large
            }
    except SelectionError as error:
        yield {"error": str(error), "choices": error.choices}
    except (KeyError, ValueError) as error:
        yield {"error": str(error.args[0]), "choices": {}}


def _describe(name: str, fit: BlockFit) -> Facts:
    """Return what the page tells about a block."""
    strain = fit.strain
    return {
        "name": name,
        "bend": fit.bend,
        "size": fit.size,
        "has_same_ends": fit.has_same_ends,
        "is_built": strain is not None,
        # JSON has no word for a strain without end.
        "strain": None
        if strain is None or math.isinf(strain) or math.isnan(strain)
        else strain,
        "doubts": list(fit.doubts),
        "refusal": fit.refusal,
    }
