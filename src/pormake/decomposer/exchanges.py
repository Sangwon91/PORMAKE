"""Find the blocks that can take the place of a unit of a crystal.

A straight linker does not fit where a bent one was, and the number of connection points
says nothing about that. So blocks are compared with the unit in two steps:

1. Each block is turned until its bonds leave as nearly as possible in the directions of
   those of the unit. This takes a millisecond, and some hundredths of a second for a
   rod. In UiO-66, UiO-67 and MOF-801, 38 of 73 linkers fit whose bonds miss them by less
   than 5 degrees, and none of 42 from 10 degrees on.
2. The best ones are built in the crystal. Only this tells whether the atoms have room, and
   how far the crystal gives way: ZIF-8 and MOF-5 take linkers with other angles, too.

The numbers count blocks and not seconds, so that every computer gives the same answer.
"""

import logging
import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from ..assembly.contacts import CLASH_FRACTION
from ..assembly.doubts import find_doubts
from ..assembly.fits import good_fits, mirror_gain
from ..assembly.framework import Framework
from ..blocks.block_defects import refuse_defects
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..blocks.periodic_index import load_periodic_block, periodic_block_index
from ..database import Database
from ..platform.log import only_messages_from
from ..rods_sheets.block_net import outward
from ..rods_sheets.poses import find_poses
from .matching import fit
from .taking_places import turned_closest
from .units import Unit, finite

# Steps (degrees) in which bends are compared. In a crystal the bonds of a block often are
# some degrees away from where they are in the same block elsewhere, so of two that are
# in the same step, the one whose size is closer to that of the unit comes first.
_BEND_STEP = 5.0

# Smaller differences between strains decide nothing.
_SAME_STRAIN = 0.1


@dataclass(frozen=True)
class BlockFit:
    """How well a block fits in place of a unit.

    ``parts.replace({name: fit.block}).build()`` builds the structure.

    Attributes
    ----------
    name : str
        Name of the block.
    block : BuildingBlock or PeriodicBlock
        The block itself.
    bend : float
        Largest angle (degrees) between the bonds of the block and those of the
        unit in the best orientation. For a linker, this is half the difference
        between its bond angle and that of the unit.
    size : float
        Size of the block relative to the unit (1 means the same size). This
        compares how far the connection points are from their centroid or, for
        rods and sheets, the periods.
    has_same_ends : bool
        Whether the atoms at its ends are of the same elements as those of the
        unit. A linker that ends in carbon cannot play the role of one that ends
        in nitrogen.
    strain, contact : float or None
        ``info["strain"]`` and ``info["min_contact"]`` of the built structure
        (see :meth:`Builder.build <pormake.assembly.builder.Builder.build>`):
        the average distortion of the bonds between blocks, and how close the
        closest atoms are. Both are ``None`` if the block was not built.
    doubts : tuple of str
        Possible problems of the structure, one message for each. Empty if there
        are none, or if the block was not built.
    refusal : str
        Reason the block cannot be built; empty if building succeeded or was not
        attempted.
    """

    name: str
    block: Block = field(repr=False)
    bend: float
    size: float
    has_same_ends: bool
    strain: float | None = None
    contact: float | None = None
    doubts: tuple[str, ...] = field(default=(), repr=False)
    refusal: str = ""

    @property
    def is_sound(self) -> bool:
        """bool: Whether the block was built and ``doubts`` is empty."""
        return self.strain is not None and not self.doubts


def rank_in_steps(
    units: Sequence[Unit],
    blocks: Iterable[Block],
    build: Callable[[Block], Framework],
    n_built: int,
) -> Iterator[list[BlockFit]]:
    """Sort blocks by how well they suit the place of some units.

    Parameters
    ----------
    units : sequence of Unit
        Those that are exchanged for the same block, usually one.
    blocks : iterable of BuildingBlock or PeriodicBlock
        The candidates. Those that cannot be put there are left out.
    build : callable
        Builds the crystal with a block in their place.
    n_built : int
        How many of the blocks are built.

    Yields
    ------
    list of BlockFit
        What is known before anything is built, and again after every structure. See
        :meth:`Design.rank_blocks <pormake.decomposer.Design.rank_blocks>`.

    Raises
    ------
    ValueError
        If nothing can be built with one of the blocks at all.
    """
    chosen = [
        block
        for block in blocks
        if all(can_replace(unit, block) for unit in units)
    ]
    refuse_defects(b for b in chosen if isinstance(b, BuildingBlock))
    fits = sorted((_compare(units, block) for block in chosen), key=_order)
    yield list(fits)
    # What the unit is made of certainly suits its place.
    known = {unit.known_as for unit in units}
    fits.sort(key=lambda each: each.name not in known)
    for k, chance in enumerate(fits[:n_built]):
        fits[k] = _try(chance, build)
        yield sorted(fits, key=_order)


def can_replace(unit: Unit, block: Block) -> bool:
    """Tell whether a block repeats and is connected like a unit."""
    if _periodicity(block) != len(unit.shape.lattice):
        return False
    if block.n_connection_points != unit.n_connection_points:
        return False
    if not block.has_several_bonds:
        return True
    # A single atom can take all partners at any remaining point.
    needed = Counter(len(g) for g in finite(block).holders if len(g) > 1)
    return needed <= Counter(map(len, finite(unit.block).holders))


def known_blocks(
    unit: Unit, database: Database, *, with_rods: bool
) -> list[Block]:
    """Load all blocks of a database that are connected like a unit.

    Parameters
    ----------
    unit : Unit
        The unit.
    database : Database
        Where to look for finite blocks. Rods and sheets are always the bundled ones.
    with_rods : bool
        Whether the crystal has rods or sheets. The bundled linkers of such crystals are
        then in the list as well.
    """
    n, periodicity = unit.n_connection_points, len(unit.shape.lattice)
    listed: list[Block] = []
    if not periodicity:
        listed += [database.get_bb(name) for name in database.bb_list]
    return [
        *(block for block in listed if block.n_connection_points == n),
        *(
            load_periodic_block(name)
            for name, entry in periodic_block_index().items()
            if entry.n_connection_points == n
            and len(entry.periods) == periodicity
            and with_rods
        ),
    ]


def _periodicity(block: Block) -> int:
    """Return in how many directions a block repeats."""
    match block:
        case PeriodicBlock():
            return block.periodicity
        case BuildingBlock():
            return 0


def _compare(units: Sequence[Unit], block: Block) -> BlockFit:
    """Compare the shape of a block with that of units."""
    olds = [unit.block for unit in units]
    return BlockFit(
        name=block.name,
        block=block,
        bend=max(_find_bend(block, old) for old in olds),
        size=max(
            (_size(block) / _size(old) for old in olds),
            key=lambda size: abs(math.log(size)),
        ),
        has_same_ends=all(_ends(block) == _ends(old) for old in olds),
    )


def _find_bend(new: Block, old: Block) -> float:
    """Return by how many degrees the bonds of a block miss those of another."""
    wanted = outward(old)
    match new, old:
        case PeriodicBlock(), PeriodicBlock():
            place = old.connection_points, wanted, old.lattice
            pose = turned_closest(find_poses(new, *place)[0], old)
            turned = [outward(pose.block)[pose.points] @ pose.turn]
        case BuildingBlock(), BuildingBlock():
            ways = outward(new)
            # The fits of mirror images are those of the inverted block.
            turned = [
                hand @ fit(hand, wanted, centered=False)[0]
                for one in good_fits(
                    _about_middle(old), _about_middle(new), mirror_gain(new)
                )
                for hand in [ways[one.permutation] * (-1) ** one.mirrored]
            ]
        case (PeriodicBlock(), BuildingBlock()) | (
            BuildingBlock(),
            PeriodicBlock(),
        ):
            raise AssertionError("one block repeats and the other does not")
    cosines = [np.sum(each * wanted, axis=1).min() for each in turned]
    return math.degrees(math.acos(min(max(cosines), 1.0)))


def _about_middle(block: BuildingBlock) -> np.ndarray:
    """Return the connection points as seen from their middle."""
    points = block.connection_points
    return points - points.mean(axis=0)


def _size(block: Block) -> float:
    """Return a length that says how large a block is where it is connected."""
    match block:
        case PeriodicBlock():
            lattice = block.lattice
            volume = math.sqrt(np.linalg.det(lattice @ lattice.T))
            return volume ** (1 / len(lattice))
        case BuildingBlock():
            return float(np.linalg.norm(_about_middle(block), axis=1).mean())


def _ends(block: Block) -> Counter[str]:
    """Count the elements of the atoms that hold the connection points."""
    symbols = block.atoms.get_chemical_symbols()
    match block:
        case BuildingBlock() if block.has_several_bonds:
            return Counter(symbols[i] for group in block.holders for i in group)
        case BuildingBlock() | PeriodicBlock():
            return Counter(symbols[i] for i in block.anchors)


def _try(fit: BlockFit, build: Callable[[Block], Framework]) -> BlockFit:
    """Build the crystal with a block for its faults."""
    try:
        # They are the result, so nobody has to be warned of them.
        with only_messages_from(logging.ERROR):
            framework = build(fit.block)
    except ValueError as error:
        return replace(fit, refusal=str(error))
    return replace(
        fit,
        strain=framework.info["strain"],
        contact=framework.info["min_contact"],
        doubts=tuple(find_doubts(framework)),
    )


def _order(fit: BlockFit) -> tuple[bool, bool, int, float, int, float]:
    """Return what to sort blocks by, the best first."""
    strain = 0.0
    if fit.strain is None or fit.contact is None:
        rank = 3
    else:
        # If a block has no room at all, the strain is no number.
        is_finite = math.isfinite(fit.strain)
        strain = round(fit.strain / _SAME_STRAIN) if is_finite else math.inf
        # Atoms on top of each other are worse than any strain.
        overlap = not is_finite or fit.contact < CLASH_FRACTION
        rank = 2 if overlap else int(bool(fit.doubts))
    return (
        bool(fit.refusal),
        not fit.has_same_ends,
        rank,
        strain,
        math.floor(fit.bend / _BEND_STEP),
        abs(math.log(fit.size)),
    )
