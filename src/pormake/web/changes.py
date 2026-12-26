"""Make the cell of a finished structure larger, and leave some of its blocks out.

This is for crystals that are built from their parts. What the page builds on a net
has :mod:`~pormake.web.defects`. The functions that do it are
:func:`pormake.make_supercell`, :func:`pormake.draw_blocks` and
:func:`pormake.remove_blocks`.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..assembly.defects import remove_blocks
from ..assembly.draws import Drawn
from ..assembly.framework import Framework
from ..assembly.framework_draws import draw_among_blocks
from ..blocks.building_block import BuildingBlock
from ..blocks.single_atoms import ELEMENTS
from ..packing.supercells import make_supercell
from .blocks import short_name
from .defects import USUAL_CAP, is_less_than_one
from .python_code import quote, wrap, write_load


@dataclass(frozen=True)
class Changes:
    """What happens to a crystal after it was built.

    Attributes
    ----------
    cells : tuple of int
        How often its cell is repeated along each vector.
    slots : tuple of int
        Slots in all these cells that lose their block. A node takes its linkers along.
    drawn : dict of str to str
        How many blocks to draw at random, such as ``"3"`` or ``"10%"``, by the name of
        their unit.
    seed : int
        Another one draws others.
    cap, metal_cap : str
        What the neighbors get instead, see :class:`~pormake.web.defects.Defects`.
    """

    cells: tuple[int, int, int] = (1, 1, 1)
    slots: tuple[int, ...] = ()
    drawn: Mapping[str, str] = field(default_factory=dict)
    seed: int = 1
    cap: str = USUAL_CAP
    metal_cap: str = ""

    def __bool__(self) -> bool:
        """Tell whether anything changes."""
        return self.n_cells > 1 or self.has_defects

    @property
    def n_cells(self) -> int:
        """int: How many cells there are in the end."""
        return int(np.prod(self.cells))

    @property
    def has_defects(self) -> bool:
        """bool: Whether blocks are left out."""
        return bool(self.slots or self.drawn)

    def describe(self) -> list[str]:
        """Return a few words for the name of the structure."""
        words = []
        if self.n_cells > 1:
            words.append("x".join(map(str, self.cells)))
        if not self.has_defects:
            return words
        words += [str(len(self.slots))] if self.slots else []
        words += [
            f"{amount.replace('%', 'pct')}-{name}"
            for name, amount in sorted(self.drawn.items())
        ]
        words.append("missing")
        if self.drawn and self.seed != 1:
            words.append(f"seed-{self.seed}")
        if self.cap != USUAL_CAP:
            words.append(f"{short_name(self.cap)}-caps")
        if self.metal_cap:
            words.append(f"{short_name(self.metal_cap)}-on-metals")
        return words


def change(
    framework: Framework,
    changes: Changes,
    cap: str | BuildingBlock,
    metal_cap: str | BuildingBlock | None,
) -> tuple[Framework, list[str]]:
    """Repeat the cell and take blocks out.

    Parameters
    ----------
    framework : Framework
    changes : Changes
    cap, metal_cap : str or BuildingBlock
        The blocks that ``changes`` names.

    Returns
    -------
    Framework
    list of str
        What was asked for and takes nothing out.

    Raises
    ------
    ValueError
        If there is no such block, or no room for the caps.
    """
    if changes.n_cells > 1:
        framework = make_supercell(framework, changes.cells)
    if changes.slots:
        framework = remove_blocks(framework, changes.slots, cap, metal_cap)
    if not changes.drawn:
        return framework, []
    drawn = draw_among_blocks(framework, changes.drawn, seed=changes.seed)
    if drawn.slots:
        framework = remove_blocks(framework, drawn.slots, cap, metal_cap)
    return framework, _explain_idle(changes.drawn, drawn)


def _explain_idle(amounts: Mapping[str, str], drawn: Drawn[str]) -> list[str]:
    """Return why chance takes out none of some units."""
    notes = []
    for name, amount in amounts.items():
        n = drawn.pools[name]
        if drawn.units[name]:
            continue
        if not n:
            notes.append(f"There is no {name} left that chance could take out.")
        elif is_less_than_one(amount, n):
            notes.append(
                f"{amount} of {n} {name} is less than one, so chance takes none "
                "out. Ask for more, or use a larger cell."
            )
        else:
            notes.append(
                f"Chance takes out no {name}, as no node would be left. Use a "
                "larger cell."
            )
    return notes


def write_caps(changes: Changes) -> dict[str, str]:
    """Return the calls that load the caps, if these are blocks, by variable."""
    if not changes.has_defects:
        return {}
    caps = {"cap": changes.cap, "metal_cap": changes.metal_cap}
    return {
        name: write_load(reference)
        for name, reference in caps.items()
        if reference and reference not in ELEMENTS
    }


def write_changes(changes: Changes, loaded: Collection[str]) -> list[str]:
    """Return the lines of Python that change ``framework``.

    Parameters
    ----------
    changes : Changes
    loaded : collection of str
        Those of ``cap`` and ``metal_cap`` that are variables.
    """
    lines = []
    if changes.n_cells > 1:
        lines.append(
            f"framework = pm.make_supercell(framework, {changes.cells})"
        )
    caps = []
    if changes.cap != USUAL_CAP:
        caps.append("cap" if "cap" in loaded else quote(changes.cap))
    if changes.metal_cap:
        own = "metal_cap" if "metal_cap" in loaded else quote(changes.metal_cap)
        caps.append(f"metal_cap={own}")
    if changes.slots:
        lines += [
            f"slots = {wrap(sorted(changes.slots), 8)}",
            _write_removal(caps),
        ]
    if changes.drawn:
        amounts = [
            f"    {quote(name)}: {quote(amount) if '%' in amount else amount},"
            for name, amount in sorted(changes.drawn.items())
        ]
        lines += [
            "amounts = {",
            *amounts,
            "}",
            f"slots = pm.draw_blocks(framework, amounts, seed={changes.seed})",
            _write_removal(caps),
        ]
    return lines


def _write_removal(caps: Sequence[str]) -> str:
    """Return the line that takes out ``slots``."""
    arguments = ", ".join(["framework", "slots", *caps])
    return f"framework = pm.remove_blocks({arguments})"
