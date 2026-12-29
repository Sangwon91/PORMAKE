"""Pack finished frameworks: stack layers, and put nets into each other.

A builder returns one framework in one arrangement. Layers lie right above each
other, and a net that repeats in all directions stands alone in its cell. Many
materials consist of the same pieces, packed in another way:

* :func:`stack_layers` slips, staggers or slants the layers of a
  two-dimensional framework;
* :func:`interpenetrate` puts several copies of a three-dimensional framework
  into each other, and :func:`max_interpenetration` tells how many have room.

All of them take a finished :class:`~pormake.assembly.framework.Framework` and return a
new one, so they work with both builders and with structures that were relaxed or
edited. The pieces stay rigid.

The rules are geometric. They say what has room, not which packing a material
adopts. *Room* is the smallest distance between atoms of different pieces, divided
by the sum of their van der Waals radii. Below ``CLASH_FRACTION`` of
:mod:`~pormake.assembly.contacts` the pieces overlap.

If ``info`` of the given framework has ``min_contact``, that of the result is
measured anew. It is left out if atoms were added or removed, because then nobody
knows which of them are blocks.

What was asked for and what was chosen is in ``info["packing"]``, a dictionary
with these entries:

``kind``
    ``"layers"`` or ``"interpenetration"``.
``summary``
    One line of text, which CIF files repeat.
``copies``
    Number of layers per cell, or of copies of the given framework.
``copy_of_atom``
    For each atom the layer or copy it belongs to, from 0.
``room``
    See above; infinite for a single copy.
``stacking``, ``offsets``, ``spacing``, ``slip``, ``direction``
    Only for layers. ``offsets`` can be passed to :func:`stack_layers` as
    ``stacking`` to repeat the result. ``slip`` and ``direction`` are ``None``
    where they do not apply.
``inverted``, ``shifts``
    Only for copies. ``shifts`` can be passed to :func:`interpenetrate` as
    ``shift`` to repeat the result.
"""

import math
from typing import Literal, NamedTuple, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..assembly.contacts import CLASH_FRACTION
from ..assembly.framework import Framework, check_framework
from ..platform.ase_values import cell_of
from ..platform.log import logger
from .copying import (
    CopyPacking,
    LayerPacking,
    Placement,
    assemble,
    summarize_layers,
    whole,
)
from .interpenetration import Nets, explain_no_room
from .stacked_layers import (
    Layer,
    best_direction,
    explain_overlap,
    find_layer,
    pore_offset,
)
from .surroundings import centered


class MostCopies(NamedTuple):
    """How many interpenetrating copies of a framework fit, and which.

    Attributes
    ----------
    copies : int
        The largest number of copies that fit, including the given framework.
    inverted : bool
        Whether they fit only if every second copy is inverted.
    room : float
        The smallest distance between atoms of different copies, divided by the sum
        of their van der Waals radii, at the best position; infinite for one copy.
    """

    copies: int
    inverted: bool
    room: float


#: What a packing consists of: layers on top of each other, or nets in each other.
type PackingKind = Literal["layers", "interpenetration"]
#: The ways to stack layers that have a name, see :func:`stack_layers`.
type Stacking = Literal["eclipsed", "inclined", "serrated", "staggered", "abc"]

STACKINGS: tuple[Stacking, ...] = get_args(Stacking.__value__)

# How far a layer moves if nothing is said (angstrom). It is a typical value and no
# prediction: whoever knows the slip of a material passes it.
USUAL_SLIP = 1.7


def has_slip(stacking: Stacking) -> bool:
    """Tell whether a layer moves by a length that one can choose."""
    match stacking:
        case "inclined" | "serrated":
            return True
        case "eclipsed" | "staggered" | "abc":
            return False


def layers_per_cell(stacking: Stacking) -> int:
    """Return how many layers it takes until they repeat."""
    match stacking:
        case "eclipsed" | "inclined" | "abc":
            return 1
        case "serrated" | "staggered":
            return 2


def stack_layers(
    framework: Framework,
    stacking: Stacking | ArrayLike,
    *,
    slip: float | None = None,
    direction: float | None = None,
    spacing: float | None = None,
) -> Framework:
    """Stack the layers of a two-dimensional framework in another way.

    =============  =================  ========================================
    ``stacking``   Layers per cell    Offset from one layer to the next
    =============  =================  ========================================
    ``eclipsed``   1                  none
    ``inclined``   1, slanted cell    ``slip``, always the same way
    ``serrated``   2                  ``slip``, back and forth
    ``staggered``  2                  a node lies above the middle of the
                                      largest pore, and back
    ``abc``        1, slanted cell    the same offset, always the same way
    =============  =================  ========================================

    The middle of the pore is the point of the layer plane that is farthest from
    all atoms seen from above. The node is one with the most connections. This
    gives an offset of (1/3, 2/3) in ``hcb``, (1/2, 1/2) in ``sql`` and (1/2, 0)
    in ``kgm``. If there are several such offsets, the one with the least contact
    between the layers is taken.

    Parameters
    ----------
    framework : Framework
        A framework that repeats in two directions. It is not changed. Several
        layers in one cell that differ by a translation only are taken apart and
        stacked anew. Different, interlocked or unevenly spaced layers are
        stacked together as one unit, and "layer" means this unit below.
    stacking : str or sequence of (float, float)
        A name from the table, or the offset from each layer to the next in
        fractions of the two repeating cell vectors, which are the first two of
        the result. The cell gets as many layers as there are offsets, and the
        last one leads to the first layer of the next cell: ``[(0.1, 0)]``
        slants the cell, ``[(0.1, 0), (-0.1, 0)]`` goes back and forth.
    slip : float, optional
        Length of the offset in angstrom for ``inclined`` and ``serrated``, by
        default 1.7. The other stackings refuse it.
    direction : float, optional
        Direction of this offset, in degrees from the first cell vector towards
        the second one. By default, the direction that minimizes interlayer
        contact (where atoms avoid lying directly on top of each other).
    spacing : float, optional
        Distance from one layer to the next in angstrom, measured at right angles
        to the layers. This is what papers report: 3.46 for COF-5, and half of the
        cell length of 6.7 for the two layers of COF-1. By default it stays what
        it is. A corrugated layer needs more than a flat one.

    Returns
    -------
    Framework
        The new framework, with its atoms folded into the cell. All bonds are as
        long as before. ``info`` describes the new cell, and ``info["packing"]``
        what was chosen, see the description of this module.

    Raises
    ------
    ValueError
        If the framework does not consist of parallel layers, or if an argument
        is invalid.

    Notes
    -----
    A warning is logged if atoms in different layers overlap, stating the
    spacing needed to avoid overlap.

    Examples
    --------
    The node above the middle of the pore, in every second layer:

    >>> import pormake as pm
    >>> database = pm.Database()
    >>> layers = pm.Builder().build_by_type(
    ...     database.get_topo("hcb"),
    ...     {0: database.get_bb("N10")},
    ...     {(0, 0): database.get_bb("E14")},
    ... )
    >>> staggered = pm.stack_layers(layers, "staggered")
    >>> staggered.info["packing"]["summary"]
    'staggered, 2 layers per cell, 6.18 angstrom apart'
    """
    check_framework(framework)
    given = _read_stacking(stacking)
    slips = isinstance(given, str) and has_slip(given)
    if not slips and not (slip is None and direction is None):
        raise ValueError(
            "slip and direction are for 'inclined' and 'serrated' only; to move "
            "the layers in another way, pass their offsets as stacking"
        )
    slip = USUAL_SLIP if slip is None else slip
    if direction is not None and not math.isfinite(direction):
        raise ValueError(f"direction must be a finite angle: {direction}")
    if not (slip >= 0 and math.isfinite(slip)):
        raise ValueError(f"slip must be a length in angstrom: {slip}")
    if spacing is not None and not (spacing > 0 and math.isfinite(spacing)):
        raise ValueError(f"spacing must be positive: {spacing}")

    layer = find_layer(framework)
    spacing = layer.spacing if spacing is None else float(spacing)
    match given:
        case str():
            name = given
            steps, angle = _choose_steps(given, layer, slip, direction, spacing)
        case np.ndarray():
            name, steps, angle = "custom", given, None

    n = len(steps)
    room = layer.room(steps, spacing)
    cell = np.vstack(
        [
            layer.plane,
            centered(steps.sum(axis=0)) @ layer.plane
            + n * spacing * layer.normal,
        ]
    )
    # The middle of the first layer comes to lie at half the spacing, as the
    # builder places it, so that the face of the cell cuts no flat layer.
    start = spacing / 2 - (layer.bottom + layer.top) / 2
    shifts = [
        steps[:k].sum(axis=0) @ layer.plane
        + (start + k * spacing) * layer.normal
        for k in range(n)
    ]
    packing: LayerPacking = {
        "kind": "layers",
        "summary": summarize_layers(name, n, spacing),
        "stacking": name,
        "copies": n,
        "offsets": steps,
        "spacing": spacing,
        "slip": None if angle is None else float(slip),
        "direction": angle,
        "room": room,
    }
    if room < CLASH_FRACTION:
        logger.warning("%s", explain_overlap(layer, steps, spacing, room))
    return assemble(
        framework,
        layer.unit,
        [Placement(1, s) for s in shifts],
        cell,
        packing,
    )


def interpenetrate(
    framework: Framework,
    copies: int = 2,
    *,
    shift: ArrayLike | None = None,
    inverted: bool = False,
) -> Framework:
    """Build a framework of several interpenetrating copies.

    The framework has to repeat in three directions. Without ``shift``, one
    translation relates each copy to the next. All translations that lead back
    to the net after ``copies`` steps are tried, and the one with the largest
    distance between the copies is taken. This is the usual kind of
    interpenetration.

    Parameters
    ----------
    framework : Framework
        A framework that repeats in three directions. It is not changed. If it
        consists of several nets already, all of them are copied together.
    copies : int, optional
        Number of copies of the framework in the result, the given one included.
    shift : array_like, optional
        Translation vectors in fractional cell coordinates: either one vector
        applied repeatedly from each copy to the next, or a sequence giving the
        offset of each additional copy from the first.
    inverted : bool, optional
        Whether every second copy is inverted through a point, so that a chiral
        framework is paired with its mirror image. Its position is then not
        limited to such translations, and the best one is searched for. With
        ``shift``, these copies are inverted through the origin of the cell
        first and moved afterwards.

    Returns
    -------
    Framework
        The new framework in the same cell, with its atoms folded into it.
        Atoms of one copy need not be consecutive. For example, all nodes can
        come before all linkers. ``info["packing"]["copy_of_atom"]`` gives the
        copy number of each atom, starting at 0.

    Raises
    ------
    ValueError
        If the framework does not repeat in three directions, or if that many
        copies cannot fit without overlap (the message states the maximum number
        that fit).

    Notes
    -----
    Real nets may deform or shift relative to each other to avoid clashes or
    make contact. Here the copies are kept rigid, so the result applies to the
    framework as given. Copies that overlap because of a given ``shift`` cause a
    warning.

    Examples
    --------
    >>> import pormake as pm
    >>> database = pm.Database()
    >>> mof = pm.Builder().build_by_type(
    ...     database.get_topo("pcu"),
    ...     {0: database.get_bb("N16")},
    ...     {(0, 0): database.get_bb("E14")},
    ... )
    >>> two = pm.interpenetrate(mof, 2)
    >>> len(mof.atoms), len(two.atoms)
    (424, 848)
    >>> two.info["packing"]["shifts"]
    array([[0.25, 0.25, 0.25]])
    >>> copies = two.info["packing"]["copy_of_atom"]
    >>> second = two.atoms[copies == 1]
    >>> len(second)
    424
    """
    copies = _count(copies, "copies")
    nets = Nets(framework)
    if shift is not None:
        shifts = _given_shifts(shift, copies)
        room = nets.room(shifts, inverted)
        if room < CLASH_FRACTION:
            logger.warning(
                "The copies overlap: atoms of different copies come as close "
                "as %.0f%% of their van der Waals distance, and less than "
                "%.0f%% is too close. Omit shift to search for the best "
                "position.",
                100 * room,
                100 * CLASH_FRACTION,
            )
    elif copies == 1:
        shifts, room = np.zeros((1, 3)), np.inf
    else:
        found = nets.arrange(copies, inverted)
        if found is None:
            raise ValueError(explain_no_room(nets, copies, inverted))
        shifts, room = found

    cell = cell_of(framework.atoms)
    signs = [-1 if inverted and k % 2 else 1 for k in range(copies)]
    summary = f"{copies} interpenetrating cop{'ies' if copies > 1 else 'y'}"
    if copies == 1:
        summary = "1 copy"
    elif inverted:
        summary += ", every second one inverted"
    packing: CopyPacking = {
        "kind": "interpenetration",
        "summary": summary,
        "copies": copies,
        "inverted": bool(inverted),
        "shifts": shifts[1:],
        "room": room,
    }
    placements = [
        Placement(sign, vector)
        for sign, vector in zip(signs, shifts @ cell, strict=True)
    ]
    return assemble(framework, whole(framework), placements, cell, packing)


def max_interpenetration(framework: Framework, limit: int = 20) -> MostCopies:
    """Return how many interpenetrating copies of a framework fit.

    The answer says what to ask :func:`interpenetrate` for::

        most = pm.max_interpenetration(framework)
        nets = pm.interpenetrate(framework, most.copies, inverted=most.inverted)

    Parameters
    ----------
    framework : Framework
        A framework that repeats in three directions.
    limit : int, optional
        Largest number that is tried.

    Returns
    -------
    copies : int
        Largest number of copies (including the original) that fit without
        overlap when a single translation relates each copy to the next, or 1 if
        no second copy fits. Smaller counts need not fit: three copies may
        collide where four do not.
    inverted : bool
        True if no translated copy fits but an inverted copy does (``copies`` is
        then 2). For a chiral framework, the inverted copy is its mirror image.
    room : float
        Shortest distance between atoms of different copies, as a fraction of
        the sum of their van der Waals radii; infinite if only one copy fits.

    Raises
    ------
    ValueError
        If the framework does not repeat in three directions.

    Notes
    -----
    This is an upper bound from the size of the atoms, not a prediction. Materials
    often have fewer nets, because guests fill the space. Look at ``room``, too:
    the nets of COF-300 and COF-320 are at 0.95 of the van der Waals distance or
    more. A second net of HKUST-1, which no one has found, would be at 0.85 and
    still counts, since nets in a crystal can bend out of the way of each other.

    If translated copies fit, inverted copies are not tried because that search
    takes long. Sometimes one additional copy can fit with inversion, which
    ``interpenetrate(framework, copies + 1, inverted=True)`` can test.
    """
    limit = _count(limit, "limit")
    return MostCopies(*Nets(framework).largest(limit))


def _count(value: object, name: str) -> int:
    """Return a positive integer."""
    is_number = isinstance(value, int | float | np.integer | np.floating)
    # Neither infinity nor NaN pass both comparisons.
    if (
        is_number
        and not isinstance(value, bool)
        and value >= 1
        and value % 1 == 0
    ):
        return int(value)
    raise ValueError(f"{name} must be a positive integer, not {value!r}")


def _read_stacking(
    stacking: Stacking | ArrayLike,
) -> Stacking | NDArray[np.float64]:
    """Return the name of a stacking, or the offsets that the user listed."""
    match stacking:
        case str():
            if stacking in STACKINGS:
                return stacking
            raise ValueError(
                f"unknown stacking {stacking!r}; choose one of "
                f"{', '.join(STACKINGS)}, or list the offset from each layer to "
                "the next, for example [(0.5, 0), (-0.5, 0)]"
            )
        case _:
            steps = np.array(stacking, dtype=float)
    if steps.ndim != 2 or steps.shape[1] != 2 or not len(steps):
        raise ValueError(
            "stacking must be a name or a list with one pair of numbers for "
            f"each layer, like [(0.5, 0), (-0.5, 0)], not {stacking!r}"
        )
    if not np.isfinite(steps).all():
        raise ValueError("the offsets of the layers must be finite numbers")
    return steps


def _choose_steps(
    stacking: Stacking,
    layer: Layer,
    slip: float,
    direction: float | None,
    spacing: float,
) -> tuple[NDArray[np.float64], float | None]:
    """Return the offsets of a stacking with a name, and the direction of a slip."""
    match stacking:
        case "eclipsed":
            return np.zeros((1, 2)), None
        case "inclined" | "abc":
            signs = [1]
        case "serrated" | "staggered":
            signs = [1, -1]
    match stacking:
        case "inclined" | "serrated":
            if direction is None:
                direction = best_direction(layer, slip, signs, spacing)
            angle = float(direction)
            return np.outer(signs, layer.slipped(slip, angle)), angle
        case "staggered" | "abc":
            return np.outer(signs, pore_offset(layer, signs, spacing)), None


def _given_shifts(shift: ArrayLike, copies: int) -> NDArray[np.float64]:
    """Return the position of every copy, the first one at 0."""
    given = np.array(shift, dtype=np.float64)
    if not np.isfinite(given).all():
        raise ValueError("shift must consist of finite numbers")
    if given.shape == (3,):
        return np.arange(copies)[:, None] * given
    if given.size == 0 and copies == 1:
        return np.zeros((1, 3))
    if given.shape != (copies - 1, 3):
        raise ValueError(
            f"shift must be one vector of three numbers, or a list of "
            f"{copies - 1} such vectors for {copies} copies, not an array of "
            f"shape {given.shape}"
        )
    return np.vstack([np.zeros(3), given])
