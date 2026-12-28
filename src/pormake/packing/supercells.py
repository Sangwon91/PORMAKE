"""Make the cell of a finished framework larger."""

import dataclasses
from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..assembly.edge_cells import cells_of_nodes
from ..assembly.framework import (
    Framework,
    bond_images_of,
    check_framework,
)
from ..platform.ase_values import cell_of
from .copying import Placement, carry_info, order_atoms, summarize_layers, whole
from .packing import PackingKind


def make_supercell(
    framework: Framework, repeats: int | Iterable[int]
) -> Framework:
    """Return the same framework in a larger cell.

    Without a supercell, any block removed with
    :func:`~pormake.assembly.defects.remove_blocks` is missing in every cell of
    the crystal. In a supercell, only one of several cells has the defect.

    Parameters
    ----------
    framework : Framework
        Any framework. It is not modified.
    repeats : int or iterable of int
        Number of repetitions along the three cell vectors (three integers), or
        a single integer applied to all three.

    Returns
    -------
    Framework
        Bonds crossing unit-cell boundaries continue into the adjacent cell, and
        all atoms are wrapped into the new cell. ``info`` describes the larger
        cell. If ``i`` is a slot of the given net, which has ``n`` of them, it
        is slot ``((a * repeats[1] + b) * repeats[2] + c) * n + i`` in the cell
        ``(a, b, c)``, the same as in ``framework.info["topology"] * repeats``.
        A :class:`~pormake.PeriodicBuilder` can give a framework on that net other
        cell vectors, which differ by whole periods of the rods. It is the same
        framework, but if a block is missing in each cell, the places where it is
        missing form another pattern.

    Raises
    ------
    ValueError
        If ``repeats`` does not specify one or three positive integers.
    """
    check_framework(framework)
    numbers = _read(repeats)
    old = cell_of(framework.atoms)
    steps = np.array([*np.ndindex(*numbers.tolist())])
    unit, n = whole(framework), len(framework.atoms)
    placements = [Placement(1, shift) for shift in steps @ old]
    cell = numbers[:, np.newaxis] * old

    atoms = framework.atoms.copy()
    # A constraint names atoms by numbers that change.
    atoms.set_constraint()
    atoms = atoms[np.tile(np.arange(n), len(steps))]
    atoms.set_cell(cell)
    # Folded atoms would come next to the same block of another cell.
    cells = unit.cells
    if unit.owners is None and "packing" in framework.info:
        cells = _join_layers(framework)
    atoms.positions += ((steps[:, np.newaxis] + cells) @ old).reshape(-1, 3)

    first, second = np.reshape(framework.bonds, (-1, 2)).astype(int).T
    images = bond_images_of(framework) + cells[first] - cells[second]
    reached = steps[:, np.newaxis] + images
    strides = np.array([numbers[1] * numbers[2], numbers[2], 1])
    bonds = np.stack(
        [
            first + n * np.arange(len(steps))[:, np.newaxis],
            second + n * (reached % numbers @ strides),
        ],
        axis=-1,
    ).reshape(-1, 2)

    info = carry_info(framework, unit, placements, cell)
    if unit.part is not None:
        info["topology"] = unit.part.net * numbers.tolist()
        if "junctions" in info:
            info["junctions"] = _repeat_junctions(framework.info, numbers)
    # The surroundings of every atom are the same.
    if "min_contact" in framework.info:
        info["min_contact"] = framework.info["min_contact"]
    if info.get("supercell") is not None:
        info["supercell"] = tuple((info["supercell"] * numbers).tolist())
    order = order_atoms(unit, len(steps), info)
    if "packing" in framework.info:
        info["packing"] = _repeat_packing(
            framework.info["packing"], numbers, steps, order
        )
    return Framework(
        atoms[order],
        np.argsort(order)[bonds],
        framework.bond_types * len(steps),
        info=info,
        wrap=True,
        bond_images=(reached // numbers).reshape(-1, 3),
    )


def _repeat_junctions(
    info: dict[str, Any], numbers: NDArray[np.int64]
) -> list[Any]:
    """Return the joints of all cells. One can lead to the node of the next cell."""
    net, joints = info["topology"], info["junctions"]
    ends = cells_of_nodes(net, info["located_bbs"], joints)
    return [
        dataclasses.replace(
            junction,
            edge=junction.edge + net.n_slots * k,
            node=junction.node
            + net.n_slots
            * int(np.ravel_multi_index(step + end, numbers, mode="wrap")),
        )
        for k, step in enumerate(np.ndindex(*numbers.tolist()))
        for junction, end in zip(joints, ends, strict=True)
    ]


def _read(repeats: int | Iterable[int]) -> NDArray[np.int64]:
    """Return three whole numbers above 0."""
    match repeats:
        case Iterable():
            given = np.array([*repeats])
        case _:
            given = np.array(repeats)
    if (
        given.shape not in ((), (3,))
        or given.dtype.kind not in "iu"
        or (given < 1).any()
    ):
        raise ValueError(
            "repeats must be a whole number above 0, or three of them, one for "
            f"each cell vector: {repeats!r}"
        )
    return np.broadcast_to(given, 3).astype(int)


def _join_layers(framework: Framework) -> NDArray[np.int64]:
    """Return cells from which the atoms of a stacked layer are side by side.

    This is for atoms that nobody can match with blocks. Those of a layer may have
    been folded to both ends of the cell.
    """
    packing = framework.info["packing"]
    kind: PackingKind = packing["kind"]
    cells = np.zeros((len(framework.atoms), 3), dtype=int)
    match kind:
        case "interpenetration":
            return cells
        case "layers":
            heights = framework.atoms.get_scaled_positions(wrap=False)[:, 2]
    copies = [packing["copy_of_atom"] == k for k in range(packing["copies"])]
    middles = np.array(
        [np.angle(np.exp(2j * np.pi * heights[own]).mean()) for own in copies]
    ) / (2 * np.pi)
    # All others lie above the first one.
    middles = middles[0] + (middles - middles[0]) % 1
    for own, middle in zip(copies, middles, strict=True):
        cells[own, 2] = -np.rint(heights[own] - middle)
    return cells


def _repeat_packing(
    packing: dict[str, Any],
    repeats: NDArray[np.int64],
    steps: NDArray[np.int64],
    order: NDArray[np.int64],
) -> dict[str, Any]:
    """Return what ``info["packing"]`` says about a larger cell.

    Copies of a net go on through all cells. Along the third vector, the cell holds
    more layers than before. Their offsets are known up to vectors of the given cell,
    which lead to equal places of a layer.

    Parameters
    ----------
    packing : dict
        That of the given framework.
    repeats : numpy.ndarray of int, shape (3,)
    steps : numpy.ndarray of int, shape (n, 3)
        All cells that are put together.
    order : numpy.ndarray of int
        How the atoms of all cells are listed in the end.
    """
    copies = np.tile(packing["copy_of_atom"], (len(steps), 1))
    result = dict(packing)
    kind: PackingKind = packing["kind"]
    match kind:
        case "layers":
            copies = copies + packing["copies"] * steps[:, 2:]
            n = packing["copies"] * int(repeats[2])
            result |= {
                "copies": n,
                "offsets": np.tile(packing["offsets"], (repeats[2], 1))
                / repeats[:2],
                "summary": summarize_layers(
                    packing["stacking"], n, packing["spacing"]
                ),
            }
        case "interpenetration":
            result["shifts"] = np.reshape(packing["shifts"], (-1, 3)) / repeats
    return {**result, "copy_of_atom": copies.ravel()[order]}
