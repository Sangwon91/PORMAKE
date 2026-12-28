"""The connection points of a block, reduced to what decides how bonds meet there."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from ..assembly.twist import (
    MAX_CHAIN_BEND,
    MAX_OUT_OF_PLANE_SPREAD,
    connection_normals,
    outward_directions,
    unit,
)
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from .joint_lengths import Arm, arms_of


@dataclass(frozen=True)
class Sites:
    """The connection points of a block.

    Attributes
    ----------
    points : numpy.ndarray of shape (n, 3)
        Positions of the ``X`` atoms.
    directions : numpy.ndarray of shape (n, 3)
        Unit vectors out of the block, along the bond to each ``X`` atom.
    normals : numpy.ndarray of shape (n, 3)
        Unit normal of the planar group at each point, zero if there is none.
        A plane has no front, so the sign has no meaning.
    anchors : numpy.ndarray of int, shape (n,)
        Index of the atom each ``X`` atom is bonded to.
    lengths : numpy.ndarray of shape (n,)
        Length of that bond.
    arms : tuple of Arm
        What decides how long a bond through each point is.
    """

    points: NDArray[np.float64]
    directions: NDArray[np.float64]
    normals: NDArray[np.float64]
    anchors: NDArray[np.int64]
    lengths: NDArray[np.float64]
    arms: tuple[Arm, ...]

    @property
    def anchor_points(self) -> NDArray[np.float64]:
        """numpy.ndarray of shape (n, 3): Positions of the anchors."""
        return self.points - self.lengths[:, np.newaxis] * self.directions

    def moved(
        self,
        matrix: NDArray[np.float64],
        shift: NDArray[np.float64] | float = 0.0,
    ) -> "Sites":
        """Return the sites after a rotation or reflection and a shift."""
        return replace(
            self,
            points=self.points @ matrix + shift,
            directions=self.directions @ matrix,
            normals=self.normals @ matrix,
        )

    def ordered(self, order: Iterable[int]) -> "Sites":
        """Return some of the sites in the given order."""
        order = list(order)
        return Sites(
            self.points[order],
            self.directions[order],
            self.normals[order],
            self.anchors[order],
            self.lengths[order],
            tuple(self.arms[k] for k in order),
        )


def block_sites(block: Block) -> Sites:
    """Return the connection points of a finite or periodic block.

    Parameters
    ----------
    block : BuildingBlock or PeriodicBlock
        The block.

    Returns
    -------
    Sites
        In the order of ``block.connection_point_indices``.

    Raises
    ------
    ValueError
        If a connection point is not bonded to exactly one atom.
    """
    positions = block.atoms.positions
    match block:
        case BuildingBlock() if block.has_several_bonds:
            held = block.attached_atoms
            lengths = np.linalg.norm(
                block.connection_points
                - np.array(
                    [positions[group].mean(axis=0) for group in block.holders]
                ),
                axis=1,
            )
            return Sites(
                block.connection_points,
                outward_directions(block, held.tolist()),
                connection_normals(block),
                held,
                lengths,
                tuple(
                    arms_of(block.atoms.numbers[held], lengths, False, block)
                ),
            )
        case BuildingBlock():
            is_cut, (bonds, _) = False, distinct_bonds(block)
            vectors = positions[bonds[:, 1]] - positions[bonds[:, 0]]
        case PeriodicBlock():
            is_cut, bonds, vectors = True, block.bonds, block.bond_vectors

    bonded = defaultdict(list)
    for (i, j), vector in zip(bonds.tolist(), vectors, strict=True):
        bonded[i].append((j, vector))
        bonded[j].append((i, -vector))

    directions, normals, anchors, lengths = [], [], [], []
    for point in block.connection_point_indices.tolist():
        if len(bonded[point]) != 1:
            raise ValueError(
                f"{block.name}: connection point {point} has "
                f"{len(bonded[point])} bonds, not 1"
            )
        anchor, inward = bonded[point][0]
        anchors.append(anchor)
        lengths.append(np.linalg.norm(inward))
        directions.append(-unit(inward))
        normals.append(_group_normal(bonded, point))
    held = np.array(anchors, dtype=int)
    return Sites(
        positions[block.connection_point_indices],
        np.array(directions).reshape(-1, 3),
        np.array(normals).reshape(-1, 3),
        held,
        np.array(lengths),
        tuple(
            arms_of(block.atoms.numbers[held], np.array(lengths), is_cut, block)
        ),
    )


def distinct_bonds(bb: BuildingBlock) -> tuple[NDArray[np.int64], list[str]]:
    """Return bonds and bond types of a finite block, each bond once.

    Some files of the database list a bond in both directions.
    """
    bonds = np.sort(np.asarray(bb.bonds), axis=1)
    bonds, first = np.unique(bonds, axis=0, return_index=True)
    return bonds, [bb.bond_types[k] for k in first]


def _group_normal(
    bonded: Mapping[int, list[tuple[int, NDArray[np.float64]]]], point: int
) -> NDArray[np.float64]:
    """Return the unit normal of the planar group next to a connection point.

    Straight chains such as an alkyne are followed to their end, since they
    are conjugated with what comes after. The counterpart in
    :mod:`~pormake.assembly.twist` goes by atoms instead of bonds, which cannot tell
    the periodic images of a neighbor apart.
    """
    visited = {point}
    atom, inward = bonded[point][0]
    while atom not in visited:
        visited.add(atom)
        others = list(bonded[atom])
        back = next(
            k for k, (_, v) in enumerate(others) if np.allclose(v, -inward)
        )
        others.pop(back)
        if not others:
            break
        bonds = np.array([unit(-inward), *(unit(v) for _, v in others)])
        if len(others) == 1 and bonds[0] @ bonds[1] < -np.cos(
            np.radians(MAX_CHAIN_BEND)
        ):
            atom, inward = others[0]
            continue
        spread, axes = np.linalg.eigh(bonds.T @ bonds)
        if spread[0] < MAX_OUT_OF_PLANE_SPREAD * spread[1]:
            normal = axes[:, 0]
            # The library that finds it is free to return either sign.
            sign = np.sign(normal[np.argmax(np.abs(normal) > 1e-3)])
            upright: NDArray[np.float64] = normal * sign
            return upright
        break
    return np.zeros(3)
