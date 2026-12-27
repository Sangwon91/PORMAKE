"""Tell the hand of a molecule, and whether it may be changed.

A block that differs from its mirror image is chiral. For many this is only
a matter of their conformation: turning a few rings makes one hand out of the
other. A stereocenter cannot be turned over without breaking bonds, so a block
that has one is a different substance from its mirror image.
"""

import numpy as np
from ase.data import atomic_numbers
from numpy.typing import NDArray

from ..blocks.metals import METAL_LIKE

# Atoms that keep their substituents in place.
STABLE_CENTERS = [atomic_numbers[symbol] for symbol in ("C", "Si", "P", "S")]
# Bonds to these do rearrange: an oxygen atom of a phosphonate can let go of
# one metal atom and take another, and then changes places with its neighbors.
METALS = [
    atomic_numbers[symbol]
    for symbol in METAL_LIKE
    if atomic_numbers[symbol] not in STABLE_CENTERS
]


def find_stereocenters(
    numbers: NDArray[np.int64],
    bonds: NDArray[np.int64],
    *,
    joint_bonds: bool = False,
) -> NDArray[np.int64]:
    """Find the atoms that fix the hand of a molecule.

    These are C, Si, P and S atoms with four different substituents.
    Substituents count as different if their atoms or the way they are joined
    differ, but not if only their bonds to metal atoms do: the oxygen atoms
    of a phosphonate or a silicate are all alike. Other origins of a stable
    handedness, such as hindered axes, are not found.

    Parameters
    ----------
    numbers : numpy.ndarray of int
        Atomic numbers, 0 for connection points.
    bonds : numpy.ndarray of int, shape (n_bonds, 2)
        Bonded pairs of atoms.
    joint_bonds : bool, optional
        A shared point marks an end to each bond. Its other bonds belong to
        the neighbour and cannot make the block chiral.

    Returns
    -------
    numpy.ndarray of int
        Their indices.
    """
    n_atoms = len(numbers)
    is_metal = np.isin(numbers, METALS)
    neighbors: list[list[int]] = [[] for _ in range(n_atoms)]
    bonded: list[list[int]] = [[] for _ in range(n_atoms)]
    for i, j in np.asarray(bonds).tolist():
        neighbors[i].append(j)
        neighbors[j].append(i)
        if is_metal[[i, j]].any():
            continue
        if not joint_bonds or numbers[i] != 0:
            bonded[i].append(j)
        if not joint_bonds or numbers[j] != 0:
            bonded[j].append(i)
    # Atoms that differ in their surroundings, looking further each time.
    kinds = np.asarray(numbers).tolist()
    while True:
        seen = [
            (kinds[i], tuple(sorted(kinds[j] for j in bonded[i])))
            for i in range(n_atoms)
        ]
        number = {kind: k for k, kind in enumerate(sorted(set(seen)))}
        if len(number) == len(set(kinds)):
            break
        kinds = [number[kind] for kind in seen]
    return np.array(
        [
            i
            for i, near in enumerate(neighbors)
            if numbers[i] in STABLE_CENTERS
            and len(near) == len({kinds[j] for j in near}) == 4
        ],
        dtype=int,
    )
