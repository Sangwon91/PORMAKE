"""Metal atoms and the carbon atoms that do not bind them.

A linker that ends in carbon suits carboxylates. On a bare metal atom it makes a bond
that no framework has, and only the chemistry of the carbon atom tells so.
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..blocks.metals import needs_donor


def describe_carbon_on_metals(
    symbols: Sequence[str], bonds: NDArray[np.int64], joints: NDArray[np.int64]
) -> str:
    """Say which metal atoms are bonded to carbon atoms that do not bind them.

    Parameters
    ----------
    symbols : sequence of str
        The element of every atom.
    bonds : numpy.ndarray of shape (n_bonds, 2)
        All bonds, which tell what kind of group a carbon atom belongs to.
    joints : numpy.ndarray of shape (n_joints, 2)
        Those to look at.

    Returns
    -------
    str
        A few sentences, or nothing if there are no such bonds.
    """
    neighbors: defaultdict[int, list[int]] = defaultdict(list)
    for i, j in bonds.tolist():
        neighbors[i].append(j)
        neighbors[j].append(i)
    pairs: list[tuple[int, int]] = joints.tolist()
    metals = [
        symbols[metal]
        for i, j in pairs
        for metal, carbon in ((i, j), (j, i))
        if needs_donor(symbols[metal])
        and symbols[carbon] == "C"
        and not _binds_metals(carbon, symbols, neighbors)
    ]
    if not metals:
        return _chelate_on_carbon(symbols, neighbors, pairs)
    return (
        f"{len(metals)} bonds between building blocks join "
        f"{', '.join(sorted(set(metals)))} to carbon atoms that do not bind metal "
        "atoms, unlike those of cyanide, carbonyl, alkynyl and carbene groups. "
        "Choose linkers that end in nitrogen or oxygen, such as E_pyrazine or "
        "E_bipyridine."
    )


_CARBON_DONOR = {("C", "N"), ("C", "O"), ("C", "S")}


def _chelate_on_carbon(
    symbols: Sequence[str],
    neighbors: dict[int, list[int]],
    pairs: list[tuple[int, int]],
) -> str:
    """Find carboxylate carbon atoms given two more donor bonds."""
    donors: defaultdict[int, list[int]] = defaultdict(list)
    for i, j in pairs:
        for c, d in ((i, j), (j, i)):
            if (symbols[c], symbols[d]) in _CARBON_DONOR:
                donors[c].append(d)
    for carbon, ends in donors.items():
        if len(set(ends)) != 2:
            continue
        others = [i for i in neighbors[carbon] if i not in ends]
        if len(others) == 2 and all(
            symbols[o] == "O"
            and any(needs_donor(symbols[j]) for j in neighbors[o])
            for o in others
        ):
            return (
                "A chelating group binds to carboxylate carbon atoms. "
                "Use a node with exposed metal atoms, or a linker that "
                "ends in carbon, such as E14."
            )
    return ""


def _binds_metals(
    carbon: int, symbols: Sequence[str], neighbors: dict[int, list[int]]
) -> bool:
    """Tell whether carbon atoms like this one are known to bind metal atoms.

    That of a cyanide, carbonyl or alkynyl group has one other neighbor. That of a
    carbene lies between hetero atoms, one of them a nitrogen atom with three
    bonds. In a triazine or tetrazine ring nitrogen has only two.
    """
    others = [i for i in neighbors[carbon] if not needs_donor(symbols[i])]
    if len(others) <= 1:
        return True
    return all(symbols[i] in ("N", "O", "S") for i in others) and any(
        symbols[i] == "N" and len(neighbors[i]) == 3 for i in others
    )
