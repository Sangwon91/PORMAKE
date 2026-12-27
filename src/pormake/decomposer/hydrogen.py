"""Add the hydrogen atoms whose places follow from the shape of a carbon atom."""

from collections.abc import Sequence

import ase
import numpy as np

from .crystal import Crystal
from .valence import CH_BOND, MissingHydrogen


def with_hydrogen(
    crystal: Crystal, missing: Sequence[MissingHydrogen]
) -> Crystal:
    """Return a crystal with more hydrogen atoms.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    missing : list of MissingHydrogen
        What it lacks. Atoms without directions are left as they are, because
        a methyl group can turn.

    Returns
    -------
    Crystal
        The new atoms follow the others. A note says how many there are.
    """
    defined = [m for m in missing if m.directions is not None]
    if not defined:
        return crystal
    owners = np.repeat([m.atom for m in defined], [m.count for m in defined])
    directions = np.vstack(
        [m.directions for m in defined if m.directions is not None]
    )
    n, n_new = len(crystal.atoms), len(owners)
    hydrogen = ase.Atoms(
        f"H{n_new}",
        crystal.atoms.positions[owners] + CH_BOND * directions,
    )
    types = crystal.bond_types
    left = sum(m.count for m in missing if m.directions is None)
    note = f"{n_new} hydrogen atoms were added to carbon atoms."
    if left:
        note += (
            f" {left} others were not, because they belong to groups that can "
            "rotate."
        )
    return Crystal(
        crystal.name,
        crystal.atoms + hydrogen,
        np.vstack(
            [crystal.bonds, np.column_stack([owners, n + np.arange(n_new)])]
        ),
        np.vstack([crystal.bond_images, np.zeros((n_new, 3), dtype=int)]),
        None if types is None else [*types, *["S"] * n_new],
        [*crystal.labels, *(f"H({crystal.labels[i]})" for i in owners)],
        np.append(crystal.occupancies, crystal.occupancies[owners]),
        crystal.set_aside,
        [*crystal.notes, note],
        crystal.warnings,
        crystal.conflicts,
        crystal.contacts,
    )
