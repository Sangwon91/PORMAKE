"""Helpers for scripts: read files, find bonds.

Scripts written for version 0.2 import them from here. PORMAKE itself imports
them from the modules below, which now hold the functions formerly defined here.
"""

from pathlib import Path

import ase
import numpy as np
from numpy.typing import NDArray

from ..blocks.block_file import (
    read_building_block_xyz,
    write_building_block_xyz,
)
from ..blocks.metals import METAL_LIKE
from ..nets.neighbor_list import covalent_neighbor_list
from ..platform.cif import write_molecule_cif

__all__ = [
    "METAL_LIKE",
    "bound_values",
    "covalent_neighbor_list",
    "read_budiling_block_xyz",
    "read_building_block_xyz",
    "read_cgd",
    "write_building_block_xyz",
    "write_molecule_cif",
]


def bound_values(
    x: NDArray[np.float64], eps: float = 1e-4
) -> NDArray[np.float64]:
    """Nudge fractional coordinates away from the exact cell boundary.

    Values that sit essentially at 0 or 1 are pushed inward by ``eps``.
    Fractional coordinates lying exactly on a periodic boundary cause
    ambiguous wrapping and edge-case artifacts when neighbor lists are
    rebuilt, so this clamp keeps positions strictly inside ``(0, 1)``.

    Parameters
    ----------
    x : numpy.ndarray
        Array of fractional coordinates.
    eps : float, optional
        Minimum distance to keep from the 0 and 1 boundaries.

    Returns
    -------
    numpy.ndarray
        Coordinates with values near 0 replaced by ``eps`` and values
        near 1 replaced by ``1 - eps``.
    """
    # Whole numbers cannot be moved by less than 1.
    x = np.asarray(x, dtype=float)
    x = np.where(np.abs(x - 0) < eps, np.full_like(x, 0 + eps), x)
    x = np.where(np.abs(x - 1) < eps, np.full_like(x, 1 - eps), x)

    return x


def read_cgd(
    filename: str | Path, node_symbol: str = "C", edge_center_symbol: str = "O"
) -> ase.Atoms:
    """Read a ``.cgd`` net file into an :class:`ase.Atoms` topology.

    Returns the geometry that :class:`~pormake.nets.topology.Topology` builds
    from the file: one atom per node, then one per edge center, for the
    whole unit cell. Use ``Topology`` to get the connectivity as well;
    it does not follow from the positions alone.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the ``.cgd`` net file.
    node_symbol : str, optional
        Element symbol used as a placeholder for net nodes.
    edge_center_symbol : str, optional
        Element symbol used as a placeholder for edge centers.

    Returns
    -------
    ase.Atoms
        The net, with ``tags`` encoding the node type (``>= 0``) or edge
        type (``< 0``) and ``info`` holding ``"spacegroup"``, ``"name"``
        and the per-site coordination numbers ``"cn"``.
    """
    # Deferred, as scripts that only want the other helpers need no nets.
    from ..nets.topology import Topology

    atoms = Topology(filename).atoms
    atoms.set_chemical_symbols(
        [
            node_symbol if tag >= 0 else edge_center_symbol
            for tag in atoms.get_tags()
        ]
    )
    return atoms


#: Former, misspelled name, kept for existing callers.
read_budiling_block_xyz = read_building_block_xyz
