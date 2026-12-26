"""Take a framework apart into what its bonds and blocks hold together."""

import numpy as np

from ..assembly.framework import Framework, bond_images_of
from ..assembly.owners import Owners
from ..nets.periodic_graph import Component, PeriodicGraph, components

# Layers of one cell are equal if a translation brings every atom this close to
# one of the other layer (angstrom).
SAME_LAYER = 0.1


def find_pieces(framework: Framework, owners: Owners | None) -> list[Component]:
    """Take a framework apart into what its bonds and blocks hold together.

    A block is one piece even where no bond is listed, for example between two
    parts that a hydrogen bond joins.
    """
    images = bond_images_of(framework)
    bonds = np.reshape(framework.bonds, (-1, 2)).astype(int)
    if owners is not None:
        _, first, group = np.unique(
            owners.slots, return_index=True, return_inverse=True
        )
        links = np.column_stack([first[group.ravel()], np.arange(len(group))])
        bonds = np.vstack([bonds, links])
        still = np.zeros((len(group), 3), dtype=int)
        images = np.vstack([images, owners.joined(framework, still)])
    real = (bonds[:, 0] != bonds[:, 1]) | images.any(axis=1)
    return components(
        PeriodicGraph(len(framework.atoms), bonds[real], images[real])
    )


DIRECTIONS = {
    0: "in no direction",
    1: "in one direction only, so it consists of rods",
    2: "in two directions only, so it consists of layers",
    3: "in three directions",
}
