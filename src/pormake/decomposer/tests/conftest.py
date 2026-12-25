"""Crystals in other descriptions, and nets that are not bundled."""

import sys

import ase.build
import numpy as np
import pytest

import pormake as pm
from pormake.nets.net import NetDescription, NetNode

# Angle of the cell, space group, length of its edges, neighbors and place of a node.
LAYERS = {
    "hcb": (120.0, "P6/mmm", 3**0.5, 3, (1 / 3, 2 / 3, 0.0)),
    "sql": (90.0, "P4/mmm", 1.0, 4, (0.0, 0.0, 0.0)),
}


@pytest.fixture(scope="session")
def disguise():
    """Describe a crystal by another cell, order, origin and choice of images.

    The atoms carry no information about bonds.
    """

    def change(atoms, whole, seed=0):
        rng = np.random.default_rng(seed)
        larger = ase.build.make_supercell(atoms, np.array(whole))
        larger = larger[rng.permutation(len(larger))]
        larger.positions += rng.integers(-2, 3, (len(larger), 3)) @ larger.cell
        larger.positions += rng.random(3) * 10
        larger.info.clear()
        return larger

    return change


@pytest.fixture
def equal_hashes(monkeypatch):
    """Let everything have the same hash in the modules of the decomposer.

    Two hashes are equal more often where Python has 32 bits, as in a browser.
    """
    for name, module in list(sys.modules.items()):
        if name.startswith("pormake.decomposer"):
            monkeypatch.setattr(module, "hash", lambda _: 0, raising=False)


@pytest.fixture(scope="session")
def layer():
    """Return a layer net by name."""

    def make(name):
        angle, group, a, coordination, position = LAYERS[name]
        return pm.Topology.from_net(
            NetDescription(
                name=name,
                space_group=group,
                cell=(a, a, 10.0, 90.0, 90.0, angle),
                nodes=(NetNode("V1", coordination, position),),
                edges=(),
                periodicity=2,
            )
        )

    return make
