"""PORMAKE builds crystals from the literature again from their parts."""

import pytest

from pormake.decomposer.proof import SETTLED

from .reference_crystals import ANSWERS, crystals, taken_apart

# Without hydrogen, and with linkers turned as in the crystal (angstrom).
_LIMITS = {
    # Nodes that are turned against the directions of their neighbors.
    "COF-300": 0.6,
    "COF-320": 1.3,
    "DMA-Zn-formate": 0.5,
    "MOF-801": 0.6,
    "PCN-225": 0.6,
    "SCU-100": 0.9,
    "bio-MOF-1": 0.6,
    "qtz-Zn-mIm2": 0.6,
    # The disorder leaves only a part of its atoms.
    "PCN-223": 0.6,
    # A linker without symmetry that fits in two ways.
    "MOF-177-NH2": 0.4,
    # The oxygen atoms of a node, 0.18 out of its mirror planes, leave it the
    # symmetry 4/m. It fits the same when it is turned over.
    "Zn2-bdc2-dabco": 0.4,
}
# Largest change of a length of the cell.
_CELL_LIMITS = {
    # Its rods can move apart without any strain, so the bonds leave one length open.
    "MIL-47-V": 0.015,
}


@pytest.mark.parametrize(
    "name", crystals(sorted(set(ANSWERS) - {"MIL-100-Fe"}))
)
def test_crystal_is_built_again(name):
    proof = taken_apart(name).verify()

    assert proof.is_complete
    assert proof.worst("parts").max_heavy_displacement < 0.3
    own = proof.worst("own net")
    assert not own.reason
    assert own.without_twist < _LIMITS.get(name, 0.3)
    assert own.cell_change < _CELL_LIMITS.get(name, 0.01)


@pytest.mark.parametrize(
    "name", crystals(["COF-300", "MOF-801", "PCN-225", "ZIF-8"])
)
def test_blocks_settle_on_the_ideal_net_to_where_they_are(name):
    """Bent linkers and turned nodes are off before they settle."""
    proof = taken_apart(name).verify()

    assert proof.worst("ideal net").max_heavy_displacement > 0.5
    assert proof.worst(SETTLED).max_heavy_displacement < 0.4


def test_parts_of_the_largest_crystal_are_complete():
    # 11,000 atoms. Building it again takes half a minute.
    proof = taken_apart("MIL-100-Fe").verify(seconds=0)

    assert proof.is_complete
    assert proof.is_cut
