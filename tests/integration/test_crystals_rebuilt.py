"""PORMAKE builds crystals from the literature again from their parts."""

import pytest
from reference_crystals import ANSWERS, crystals, taken_apart

from pormake.decomposer.proof import SETTLED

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
}
_CROWDED = {
    "STA-12-Ni": "each linker holds a rod at five places, more than the "
    "builder of rods can pair up"
}


@pytest.mark.parametrize(
    "name",
    crystals(sorted(set(ANSWERS) - {"MIL-100-Fe"}), expected_failures=_CROWDED),
)
def test_crystal_is_built_again(name):
    proof = taken_apart(name).verify()

    assert proof.is_complete
    assert proof.worst("parts").max_heavy_displacement < 0.3
    own = proof.worst("own net")
    assert not own.reason
    assert own.without_twist < _LIMITS.get(name, 0.3)
    assert own.cell_change < 0.01


@pytest.mark.parametrize(
    "name",
    crystals(
        ["COF-300", "MOF-801", "PCN-225", "ZIF-8"],
        expected_failures={
            "COF-300": "one of its seven nets, alone, settles to a cell that is "
            "wider and shorter than that of the crystal"
        },
    ),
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
