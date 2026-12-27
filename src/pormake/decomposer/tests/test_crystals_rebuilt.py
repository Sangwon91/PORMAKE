"""PORMAKE builds crystals from the literature again from their parts."""

import pytest

import pormake as pm
from pormake.decomposer.proof import SETTLED
from pormake.nets.net import NetDescription, NetNode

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
    if name == "rho-ZMOF-Mg":
        # Its linkers lean away from the edge, even in the measured cell.
        assert own.cell_change < 1e-6
        assert own.max_heavy_displacement < 0.3


@pytest.mark.parametrize(
    "name", crystals(["COF-300", "MOF-801", "PCN-225", "ZIF-8"])
)
def test_blocks_settle_on_the_ideal_net_to_where_they_are(name):
    """Bent linkers and turned nodes are off before they settle."""
    proof = taken_apart(name).verify()

    assert proof.worst("ideal net").max_heavy_displacement > 0.5
    assert proof.worst(SETTLED).max_heavy_displacement < 0.4


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_equivalent_slots_may_be_filled_either_way_round(order):
    """The atoms of NbO have equivalent places, and the net is that of DUT-148.

    Its nodes can be turned in 8 ways. The models of the net cannot tell them apart, but
    only some settle without bending all bonds.
    """
    net = NetDescription(
        name="NbO",
        space_group="Pm-3m",
        cell=(2.0, 2.0, 2.0, 90.0, 90.0, 90.0),
        nodes=(
            NetNode("Nb", 4, (0.0, 0.5, 0.5)),
            NetNode("O", 4, (0.5, 0.0, 0.0)),
        ),
        edges=(),
    )
    nodes = [unit.block for unit in taken_apart("DUT-148").nodes]
    framework = pm.Builder().build_by_type(
        pm.Topology.from_net(net),
        {slot: nodes[n] for slot, n in enumerate(order)},
        {(0, 1): None},
    )
    assert framework.info["strain"] < 1.1


def test_both_hands_of_a_node_are_found_as_in_the_crystal():
    """Four of the eight amines in DUT-64 are propellers of the other hand.

    With one hand alone, neighboring rings are 68 degrees off the angle they prefer.
    """
    parts = taken_apart("DUT-64")
    amine, copper = sorted(
        (unit.block for unit in parts.nodes),
        key=lambda block: block.n_connection_points,
    )
    info = (
        pm.Builder()
        .build_by_type(
            pm.Database().get_topology("pto"),
            {0: amine, 1: copper},
            {(0, 1): None},
        )
        .info
    )
    crystal = parts.build().info
    assert len(info["mirrored"]) == 4
    assert abs(info["max_twist"]) < 5
    assert abs(crystal["max_twist"]) < 5
    assert info["strain"] == pytest.approx(crystal["strain"], abs=0.01)


def test_parts_of_the_largest_crystal_are_complete():
    # 11,000 atoms. Building it again takes half a minute.
    proof = taken_apart("MIL-100-Fe").verify(seconds=0)

    assert proof.is_complete
    assert proof.is_cut
