"""Layers and rods are repeated along the directions that they have."""

import numpy as np
import pytest

from pormake.nets.net import NetDescription, NetNode
from pormake.nets.topology import Topology
from pormake.rods_sheets.periodic_builder import stack


@pytest.fixture(scope="module")
def layer():
    """Return the square net."""
    return Topology.from_net(
        NetDescription(
            name="sql",
            space_group="P4/mmm",
            cell=(1.0, 1.0, 10.0, 90.0, 90.0, 90.0),
            nodes=(NetNode("V1", 4, (0.0, 0.0, 0.0)),),
            edges=(),
            periodicity=2,
        )
    )


def test_two_numbers_repeat_a_layer(layer):
    short, long = layer * (2, 3), layer * (2, 3, 1)
    assert short.periodicity == 2
    assert np.allclose(short.atoms.positions, long.atoms.positions)
    assert np.allclose(short.atoms.cell.array, long.atoms.cell.array)


def test_one_number_in_a_sequence_repeats_a_chain():
    chain = stack() * (3,)
    assert chain.atoms.cell.lengths() == pytest.approx(
        stack().atoms.cell.lengths() * [1, 1, 3]
    )
    assert len(chain.node_indices) == 3


@pytest.mark.parametrize("m", [(2,), (1, 1, 1, 1), (2, 0), (2, 1.5), -1])
def test_other_numbers_are_refused(layer, m):
    with pytest.raises(ValueError, match="cannot be multiplied"):
        layer * m


@pytest.mark.parametrize("m", [1.5, None])
def test_what_holds_no_numbers_is_refused(layer, m):
    with pytest.raises(TypeError, match="not iterable"):
        layer * m


def test_a_net_in_three_dimensions_needs_three_numbers(database):
    with pytest.raises(ValueError, match="cannot be multiplied"):
        database.get_topo("pcu") * (2, 1)
