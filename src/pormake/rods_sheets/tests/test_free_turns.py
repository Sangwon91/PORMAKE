"""Linkers whose joints leave them free to turn about their axes."""

import numpy as np
import pytest
from net_tools import HEXAGONAL, TETRAGONAL, layer_net

from pormake import PeriodicBuilder, find_doubts, stack


def test_rings_between_phosphonates_have_room_in_the_cell_of_yaypar(database):
    """The eight rings can turn together without bending their P–C bonds."""
    framework = PeriodicBuilder().build_by_type(
        stack(), {0: database.get_bb("S304")}, {(0, 0): database.get_bb("E14")}
    )

    # YAYPAR, doi:10.1016/j.jssc.2012.04.017, with b, c, a as cell vectors.
    cell = framework.atoms.cell.cellpar()
    np.testing.assert_allclose(cell[:3], [10.249, 20.5782, 10.1611], atol=0.05)
    np.testing.assert_allclose(cell[3:], [90, 95.863, 90], atol=0.5)
    assert framework.info["max_bend"] < 2
    assert framework.info["max_gap"] < 0.01
    assert not find_doubts(framework)


def test_rings_can_also_keep_their_different_turns(database):
    """In OVUCOY the same start for every ring leaves an H too close to O."""
    framework = PeriodicBuilder().build_by_type(
        stack(), {0: database.get_bb("S33")}, {(0, 0): database.get_bb("E14")}
    )

    assert not find_doubts(framework)


def test_equal_ends_can_put_the_atoms_on_different_sides(database):
    """Three arms of a rod can hold three cages in the same way.

    The ends of the cage look alike, but a half turn about its axis puts
    each of its three bridges where there was a space between two.
    """
    framework = PeriodicBuilder().build_by_type(
        layer_net("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0)),
        {0: database.get_bb("Zn-dobpdc")},
        {(0, 0): database.get_bb("E43")},
    )

    assert framework.info["max_bend"] < 0.1
    assert framework.info["max_gap"] < 0.01
    assert not find_doubts(framework)
    a, b, _, *angles = framework.atoms.cell.cellpar()
    assert a == pytest.approx(b, abs=0.01)
    np.testing.assert_allclose(angles, [90, 90, 120], atol=0.1)


def test_the_cell_can_follow_the_turn_of_an_offset_linker(database):
    """Holding E189 in its first turn opens the channels too far.

    ZUPBET, doi:10.1016/j.ica.2015.08.012, has one rod in 1125 cubic
    angstroms. Even the closer fit still needs relaxation.
    """
    framework = PeriodicBuilder().build_by_type(
        layer_net("sql", TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0)),
        {0: database.get_bb("R507")},
        {(0, 0): database.get_bb("E189")},
        max_enlarged_atoms=0,
    )

    assert framework.atoms.cell.volume == pytest.approx(1125, rel=0.2)
    assert framework.info["min_contact"] > 0.8
