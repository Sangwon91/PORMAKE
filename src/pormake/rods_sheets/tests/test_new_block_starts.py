"""Which of several arrangements new blocks of a crystal end in."""

import pytest

from pormake.rods_sheets.new_block_starts import _first_of_least


@pytest.mark.parametrize("strain", [1e-9, 2.0])
@pytest.mark.parametrize("error", [-9e-10, 0.0, 9e-10])
def test_rounding_does_not_choose_between_mirror_images(strain, error):
    found = [("near", 3.0), ("left", strain), ("right", strain + error)]
    assert _first_of_least(found)[0] == "left"


def test_a_better_arrangement_is_taken_wherever_it_was_found():
    found = [("near", 3.0), ("left", 2.0), ("far", 1.9)]
    assert _first_of_least(found) == ("far", 1.9)
