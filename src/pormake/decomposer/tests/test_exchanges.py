"""Which blocks suit the place of a unit, told from their shapes and by building."""

import logging
from dataclasses import replace

import numpy as np
import pytest

from pormake.assembly.builder import Builder
from pormake.assembly.contacts import CLASH_FRACTION
from pormake.blocks.building_block import BuildingBlock
from pormake.blocks.periodic_index import load_periodic_block
from pormake.decomposer import exchanges

from .reference_crystals import taken_apart


def test_an_overlap_outweighs_bending_a_bond(database):
    """A less strained bond cannot compensate for two atoms sharing space."""
    fit = exchanges.BlockFit("E14", database.get_bb("E14"), 0, 1, True)
    bent = replace(fit, strain=0.1, contact=CLASH_FRACTION)
    clash = replace(fit, strain=0, contact=CLASH_FRACTION - 0.01)
    coincident = replace(fit, strain=np.inf, contact=0)
    refused = replace(fit, refusal="No arrangement fits")
    assert (
        exchanges._order(bent)
        < exchanges._order(clash)
        < exchanges._order(coincident)
        < exchanges._order(fit)
        < exchanges._order(refused)
    )


def angle_between_bonds(block):
    """Return the angle (degrees) between the two bonds of a linker."""
    ways = block.connection_points - block.atoms.positions[block.anchors]
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(ways[0] @ ways[1], -1, 1)))


def fits_by_name(fits):
    """Return what is known of the blocks by their names."""
    return {fit.name: fit for fit in fits}


@pytest.fixture
def blocks(database):
    """Return a function that loads several blocks."""
    return lambda *names: [database.get_bb(name) for name in names]


def test_the_block_of_the_crystal_is_among_the_best():
    """There is no strain in what the crystal is made of."""
    fits = taken_apart("UiO-66").rank_blocks("linker1", n_built=5)
    best = [fit for fit in fits if fit.is_sound and fit.strain < 0.05]
    assert "E14" in {fit.name for fit in best}
    assert fits[: len(best)] == best
    tried = [fit for fit in fits if fit.strain is not None or fit.refusal]
    assert len(tried) == 5


def test_bent_linkers_do_not_suit_a_rod_that_wants_straight_ones(blocks):
    """The bend says so before anything is built, and building proves it."""
    parts = taken_apart("MIL-53-Cr")
    candidates = blocks("E120", "E98", "E57", "E14")
    drawn = parts.rank_blocks("linker1", candidates, n_built=0)
    assert [fit.name for fit in drawn] == ["E14", "E57", "E98", "E120"]
    assert all(fit.strain is None and not fit.refusal for fit in drawn)
    fits = parts.rank_blocks("linker1", candidates)
    assert [fit.name for fit in fits] == ["E14", "E57", "E98", "E120"]
    assert [fit.is_sound for fit in fits] == [True, True, False, False]
    for fit in fits[2:]:
        assert any("bent by up to" in doubt for doubt in fit.doubts)
    assert fits[3].strain > fits[2].strain > 10 * fits[1].strain


def test_the_bend_of_a_linker_is_half_of_the_difference_of_the_angles(blocks):
    """Both ends share it."""
    parts = taken_apart("ZIF-8")
    [unit] = parts.find("linker1")
    candidates = blocks("E14", "E_imidazolate", "E120", "E67")
    for fit in parts.rank_blocks("linker1", candidates, n_built=0):
        angles = [angle_between_bonds(b) for b in (fit.block, unit.block)]
        assert fit.bend == pytest.approx(
            abs(angles[0] - angles[1]) / 2, abs=1e-3
        )


def test_the_size_compares_how_far_the_ends_are_from_the_middle(blocks):
    [fit] = taken_apart("UiO-66").rank_blocks(
        "linker1", blocks("E34"), n_built=0
    )
    [unit] = taken_apart("UiO-66").find("linker1")
    lengths = [
        np.linalg.norm(np.subtract(*block.connection_points))
        for block in (fit.block, unit.block)
    ]
    assert fit.size == pytest.approx(lengths[0] / lengths[1])


def test_blocks_with_other_atoms_at_their_ends_come_later(blocks):
    """Carbon does not bind the zinc atoms of ZIF-8, however it is turned."""
    fits = taken_apart("ZIF-8").rank_blocks(
        "linker1", blocks("E14", "E37", "E_pyrimidine", "E_imidazolate")
    )
    assert [fit.has_same_ends for fit in fits] == sorted(
        (fit.has_same_ends for fit in fits), reverse=True
    )
    assert not fits_by_name(fits)["E14"].has_same_ends
    assert fits[0].name == "E_imidazolate"


def test_a_block_and_its_mirror_image_suit_a_place_alike(database):
    """The builder takes the hand that fits, unless a stereocenter forbids it."""
    parts = taken_apart("HKUST-1")
    block = database.get_bb("N19")
    image = block.make_chiral_building_block()
    one, other = parts.rank_blocks("node2", [block, image], n_built=0)
    assert one.bend == pytest.approx(other.bend, abs=1e-6)


def test_the_nodes_of_a_crystal_are_compared_as_well(blocks):
    """A tetrahedron does not suit the place of a paddle wheel, which is a square."""
    fits = taken_apart("HKUST-1").rank_blocks(
        "node1", blocks("N409", "N600", "N10"), n_built=0
    )
    found = fits_by_name(fits)
    # N10 has three connection points, and N600 is a tetrahedron.
    assert set(found) == {"N409", "N600"}
    assert found["N409"].bend < 10 < 30 < found["N600"].bend


def test_rods_take_the_places_of_rods():
    """All bundled ones with as many connection points per period are compared."""
    parts = taken_apart("MIL-53-Cr")
    known = [load_periodic_block(f"R{k}") for k in (49, 1, 368, 7)]
    fits = parts.rank_blocks("node1", known)
    # R7 has six connection points.
    assert {fit.name for fit in fits} == {"R49", "R1", "R368"}
    assert all(fit.is_sound for fit in fits)
    [own] = [fit for fit in fits if fit.name == "R49"]
    assert own.size == pytest.approx(1, abs=0.01)


def test_overlapping_atoms_are_worse_than_strain(blocks):
    parts = taken_apart("MOF-801")
    fits = parts.rank_blocks("linker1", n_built=20)
    built = [fit for fit in fits if fit.strain is not None]
    overlaps = [fit.contact < CLASH_FRACTION for fit in built]
    assert any(overlaps)
    assert not all(overlaps)
    assert overlaps == sorted(overlaps)


def test_what_is_known_is_told_after_every_structure(blocks):
    steps = list(
        taken_apart("MOF-5")
        .replace({})
        .rank_blocks_in_steps("linker1", blocks("E34", "E14", "E1"), n_built=2)
    )
    counts = [sum(fit.strain is not None for fit in fits) for fits in steps]
    assert counts == [0, 1, 2]
    assert all(len(fits) == 3 for fits in steps)


def test_other_exchanges_of_a_design_count(blocks):
    """A pillar for the layers that the design has, not for those of the crystal."""
    parts = taken_apart("Zn2-bdc2-dabco")
    pyrazine, naphthalene = blocks("E_pyrazine", "E1")
    design = parts.replace({"linker2": naphthalene})
    [fit] = design.rank_blocks("linker1", [pyrazine])
    both = {"linker1": pyrazine, "linker2": naphthalene}
    info = parts.replace(both).build().info
    assert fit.strain == info["strain"]
    assert fit.contact == info["min_contact"]


def test_one_framework_alone_has_more_room(blocks):
    """The options are those of Design.build."""
    parts = taken_apart("COF-300")
    candidates = blocks("E_pyrazine")
    [together] = parts.rank_blocks("linker1", candidates)
    [alone] = parts.rank_blocks("linker1", candidates, framework=0)
    assert alone.contact > together.contact


def test_wrong_choices_are_errors_and_not_refusals(blocks):
    parts = taken_apart("MOF-5")
    with pytest.raises(KeyError, match="linker7"):
        parts.rank_blocks("linker7")
    with pytest.raises(ValueError, match="net must be"):
        parts.rank_blocks("linker1", blocks("E14"), net="regular")
    with pytest.raises(ValueError, match="n_built must not be negative"):
        parts.rank_blocks("linker1", blocks("E14"), n_built=-1)
    assert parts.rank_blocks("linker1", blocks("N16")) == []


def test_nobody_is_warned_of_structures_that_are_only_compared(caplog, blocks):
    with caplog.at_level(logging.WARNING, logger="pormake"):
        taken_apart("MIL-53-Cr").rank_blocks("linker1", blocks("E98"))
    assert not caplog.records


def test_the_linkers_of_crystals_with_rods_are_known_where_there_are_rods(
    database,
):
    [unit] = taken_apart("MOF-5").find("linker1")
    names = [
        {
            block.name
            for block in exchanges.known_blocks(
                unit, database, with_rods=with_rods
            )
        }
        for with_rods in (False, True)
    ]
    assert names[0] < names[1]
    assert all(
        isinstance(database.get_bb(name), BuildingBlock) for name in names[1]
    )


def test_strain_is_that_of_an_average_bond(database, blocks):
    """Fluorine beside a carboxylate is in the way at every bond of any net."""
    zinc, ring = blocks("N16", "E228")
    crystal = taken_apart("MOF-5").replace({"linker1": ring}).build()
    regular = Builder().build_by_type(
        database.get_topology("pcu"), {0: zinc}, {(0, 0): ring}
    )
    assert regular.info["strain"] > 1
    assert crystal.info["strain"] == pytest.approx(
        regular.info["strain"], rel=0.25
    )
