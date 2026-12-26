"""Building in the crystal itself: all of its nets, layers, turns and twists."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import pormake as pm
from pormake.assembly.contacts import CLASH_FRACTION
from pormake.decomposer import DecompositionError

from .reference_crystals import crystals, taken_apart


def linkers_of(name):
    """Return the units of a crystal that join two others, by name."""
    parts = taken_apart(name)
    return {unit.name: unit.block for unit in parts.linkers}


def with_linker(name, block):
    """Exchange all linkers of a crystal for one block."""
    return taken_apart(name).replace(dict.fromkeys(linkers_of(name), block))


def farthest_from_crystal(framework, parts, frameworks=slice(None)):
    """Return how far an atom is from the next one of its element in the crystal.

    Every atom of the crystal that belongs to the frameworks has to be the next one of
    some atom.
    """
    chosen = parts.frameworks[frameworks]
    crystal = chosen[0].crystal.atoms
    atoms = [
        atom
        for one in chosen
        for fragment in one.network.part.fragments
        for atom in fragment.atoms
    ]
    cell = crystal.cell.array
    images = np.mgrid[-1:2, -1:2, -1:2].reshape(3, -1).T @ cell
    farthest, seen = 0.0, 0
    ours = framework.atoms.positions @ np.linalg.inv(cell)
    theirs = crystal.positions[atoms] @ np.linalg.inv(cell)
    ours, theirs = ((x - np.floor(x)) @ cell for x in (ours, theirs))
    for number in set(framework.atoms.numbers) | set(crystal.numbers[atoms]):
        mine = ours[framework.atoms.numbers == number]
        there = theirs[crystal.numbers[atoms] == number]
        tree = cKDTree(
            (there[np.newaxis] + images[:, np.newaxis]).reshape(-1, 3)
        )
        distances, rows = tree.query(mine)
        farthest = max(farthest, distances.max())
        seen += len(np.unique(rows % len(there)))
    assert seen == len(atoms)
    return farthest


@pytest.mark.parametrize("name", crystals())
def test_without_changes_the_result_is_the_crystal(name):
    parts = taken_apart(name)
    framework = parts.build()

    assert farthest_from_crystal(framework, parts) < 1e-3
    crystal = parts.frameworks[0].crystal.atoms
    assert len(framework.atoms) == sum(
        len(fragment.atoms)
        for one in parts.frameworks
        for fragment in one.network.part.fragments
    )
    assert framework.atoms.cell.volume == pytest.approx(crystal.cell.volume)
    assert framework.info["strain"] == 0.0


@pytest.mark.parametrize(
    "name, copies", [("COF-300", 7), ("SCU-100", 8), ("CFA-7", 2)]
)
def test_one_framework_alone_is_where_it_is_in_the_crystal(name, copies):
    parts = taken_apart(name)
    alone, whole = parts.build(framework=0), parts.build()

    assert farthest_from_crystal(alone, parts, slice(1)) < 1e-3
    # Every atom of it is there, and none of the others.
    density = len(alone.atoms) / alone.atoms.cell.volume
    all_of_them = len(whole.atoms) / whole.atoms.cell.volume
    assert density * copies == pytest.approx(all_of_them, rel=1e-6)


@pytest.mark.parametrize(
    "name, other",
    [("UiO-66", "UiO-67"), ("UiO-67", "UiO-66"), ("MOF-801", "UiO-66")],
)
def test_the_linker_of_another_crystal_gives_its_cell(name, other):
    """These crystals have the same cluster and the same net."""
    (linker,) = linkers_of(other).values()
    framework = with_linker(name, linker).build()

    published = taken_apart(other).frameworks[0].crystal.atoms
    np.testing.assert_allclose(
        framework.atoms.cell.lengths(), published.cell.lengths(), atol=0.02
    )
    np.testing.assert_allclose(framework.atoms.cell.angles(), 90, atol=0.01)
    assert (
        framework.atoms.get_chemical_formula()
        == taken_apart(other).build().atoms.get_chemical_formula()
    )


@pytest.mark.parametrize(
    "name",
    [
        # Seven nets in each other, whose rings are twisted against each other.
        "COF-300",
        # A cluster with less symmetry than its place.
        "soc-MOF-Fe",
        "PCN-225",
        # Linkers that are bent.
        "ZIF-8",
        # Rods whose linkers bind with single atoms.
        "CPO-27-Mg",
        "MIL-88B-4CH3",
    ],
)
def test_new_blocks_equal_to_the_old_ones_change_nothing(name):
    parts = taken_apart(name)
    own = {
        unit.name: unit.block
        for one in parts.frameworks
        for unit, _ in one.units
        if not unit.is_periodic
    }
    framework = parts.replace(own).build()

    crystal = parts.frameworks[0].crystal.atoms
    np.testing.assert_allclose(
        framework.atoms.cell.cellpar(), crystal.cell.cellpar(), rtol=1e-3
    )
    # The copies in the crystal are not quite equal to each other.
    assert farthest_from_crystal(framework, parts) < 0.3


@pytest.mark.parametrize("name", ["CFA-7", "MFU-4-Co"])
def test_a_linker_with_several_bonds_to_each_neighbor_is_exchanged(name):
    parts = taken_apart(name)
    linkers = linkers_of(name)
    framework = parts.replace(linkers).build()

    assert framework.info["max_gap"] < 0.1
    assert len(framework.atoms) == len(parts.build().atoms)


@pytest.mark.parametrize("linker", ["E1", "E32"])
def test_nets_keep_their_places_in_each_other(linker, database):
    """Seven diamond nets are shifted by a seventh of the axis they share."""
    framework = with_linker("COF-300", database.get_bb(linker)).build()

    topology, blocks = (
        framework.info[key] for key in ("topology", "located_bbs")
    )
    nodes = topology.node_indices
    centers = np.array(
        [blocks[k].atoms.positions[0] for k in nodes]
    ) @ np.linalg.inv(framework.atoms.cell.array)
    unmoved = taken_apart("COF-300").build()
    before = np.array(
        [unmoved.info["located_bbs"][k].atoms.positions[0] for k in nodes]
    ) @ np.linalg.inv(unmoved.atoms.cell.array)
    moved = centers - before
    # An origin says nothing.
    moved -= moved[0]
    np.testing.assert_allclose(moved - np.rint(moved), 0, atol=0.02)
    assert framework.info["max_gap"] < 0.05


def between_layers(framework, layers=1):
    """Return the area of a layer, and the way to the next one along and across it."""
    cell = framework.atoms.cell.array
    normal = np.cross(cell[0], cell[1])
    area = np.linalg.norm(normal)
    distance = cell[2] @ normal / area
    along = cell[2] - distance * normal / area
    return area, along / layers, distance / layers


def test_layers_keep_their_distance_in_a_crystal(database):
    """Its layers are not flat and reach into each other."""
    before = taken_apart("Zn-bdc-dmf").build()
    after = with_linker("Zn-bdc-dmf", database.get_bb("E14")).build()

    # The cell of the crystal has its layers along no pair of vectors.
    assert before.info["topology"].periodicity == 2
    distances = [between_layers(one)[2] for one in (before, after)]
    assert distances[1] == pytest.approx(distances[0], abs=0.01)


def test_layers_move_apart_only_for_atoms_in_the_way():
    """The hydrogen atoms of biphenyl point at those of the next layer."""
    (biphenyl,) = linkers_of("UiO-67").values()
    before = taken_apart("Zn-bdc-dmf").build()
    after = with_linker("Zn-bdc-dmf", biphenyl).build()

    (area, _, distance), (wider, _, farther) = map(
        between_layers, (before, after)
    )
    assert wider > 1.8 * area
    assert distance < farther < distance + 0.5
    assert after.info["min_contact"] == pytest.approx(CLASH_FRACTION, abs=0.01)


@pytest.fixture(scope="module")
def flat_layers(database, layer):
    """Return a function that stacks layers of CTF-1 and takes them apart."""
    topology = layer("hcb")
    blocks = [
        database.get_bb("N19" if slot in topology.node_indices else "E14")
        for slot in range(topology.n_slots)
    ]
    one = pm.Builder().build(topology, blocks)

    def stack(stacking, **options):
        stacked = pm.stack_layers(one, stacking, spacing=3.4, **options)
        return pm.decompose(stacked.atoms), stacked

    return stack


def test_a_slip_between_layers_is_kept_in_angstrom(flat_layers, database):
    """It holds rings at a good distance from each other, whatever the pore."""
    parts, stacked = flat_layers("inclined", slip=1.7)
    larger = parts.replace({"linker1": database.get_bb("E34")}).build()

    area, slip, distance = between_layers(larger)
    assert area > 1.5 * between_layers(stacked)[0]
    # A tilt of the cell by a tenth of a degree costs nothing, and moves the next layer.
    assert np.linalg.norm(slip) == pytest.approx(1.7, abs=0.06)
    assert distance == pytest.approx(3.4, abs=0.02)


def test_staggered_layers_stay_above_the_pores(flat_layers, database):
    """This offset is a part of the pattern and grows with it."""
    parts, stacked = flat_layers("staggered")
    larger = parts.replace({"linker1": database.get_bb("E34")}).build()

    area, along, distance = between_layers(larger, layers=2)
    assert area > 1.5 * between_layers(stacked)[0]
    # Two layers per cell, one straight above the next but one.
    np.testing.assert_allclose(along, 0, atol=0.02)
    assert distance == pytest.approx(3.4, abs=0.02)
    topology = larger.info["topology"]
    nodes = topology.atoms.get_scaled_positions()[topology.node_indices]
    heights = np.unique(nodes[:, 2].round(3))
    lower, upper = (nodes[abs(nodes[:, 2] - h) < 0.1, :2] for h in heights)
    offsets = (upper[:, np.newaxis] - lower).reshape(-1, 2)
    # Every node is above another one or above the middle of a pore.
    thirds = 3 * offsets
    np.testing.assert_allclose(thirds, np.rint(thirds), atol=0.02)
    assert (np.rint(thirds) % 3).any()


def test_a_layer_of_rods_is_built(database):
    """Without the linkers of one direction, the rods of MIL-47 make up layers."""
    framework = taken_apart("MIL-47-V").frameworks[0]
    fragments = framework.network.part.fragments
    lost = next(
        fragment.atoms
        for fragment, (unit, _) in zip(fragments, framework.units, strict=True)
        if not unit.is_periodic
    )
    whole = [atom for fragment in fragments for atom in fragment.atoms]
    atoms = framework.crystal.atoms[np.setdiff1d(whole, lost)]
    parts = pm.decompose(atoms, ambiguous="accept")
    built = parts.build()
    assert built.info["topology"].periodicity == 2
    assert farthest_from_crystal(built, parts) < 1e-3

    longer = parts.replace({"linker1": database.get_bb("E34")}).build()
    assert between_layers(longer)[0] > 1.3 * between_layers(built)[0]
    assert longer.info["min_contact"] > CLASH_FRACTION - 0.01
    # The rods still have the period of the crystal.
    period = built.atoms.cell.lengths().min()
    assert longer.atoms.cell.lengths().min() == pytest.approx(period, abs=0.01)


def test_every_slot_says_whose_place_it_is(database):
    parts = taken_apart("Zn2-bdc2-dabco")
    longer, shorter = database.get_bb("E14"), database.get_bb("E1")
    names = {
        name: longer if "N" in str(block.atoms.symbols) else shorter
        for name, block in linkers_of("Zn2-bdc2-dabco").items()
    }
    framework = parts.replace(names).build()

    units, blocks = (framework.info[key] for key in ("units", "located_bbs"))
    assert len(units) == len(blocks) == framework.info["topology"].n_slots
    assert set(units) == {"node1", *names}
    for unit, block in zip(units, blocks, strict=True):
        if unit in names:
            assert block.name == names[unit].name


def test_nothing_is_between_nodes_that_are_bonded_to_each_other():
    framework = taken_apart("HKUST-1").build()

    topology, units = (framework.info[key] for key in ("topology", "units"))
    assert {units[k] for k in topology.edge_indices} == {None}
    assert {units[k] for k in topology.node_indices} == {"node1", "node2"}


def test_a_refusal_says_that_one_framework_may_have_room(database):
    design = with_linker("COF-320", database.get_bb("E14"))
    with pytest.raises(DecompositionError, match=r"framework=0 builds"):
        design.build()

    assert design.build(framework=0).info["max_gap"] < 0.5


def test_what_looks_wrong_is_said_of_new_materials_only(caplog):
    """The crystal has atoms close to each other, but it is what it is."""
    taken_apart("qtz-Zn-mIm2").build()
    assert not caplog.records


def test_the_options_of_build_are_checked():
    parts = taken_apart("MOF-5")
    with pytest.raises(ValueError, match="'crystal' or 'ideal'"):
        parts.build(net="regular")
    with pytest.raises(IndexError):
        parts.build(framework=1)


def test_a_rebuilt_crystal_can_be_written_and_read(tmp_path):
    framework = taken_apart("COF-300").build()
    framework.write_cif(tmp_path / "again.cif")

    again = pm.decompose(tmp_path / "again.cif")
    assert [one.copies for one in again.frameworks] == [7]
