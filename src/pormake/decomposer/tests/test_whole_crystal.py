"""Building in the crystal itself: all of its nets, layers, turns and twists."""

from dataclasses import replace

import ase
import ase.build
import numpy as np
import pytest
from ase.geometry import find_mic
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import pormake as pm
from pormake.assembly.contacts import CLASH_FRACTION
from pormake.assembly.fits import mirror_gain
from pormake.assembly.owners import blocks_of
from pormake.blocks.periodic_block import rotation
from pormake.decomposer import DecompositionError, any_directions
from pormake.decomposer.whole_crystal import _own_rod

from .reference_crystals import ANSWERS, crystals, taken_apart
from .test_blocks_by_type import assert_same_bonds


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


# The copies of a unit are not equal in these crystals, or the unit has a connection point
# that is not along a bond. So its block at the place of all of them moves something, by
# at most so many angstrom.
UNEQUAL_COPIES = {
    "CFA-7": 0.4,
    "Cd-CN2": 0.1,
    "Co-BDP": 0.2,
    "MIL-68-In": 0.1,
    "MOF-177-NH2": 0.35,
    "MOF-801": 0.05,
    "STA-12-Ni": 0.02,
    "Zn-bdc-dmf": 0.1,
    "bio-MOF-1": 0.2,
    "rho-ZMOF-Mg": 0.3,
}


def with_own_blocks(name):
    """Exchange all units of a crystal for the blocks that were made of them."""
    parts = taken_apart(name)
    return parts.replace({unit.name: unit.block for unit in parts.units})


def described_anew(block, seed=5):
    """Return a block that is turned, with its atoms and points in another order.

    It is the mirror image as well, unless that is another molecule.
    """
    rng = np.random.default_rng(seed)
    if isinstance(block, pm.PeriodicBlock):
        matrix = rotation(rng.uniform(0, 2 * np.pi))
        if block.periodicity == 2:
            matrix = np.eye(3)
        if not len(block.stereocenters):
            matrix = np.diag([1.0, 1.0, -1.0]) @ matrix
        return block.transformed(matrix)
    order = rng.permutation(len(block.atoms))
    atoms = block.atoms[order]
    atoms.positions = (
        atoms.positions @ Rotation.random(random_state=seed).as_matrix()
    )
    new = pm.BuildingBlock.from_atoms(
        ase.Atoms(atoms.numbers, atoms.positions),
        name=block.name,
        bonds=np.argsort(order)[block.bonds],
        bond_types=list(block.bond_types),
        joint_bonds=block.has_several_bonds,
    )
    if np.isfinite(mirror_gain(new)):
        new = new.make_chiral_building_block()
    return new


# The rings of qtz-Zn-mIm2 are half as far from each other as others are, and no other
# ones fit there. Those of MIL-100-Fe differ a lot, and it is by far the largest crystal.
NOT_FROM_EQUAL_BLOCKS = {"qtz-Zn-mIm2", "MIL-100-Fe"}


@pytest.mark.parametrize("name", sorted(ANSWERS.keys() - NOT_FROM_EQUAL_BLOCKS))
def test_new_blocks_equal_to_the_old_ones_change_nothing(name):
    """Hands, turns and places of all blocks have to be those of the crystal.

    How the new blocks lie in their files, and in which order they have their atoms, says
    nothing.
    """
    parts = taken_apart(name)
    own = {unit.name: described_anew(unit.block) for unit in parts.units}
    framework = parts.replace(own).build()

    far = UNEQUAL_COPIES.get(name, 0.01)
    assert farthest_from_crystal(framework, parts) < far
    before, after = parts.build(), framework
    assert after.atoms.cell.volume == pytest.approx(
        before.atoms.cell.volume, rel=0.03 if name in UNEQUAL_COPIES else 1e-3
    )
    assert after.info["min_contact"] > before.info["min_contact"] - 0.02


@pytest.mark.parametrize("name", ["CFA-7", "MFU-4-Co"])
def test_a_linker_with_several_bonds_to_each_neighbor_is_exchanged(name):
    parts = taken_apart(name)
    linkers = linkers_of(name)
    framework = parts.replace(linkers).build()

    assert framework.info["max_gap"] < 0.1
    assert len(framework.atoms) == len(parts.build().atoms)


@pytest.mark.parametrize(
    "name, linker, donor",
    [("COF-300", "E1", None), ("COF-300", "linker1", "COF-320")],
)
def test_the_order_of_the_atoms_changes_nothing(name, linker, donor, database):
    """Many linkers that are turned one after the other could end in many places."""
    if donor:
        (block,) = linkers_of(donor).values()
    else:
        block = database.get_bb(linker)
    crystal = taken_apart(name).frameworks[0].crystal.atoms
    volumes = [with_linker(name, block).build().atoms.cell.volume]
    for seed in range(3):
        order = np.random.default_rng(seed).permutation(len(crystal))
        atoms = ase.Atoms(crystal[order])
        atoms.info.clear()
        parts = pm.decompose(atoms, ambiguous="accept")
        new = dict.fromkeys((unit.name for unit in parts.linkers), block)
        volumes.append(parts.replace(new).build().atoms.cell.volume)
    np.testing.assert_allclose(volumes, volumes[0], rtol=1e-3)


@pytest.mark.parametrize(
    ("name", "linker"),
    [
        # Ethylene lies equally well in two ways.
        ("MOF-5", "E19"),
        # Any turn suits a place where all atoms were on a line, as those of cyanide.
        ("Cd-CN2", "E201"),
        # These have a twist that nothing gives, or begin on a ridge.
        ("Co-BDP", "E119"),
        ("MIL-88B-4CH3", "E119"),
        ("ZIF-8", "E101"),
        ("ZIF-8", "E_benzimidazolate"),
    ],
)
def test_rounding_errors_decide_nothing(name, linker, database):
    """Two computers, or Python in a browser, have other errors, but the same crystals."""
    frameworks = [with_linker(name, database.get_bb(linker)).build()]
    for seed in (1, 2, 3):
        block = database.get_bb(linker).copy()
        noise = np.random.default_rng(seed).normal(size=(block.n_atoms, 3))
        block.atoms.set_positions(block.atoms.positions + 1e-13 * noise)
        frameworks.append(with_linker(name, block).build())
    first, *others = (
        np.vstack([f.atoms.cell, f.atoms.positions]) for f in frameworks
    )
    for other in others:
        np.testing.assert_allclose(other, first, atol=0.01)
    strains = [framework.info["strain"] for framework in frameworks]
    np.testing.assert_allclose(strains, strains[0], rtol=1e-3)


@pytest.mark.parametrize(
    ("name", "linker", "strain"),
    [
        ("MIL-53-Cr", "E149", 0.6),
        ("MIL-68-In", "E180", 1.0),
        # Not joined at all otherwise.
        ("qtz-Zn-mIm2", "E_pyrimidine", 0.9),
        ("COF-320", "E_pyrimidine", 2.5),
    ],
)
def test_linkers_are_turned_if_they_do_not_fit_as_the_old_ones(
    name, linker, strain, database
):
    """Each needs another start and would have more strain without it."""
    framework = with_linker(name, database.get_bb(linker)).build()
    assert framework.info["strain"] < strain


def test_blocks_that_can_be_joined_go_before_less_strain(database):
    """The other turns have less strain, but a bond of theirs is bent too much."""
    parts = taken_apart("bio-MOF-1")
    design = parts.replace({"linker1a": database.get_bb("E189")})
    assert design.build().info["strain"] > 4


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


def disguised(atoms, whole, seed):
    """Describe a crystal by another cell, with its atoms in any order and cell."""
    rng = np.random.default_rng(seed)
    larger = ase.build.make_supercell(atoms, np.array(whole), wrap=False)
    larger = larger[rng.permutation(len(larger))]
    larger.positions += rng.integers(-2, 3, (len(larger), 3)) @ larger.cell
    larger.positions += 10 * rng.random(3)
    larger.info.clear()
    return larger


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


@pytest.mark.parametrize("fraction", [0.25, 0.5])
def test_the_origin_of_a_rod_does_not_choose_its_period(fraction):
    """Moving the representative must leave the first atom in its crystal image."""
    net = taken_apart("MIL-47-V").frameworks[0]
    unit, member = next(pair for pair in net.units if pair[0].is_periodic)
    fragment = net.network.part.fragments[member.fragment]
    shift = fraction * unit.block.lattice[0]
    moved = replace(unit, block=unit.block.transformed(np.eye(3), shift))
    rod = _own_rod(net.crystal, fragment, moved, member).block

    # In MIL-47 the period is longer than twice the longest bond. Each bond
    # must still reach the nearest image, even across the end of the period.
    first, second = rod.bonds.T
    vectors = rod.atoms.positions[second] - rod.atoms.positions[first]
    nearest, _ = find_mic(vectors, rod.atoms.cell, rod.atoms.pbc)
    np.testing.assert_allclose(rod.bond_vectors, nearest, atol=1e-8)
    atoms = net.crystal.atoms
    anchor = member.atoms[0]
    expected = (
        atoms.positions[anchor] + fragment.cell_of[anchor] @ atoms.cell.array
    )
    np.testing.assert_allclose(rod.atoms.positions[0], expected, atol=1e-8)


def test_different_conformations_of_the_same_rod_keep_their_names():
    """The indium rods of MIL-68-In have the same bonds in both conformations."""
    parts = taken_apart("MIL-68-In")
    assert [(u.name, u.count) for u in parts.find("node1")] == [
        ("node1a", 4),
        ("node1b", 2),
    ]
    assert_same_bonds(parts.crystal, parts.build())


def layer_of_rods():
    """Without the linkers of one direction, the rods of MIL-47 make up layers."""
    framework = taken_apart("MIL-47-V").frameworks[0]
    fragments = framework.network.part.fragments
    lost = next(
        fragment.atoms
        for fragment, (unit, _) in zip(fragments, framework.units, strict=True)
        if not unit.is_periodic
    )
    whole = [atom for fragment in fragments for atom in fragment.atoms]
    return framework.crystal.atoms[np.setdiff1d(whole, lost)]


def test_a_layer_of_rods_is_verified():
    parts = pm.decompose(layer_of_rods(), ambiguous="accept")
    proof = parts.verify()
    own = proof.worst("own net")
    assert proof.is_complete
    assert proof.is_reproduced, proof
    assert own.start == "places"
    assert "had to start from the places in the crystal" in proof.conclusion
    assert 1e-3 < own.max_heavy_displacement < 0.1
    assert own.cell_change < 0.01
    assert proof.worst("ideal net").reason
    assert_same_bonds(parts.crystal, own.framework)
    with pytest.raises(DecompositionError, match="only 2 directions"):
        _ = parts.net.blocks_by_type
    with pytest.raises(DecompositionError, match="only 2 directions"):
        parts.build(net="ideal")


def test_a_layer_cannot_pass_by_using_the_crystal_turns(monkeypatch):
    parts = pm.decompose(layer_of_rods(), ambiguous="accept")

    def refuse(net, cell, centers, turns):
        assert turns is None
        raise any_directions.PeriodicBuildError("the joints did not close")

    monkeypatch.setattr(any_directions, "solve", refuse)
    proof = parts.verify()
    assert proof.is_complete
    assert not proof.is_reproduced
    assert "joints did not close" in proof.worst("own net").reason


@pytest.mark.parametrize(
    "basis",
    [
        [[0, 0, 1], [0, 1, 0], [1, 0, 0]],
        [[1, 0, 1], [0, 1, 1], [0, 0, 1]],
    ],
    ids=["left-handed", "oblique"],
)
def test_the_layer_is_verified_in_its_own_plane(disguise, basis):
    parts = pm.decompose(layer_of_rods(), ambiguous="accept")
    original = parts.verify().worst("own net")
    # Put the layer together before changing the space between copies.
    atoms = parts.crystal.atoms.copy()
    cells = parts.net.network.part.piece.cells
    shifts = np.array([cells[i] for i in range(len(atoms))])
    atoms.positions += shifts @ atoms.cell
    a, b, c = atoms.cell
    atoms.cell[2] = 3 * c + 0.31 * a - 0.23 * b
    atoms.rotate(39, (1, 2, 3), rotate_cell=True)
    changed = pm.decompose(disguise(atoms, basis), ambiguous="accept")
    proof = changed.verify()
    assert proof.is_reproduced, proof
    own = proof.worst("own net")
    assert own.start == "places"
    assert own.max_heavy_displacement == pytest.approx(
        original.max_heavy_displacement, abs=1e-6
    )
    assert own.cell_change == pytest.approx(original.cell_change, abs=1e-6)
    built = own.framework
    assert built.info["topology"].periodicity == 2
    assert not built.bond_images[:, 2].any()
    assert_same_bonds(changed.crystal, built)
    a, b, c = built.atoms.cell
    np.testing.assert_allclose([a @ c, b @ c], 0, atol=1e-8)
    assert np.dot(np.cross(a, b), c) > 0
    height = np.linalg.norm(c)
    assert height > np.ptp(built.atoms.positions @ (c / height)) + 5


def test_a_layer_of_rods_is_built(database):
    parts = pm.decompose(layer_of_rods(), ambiguous="accept")
    built = parts.build()
    assert built.info["topology"].periodicity == 2
    assert farthest_from_crystal(built, parts) < 1e-3

    longer = parts.replace({"linker1": database.get_bb("E34")}).build()
    assert between_layers(longer)[0] > 1.3 * between_layers(built)[0]
    assert longer.info["min_contact"] > CLASH_FRACTION - 0.01
    # The rods still have the period of the crystal.
    period = built.atoms.cell.lengths().min()
    assert longer.atoms.cell.lengths().min() == pytest.approx(period, abs=0.01)


def steps_between_layers(framework):
    """Return how far aside and above each layer of nodes the next one is.

    Aside is the least way between two nodes along the layers.
    """
    cell = framework.atoms.cell.array
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    blocks = framework.info["located_bbs"]
    nodes = np.array(
        [
            blocks[k].connection_points.mean(axis=0)
            for k in framework.info["topology"].node_indices
        ]
    )
    period = abs(cell[2] @ normal)
    heights = np.mod(nodes @ normal, period)
    # Nodes of the same layer, also if it is where the cell begins.
    order = np.argsort(heights)
    ends = np.flatnonzero(
        np.diff(heights[order], append=heights[order[0]] + period) > 1.0
    )
    layers = np.split(order, ends + 1)
    if len(layers[-1]):
        layers[0] = np.concatenate([layers[-1], layers[0]])
    layers = layers[: len(ends)]
    steps = []
    upright = np.vstack([cell[:2], normal])
    for lower, upper in zip(layers, [*layers[1:], layers[0]], strict=True):
        ways = nodes[upper] - nodes[lower][:, np.newaxis]
        # As many cells higher as it takes to be the next one.
        above = np.mod(ways @ normal - 1e-3, period) + 1e-3
        cells = np.rint((above - ways @ normal) / (cell[2] @ normal))
        ways = (ways + cells[..., np.newaxis] * cell[2]).reshape(-1, 3)
        along = ways - (ways @ normal)[:, np.newaxis] * normal
        shortest = find_mic(along, upright, pbc=[True, True, False])[1]
        steps.append((shortest.min(), above.mean()))
    return np.array(sorted(steps))


@pytest.mark.parametrize(
    "whole",
    [
        np.eye(3, dtype=int),
        # The third vector leans by several steps along the layers.
        [[1, 0, 0], [0, 1, 0], [3, 1, 1]],
        # The layers are not along two vectors of the cell.
        [[1, 0, 1], [0, 1, 1], [0, 0, 1]],
        # The two vectors along the layers are nearly parallel.
        [[1, 4, 0], [1, 5, 0], [0, 0, 1]],
    ],
    ids=["as stacked", "leaning", "tilted", "skewed"],
)
@pytest.mark.parametrize(
    "stacking, slip",
    [
        ("eclipsed", 0.0),
        ("inclined", 1.7),
        ("serrated", 1.7),
        ("staggered", 0.0),
    ],
)
def test_a_stack_is_the_same_however_a_file_describes_it(
    flat_layers, database, stacking, slip, whole
):
    """Which atom comes first, and in which cell, says nothing about the layers."""
    options = {"slip": slip} if slip else {}
    _, stacked = flat_layers(stacking, **options)
    larger = {"linker1": database.get_bb("E34")}
    for seed in range(2):
        parts = pm.decompose(disguised(stacked.atoms, whole, seed))
        steps = steps_between_layers(parts.replace(larger).build())
        assert len(steps) == (2 if stacking in ("serrated", "staggered") else 1)
        np.testing.assert_allclose(steps[:, 0], slip, atol=0.03)
        np.testing.assert_allclose(steps[:, 1], 3.4, atol=0.05)


def test_layers_of_a_crystal_do_not_depend_on_the_order_of_its_atoms(database):
    """With two layers per cell, each one could be taken for the other."""
    crystal = taken_apart("Zn-bdc-dmf").build()
    twice = [[1, 0, 0], [0, 1, 0], [0, 0, 2]]
    expected = steps_between_layers(crystal)
    for seed in range(3):
        parts = pm.decompose(
            disguised(crystal.atoms, twice, seed), ambiguous="accept"
        )
        same = parts.replace({"linker1": database.get_bb("E14")}).build()
        np.testing.assert_allclose(
            steps_between_layers(same), np.tile(expected, (2, 1)), atol=0.06
        )


@pytest.mark.parametrize(
    "name",
    [
        # Linkers, a node and rods, half of which are mirror images of the others.
        "COF-320",
        "DUT-64",
        "CPO-27-Mg",
        "STA-12-Ni",
    ],
)
def test_mirror_images_of_new_blocks_are_told(name):
    before = taken_apart(name).build().info
    after = with_own_blocks(name).build().info
    assert before["mirrored"]
    # A linker whose two halves differ from their mirror images by nothing counts as
    # neither, so some that were mirrored need not be.
    changed = {
        after["units"][slot]
        for slot in set(before["mirrored"]) ^ set(after["mirrored"])
    }
    assert not changed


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


@pytest.mark.parametrize("name", ["MOF-5", "Zn2-bdc2-dabco", "MIL-53-Cr"])
def test_the_regular_net_says_so_as_well(name):
    """The last one has rods."""
    parts = taken_apart(name)
    framework = with_own_blocks(name).build(net="ideal")

    units, blocks = (framework.info[key] for key in ("units", "located_bbs"))
    assert len(units) == framework.info["topology"].n_slots
    for unit, on_slot in zip(units, blocks, strict=True):
        assert (unit is None) == (not blocks_of(on_slot))
        for block in blocks_of(on_slot):
            (own,) = parts.find(unit)
            assert (
                block.atoms.symbols.formula == own.block.atoms.symbols.formula
            )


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


def test_overlaps_that_the_crystal_has_are_told_from_new_ones(database):
    old = "The crystal that it was made from has atoms as close"

    (of_crystal, *_) = pm.find_doubts(taken_apart("qtz-Zn-mIm2").build())
    (of_linker, *_) = pm.find_doubts(
        with_linker("COF-300", database.get_bb("E14")).build()
    )

    assert "Atoms overlap" in of_crystal
    assert old in of_crystal
    assert "Atoms overlap" in of_linker
    assert old not in of_linker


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


def test_one_atom_takes_every_bond_and_an_unsuitable_linker_is_left_out():
    parts = taken_apart("rho-ZMOF-Mg")
    node, linker = parts.units
    # Four X atoms on one Ga. Each meets both donors of a chelate.
    atoms = node.block.atoms.copy()
    atoms.symbols[0] = "Ga"
    metal = pm.BuildingBlock.from_atoms(
        atoms, "gallium", [[0, i] for i in node.block.connection_point_indices]
    )
    built = parts.replace({node.name: metal}).build()
    degrees = np.bincount(built.bonds.ravel())
    assert set(degrees[built.atoms.numbers == 31]) == {8}
    indices = parts.net.network.part.piece.cells
    assert len(built.bonds) == sum(
        i in indices for i, _, _ in parts.crystal.graph.bonds
    )

    wrong = next(iter(linkers_of("MFU-4-Co").values()))
    with pytest.raises(ValueError, match="same number of bonds"):
        parts.replace({linker.name: wrong})
    [best] = parts.rank_blocks(linker.name, [linker.block, wrong])
    assert best.has_same_ends
    assert not best.refusal
