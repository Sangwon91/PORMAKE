"""Stacked layers and interpenetrated nets, made of small blocks."""

import copy
import itertools
import pickle
from dataclasses import replace
from types import SimpleNamespace

import ase.neighborlist
import numpy as np
import pytest
from net_tools import HEXAGONAL, TETRAGONAL, layer_net

import pormake as pm
from pormake.assembly.capping import cap_ends
from pormake.assembly.contacts import CLASH_FRACTION, clash_radii
from pormake.assembly.framework import Framework
from pormake.packing.copying import _move_blocks
from pormake.packing.interpenetration import Nets
from pormake.packing.stacked_layers import (
    _cut_between,
    _layer_basis,
    _Standing,
    find_layer,
)
from pormake.packing.surroundings import Surroundings, centered, simplest

from .packing_checks import (
    assert_packed,
    bond_vectors,
    nets,
    pieces,
    room,
    same_places,
)

STACKINGS = ["eclipsed", "inclined", "serrated", "staggered", "abc"]


@pytest.mark.parametrize("shift", [-3, 0, 5])
def test_offsets_are_representatives_of_whole_cells(shift):
    """Choose positive half steps and prefer a to b to c in a tie."""
    steps = np.array([-0.5, 0.5, 0.75, -0.25]) + shift
    np.testing.assert_allclose(centered(steps), [0.5, 0.5, -0.25, -0.25])
    for noise in (-1e-7, 0, 1e-7):
        offsets = np.eye(3)[::-1] * (0.5 + noise) + shift
        assert simplest(offsets) == 2
        np.testing.assert_allclose(
            centered(offsets), np.eye(3)[::-1] * (0.5 + noise)
        )


@pytest.mark.parametrize("plane", [(1, 0, 0), (0, 1, 0), (1, -1, 2), (1, 1, 1)])
def test_layer_axes_keep_the_hand_and_volume_of_the_cell(plane):
    """Two translations are in the plane and the third steps one layer."""
    basis = _layer_basis(plane, np.diag([2, 3, 4]))
    assert np.linalg.det(basis) == pytest.approx(1)
    np.testing.assert_array_equal(abs(basis @ plane), [0, 0, 1])


def build(net, node, linker=None):
    """Build a framework from one kind of node and linker."""
    edges = linker and {(0, 0): linker}
    return pm.Builder().build_by_type(net, {0: node}, edges)


@pytest.fixture(scope="module")
def hcb(database):
    """Return a flat honeycomb layer of triazine and phenylene rings."""
    net = layer_net("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0))
    return build(net, database.get_bb("N19"), database.get_bb("E14"))


@pytest.fixture(scope="module")
def two_layers(database):
    """Return the same layer twice in one cell."""
    net = layer_net("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0))
    return build(
        net * (1, 1, 2), database.get_bb("N19"), database.get_bb("E14")
    )


@pytest.fixture(scope="module")
def make_block(tmp_path_factory):
    """Return a function that makes a block from symbols and positions."""
    folder = tmp_path_factory.mktemp("blocks")

    def make(name, rows):
        lines = [f"{s} {x:.5f} {y:.5f} {z:.5f}" for s, x, y, z in rows]
        path = folder / f"{name}.xyz"
        path.write_text("\n".join([str(len(rows)), name, *lines, ""]))
        return pm.BuildingBlock(path)

    return make


@pytest.fixture(scope="module")
def chain(make_block):
    """Return a function that makes a straight linker of n carbon atoms."""

    def make(n):
        places = 1.3 * (np.arange(n) - (n - 1) / 2)
        end = places[-1] + 0.75
        rows = [("C", x, 0, 0) for x in places]
        rows += [("X", end, 0, 0), ("X", -end, 0, 0)]
        return make_block(f"chain{n}", rows)

    return make


@pytest.fixture(scope="module")
def cross(make_block):
    """Return an atom with six neighbors."""
    ends = [("X", *(0.8 * s * axis)) for axis in np.eye(3) for s in (1.0, -1.0)]
    return make_block("cross", [("Fe", 0, 0, 0), *ends])


@pytest.fixture(scope="module")
def pcu(database, cross, chain):
    """Return a cubic net with one node per cell and a lot of room."""
    return build(database.get_topo("pcu"), cross, chain(8))


# --- Layers ------------------------------------------------------------------


@pytest.mark.parametrize("stacking", STACKINGS)
def test_a_layer_is_stacked(hcb, stacking):
    stacked = pm.stack_layers(hcb, stacking)
    assert_packed(hcb, stacked)
    n = 2 if stacking in ("serrated", "staggered") else 1
    packing = stacked.info["packing"]
    assert packing["copies"] == n
    assert packing["stacking"] == stacking
    assert packing["room"] > 0.9
    # The layers are as large and as far apart as before.
    old, new = hcb.atoms.cell.array, stacked.atoms.cell.array
    np.testing.assert_allclose(new[:2], old[:2], atol=1e-6)
    assert new[2, 2] == pytest.approx(n * old[2, 2])
    found = pieces(stacked)
    assert [piece.periodicity for piece in found] == [2] * n
    assert [net.periodicity for net in nets(stacked)] == [2] * n
    # The offsets that were used give the same structure again.
    again = pm.stack_layers(hcb, packing["offsets"])
    assert same_places(again, stacked)


@pytest.mark.parametrize("stacking", ["inclined", "abc"])
def test_no_bond_turns_in_a_slanted_cell(hcb, stacking):
    stacked = pm.stack_layers(hcb, stacking)
    np.testing.assert_allclose(
        bond_vectors(stacked), bond_vectors(hcb), atol=1e-6
    )
    a, b, c = stacked.atoms.cell.array
    assert abs(c @ np.cross(a, b)) < 0.99 * np.linalg.norm(c) * np.linalg.norm(
        np.cross(a, b)
    )


@pytest.mark.parametrize(
    ("lattice", "a", "coordination", "position", "node", "offset"),
    [
        (HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0), "N19", (1 / 3, 2 / 3)),
        (TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0), "N13", (1 / 2, 1 / 2)),
        (HEXAGONAL, 2.0, 4, (0.5, 0.0, 0.0), "N1", (1 / 2, 0)),
    ],
    ids=["hcb", "sql", "kgm"],
)
def test_a_node_of_a_staggered_layer_lies_above_the_pore(
    database, lattice, a, coordination, position, node, offset
):
    net = layer_net("net", lattice, a, coordination, position)
    layer = build(net, database.get_bb(node), database.get_bb("E14"))
    stacked = pm.stack_layers(layer, "staggered")
    assert_packed(layer, stacked)
    offsets = stacked.info["packing"]["offsets"]
    np.testing.assert_allclose(
        offsets, [offset, np.negative(offset)], atol=0.02
    )


@pytest.mark.parametrize("direction", [0, 30, 90, 180, 270])
def test_slip_in_an_oblique_unequal_cell_is_given_in_angstrom(hcb, direction):
    """Angles are from a. The length of b is irrelevant."""
    plane = np.array([[4.0, 0, 0], [1, 7, 0]])
    layer = replace(find_layer(hcb), plane=plane)
    angle = np.deg2rad(direction)
    expected = 2.5 * np.array([np.cos(angle), np.sin(angle), 0])
    np.testing.assert_allclose(
        layer.slipped(2.5, direction) @ plane, expected, atol=1e-12
    )


def test_the_slip_has_the_length_and_direction_that_were_asked_for(hcb):
    stacked = pm.stack_layers(hcb, "inclined", slip=2.5, direction=90)
    a, _, c = stacked.atoms.cell.array
    assert np.hypot(*c[:2]) == pytest.approx(2.5)
    assert a @ c == pytest.approx(0, abs=1e-6)
    back_and_forth = pm.stack_layers(hcb, "serrated", slip=2.5, direction=90)
    offsets = back_and_forth.info["packing"]["offsets"]
    np.testing.assert_allclose(offsets[0], -offsets[1])
    np.testing.assert_allclose(
        offsets[0] @ stacked.atoms.cell[:2], c * [1, 1, 0], atol=1e-6
    )


def test_the_default_direction_keeps_atoms_from_lying_on_each_other(hcb):
    """No other direction has clearly less contact between the layers."""

    def contact(framework):
        radii = clash_radii(framework.atoms.numbers) / CLASH_FRACTION
        i, j, images, distances = ase.neighborlist.neighbor_list(
            "ijSd", framework.atoms, 6.0
        )
        above = images[:, 2] != 0
        ratios = ((radii[i] + radii[j]) / distances)[above]
        return np.sum(ratios**12)

    best = contact(pm.stack_layers(hcb, "inclined"))
    others = [
        contact(pm.stack_layers(hcb, "inclined", direction=angle))
        for angle in range(0, 360, 20)
    ]
    assert best < 1.02 * min(others)


def test_the_spacing_can_be_set(hcb):
    stacked = pm.stack_layers(hcb, "staggered", spacing=3.6)
    assert_packed(hcb, stacked)
    assert stacked.atoms.cell[2, 2] == pytest.approx(7.2)
    assert stacked.info["packing"]["summary"] == (
        "staggered, 2 layers per cell, 3.60 angstrom apart"
    )


@pytest.mark.parametrize("stacking", STACKINGS)
@pytest.mark.parametrize("node", ["N19", "N126"])
def test_the_closest_contact_is_that_of_the_new_stack(
    database, hcb, node, stacking
):
    """Layers that were too close need not be so any more, and vice versa."""
    net = hcb.info["topology"]
    blocks = {0: database.get_bb(node)}, {(0, 0): database.get_bb("E14")}
    # The interior of one layer decides if the next one is far away.
    tight, loose = (
        pm.Builder().build_by_type(net, *blocks, gap=gap) for gap in (1.0, 20.0)
    )
    alone = loose.info["min_contact"]
    apart = pm.stack_layers(tight, stacking, spacing=20.0)
    assert apart.info["min_contact"] == pytest.approx(alone, abs=1e-4)
    close = pm.stack_layers(loose, stacking, spacing=2.5)
    nearest = close.info["packing"]["room"]
    assert nearest < alone
    assert close.info["min_contact"] == pytest.approx(nearest)


def test_a_sequence_of_offsets_gives_as_many_layers(hcb):
    steps = [(0.1, 0.0), (0.0, 0.2), (0.3, 0.1)]
    stacked = pm.stack_layers(hcb, steps)
    assert_packed(hcb, stacked)
    assert len(stacked.atoms) == 3 * len(hcb.atoms)
    centers = [
        stacked.info["topology"].atoms.positions[k * 5 : k * 5 + 2].mean(axis=0)
        for k in range(3)
    ]
    moved = np.diff(centers, axis=0) @ np.linalg.inv(hcb.atoms.cell.array)
    np.testing.assert_allclose(moved, [(0.1, 0, 1), (0, 0.2, 1)], atol=1e-6)
    # The last offset leads to the first layer of the next cell.
    expected = (0.4, 0.3) @ hcb.atoms.cell.array[:2]
    np.testing.assert_allclose(
        stacked.atoms.cell[2, :2], expected[:2], atol=1e-5
    )


@pytest.mark.parametrize("stacking", STACKINGS)
def test_equal_layers_are_taken_apart_first(hcb, two_layers, stacking):
    """What was stacked before, by a builder or here, makes no difference."""
    for given in (pm.stack_layers(hcb, stacking), two_layers):
        flat = pm.stack_layers(given, "eclipsed")
        assert len(flat.atoms) == len(hcb.atoms)
        np.testing.assert_allclose(
            flat.atoms.cell.array, hcb.atoms.cell.array, atol=1e-3
        )
    stacked = pm.stack_layers(two_layers, stacking)
    assert_packed(flat, stacked)
    assert stacked.info["packing"]["copies"] in (1, 2)
    assert len(stacked.atoms) == stacked.info["packing"]["copies"] * len(
        hcb.atoms
    )


@pytest.mark.parametrize(
    "height, move", [(4.8, False), (5.004, False), (5.1, True)]
)
def test_stack_begins_above_the_widest_gap(height, move):
    """Keep the old origin if two gaps differ by less than 0.01 Å."""
    layers = [
        _Standing(z, z, z, SimpleNamespace(vertices=[i]))
        for i, z in enumerate([0, height])
    ]
    cells = np.zeros((2, 3), int)
    stacked = _cut_between(layers, 10, cells, np.array([0, 0, 1]))
    expected = [height, 10] if move else [0, height]
    assert [layer.mean for layer in stacked] == expected
    np.testing.assert_array_equal(cells, [[0, 0, int(move)], [0, 0, 0]])


def test_the_lowest_layer_keeps_its_slots_when_listed_last(two_layers):
    """Moving the origin by half a cell exchanges the two equal layers."""
    shifted = copy.deepcopy(two_layers)
    shifted.atoms.translate(shifted.atoms.cell[2] / 2)
    shifted.wrap()
    flat = pm.stack_layers(shifted, "eclipsed")
    assert 2 * len(flat.atoms) == len(two_layers.atoms)
    net = flat.info["topology"]
    assert (net.n_nodes, net.n_edges) == (2, 3)
    assert_owned(flat)


def test_stacking_keeps_the_first_listed_node_on_its_ring(hcb):
    """In a doubled honeycomb the last node meets the first across a face."""
    layer = pm.make_supercell(hcb, (2, 1, 1))
    node = layer.info["topology"].node_indices[-1]
    reversed_layer = Framework(
        layer.atoms[::-1],
        len(layer.atoms) - 1 - layer.bonds,
        layer.bond_types,
        layer.info,
        bond_images=layer.bond_images,
    )
    packed = pm.stack_layers(reversed_layer, "eclipsed")
    center = packed.info["located_bbs"][node].connection_points.mean(axis=0)
    position = packed.info["topology"].atoms.positions[node]
    np.testing.assert_allclose(position, center, rtol=0, atol=1e-6)


def test_unevenly_spaced_layers_are_stacked_together(two_layers):
    given = pickle.loads(pickle.dumps(two_layers))
    upper = max(
        pieces(given), key=lambda p: given.atoms.positions[p.vertices, 2].mean()
    )
    given.atoms.positions[upper.vertices] += [0.5, 0.0, 0.8]
    stacked = pm.stack_layers(given, "abc")
    assert stacked.info["packing"]["copies"] == 1
    assert len(stacked.atoms) == len(given.atoms)
    assert stacked.info["packing"]["spacing"] == pytest.approx(6.8, abs=0.1)
    assert abs(stacked.info["packing"]["room"] - room(stacked)) < 1e-6


def test_the_layers_may_lie_in_any_plane_of_the_cell(hcb):
    """Cells from other programs put the layers along b and c, or slant a."""
    turned = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
    slanted = [[1, 0, 1], [0, 1, 0], [0, 0, 1]]
    for basis in (turned, slanted):
        atoms = hcb.atoms.copy()
        atoms.set_cell(basis @ hcb.atoms.cell.array)
        given = Framework(atoms, hcb.bonds, hcb.bond_types, {}, wrap=True)
        stacked = pm.stack_layers(given, "eclipsed")
        np.testing.assert_allclose(
            stacked.atoms.cell.cellpar(), hcb.atoms.cell.cellpar(), atol=1e-3
        )
        assert room(stacked) == pytest.approx(
            stacked.info["packing"]["room"], abs=1e-6
        )


@pytest.mark.parametrize("shuffled", [False, True])
def test_atoms_may_be_relaxed_folded_and_listed_in_another_order(hcb, shuffled):
    """Neither has an effect on where a node goes."""
    rng = np.random.default_rng(3)
    atoms = hcb.atoms.copy()
    atoms.positions += rng.normal([3, 5, 1], 0.03, atoms.positions.shape)
    atoms.wrap()
    order = np.arange(len(atoms))
    if shuffled:
        order = rng.permutation(order)
    relaxed = Framework(
        atoms[order],
        np.argsort(order)[hcb.bonds],
        hcb.bond_types,
        hcb.info,
        wrap=True,
    )
    relaxed = pickle.loads(pickle.dumps(relaxed))
    stacked = pm.stack_layers(relaxed, "staggered")
    first = np.mod(stacked.info["packing"]["offsets"][0], 1)
    assert sorted(first) == pytest.approx([1 / 3, 2 / 3], abs=0.01)
    lengths = np.linalg.norm(bond_vectors(stacked), axis=1)
    assert lengths.max() < 1.8
    assert room(stacked) == pytest.approx(
        stacked.info["packing"]["room"], abs=1e-6
    )


def test_an_edited_framework_needs_offsets_where_nobody_knows_the_nodes(
    hcb, tmp_path
):
    gone = np.flatnonzero(hcb.atoms.numbers == 1)[0]
    kept = np.delete(np.arange(len(hcb.atoms)), gone)
    inside = (hcb.bonds != gone).all(axis=1)
    edited = Framework(
        hcb.atoms[kept],
        np.searchsorted(kept, hcb.bonds[inside]),
        [t for t, keep in zip(hcb.bond_types, inside, strict=True) if keep],
        hcb.info,
        wrap=True,
        bond_images=hcb.bond_images[inside],
    )
    with pytest.raises(ValueError, match="Pass the offsets of the layers"):
        pm.stack_layers(edited, "staggered")
    stacked = pm.stack_layers(edited, [(1 / 3, 2 / 3), (-1 / 3, -2 / 3)])
    assert len(stacked.atoms) == 2 * len(kept)
    # Nor does anybody know which atoms belong to the same block.
    assert "min_contact" not in stacked.info
    stacked.write_cif(tmp_path / "edited.cif")
    assert "Packing: custom, 2 layers" in (tmp_path / "edited.cif").read_text()


def test_overlapping_layers_are_reported_with_a_spacing_that_has_room(
    hcb, caplog
):
    stacked = pm.stack_layers(hcb, "eclipsed", spacing=1.5)
    assert stacked.info["packing"]["room"] < CLASH_FRACTION
    text = caplog.records[-1].getMessage()
    assert "The layers overlap" in text
    enough = float(text.split("spacing=")[1].rstrip("."))
    better = pm.stack_layers(hcb, "eclipsed", spacing=enough)
    assert better.info["packing"]["room"] >= CLASH_FRACTION
    assert enough < 3.0


@pytest.mark.parametrize(
    ("stacking", "options", "message"),
    [
        ("zigzag", {}, "choose one of eclipsed"),
        ([0.5, 0.5], {}, "one pair of numbers for each layer"),
        ([], {}, "one pair of numbers for each layer"),
        ([(np.nan, 0)], {}, "finite"),
        ("abc", {"direction": 30}, "are for 'inclined' and 'serrated'"),
        (np.eye(2), {"direction": 30}, "are for 'inclined' and 'serrated'"),
        # The usual length is no reason to ignore it.
        ("eclipsed", {"slip": 1.7}, "are for 'inclined' and 'serrated'"),
        ("inclined", {"direction": np.inf}, "finite angle"),
        ("inclined", {"slip": -1}, "slip"),
        ("eclipsed", {"spacing": 0}, "spacing must be positive"),
    ],
)
def test_arguments_without_sense_are_refused(hcb, stacking, options, message):
    with pytest.raises(ValueError, match=message):
        pm.stack_layers(hcb, stacking, **options)


def test_only_layers_can_be_stacked(pcu):
    with pytest.raises(ValueError, match=r"three directions.*interpenetrate"):
        pm.stack_layers(pcu, "eclipsed")


# --- Interpenetration --------------------------------------------------------


def translations(copies):
    """Return all vectors with multiples of 1 / copies as components."""
    return np.array(list(itertools.product(range(copies), repeat=3))) / copies


@pytest.mark.parametrize("copies", [2, 3])
def test_the_translation_with_the_most_room_is_chosen(pcu, copies):
    """Compared with all others, one by one."""
    packed = pm.interpenetrate(pcu, copies)
    assert_packed(pcu, packed)
    assert [net.periodicity for net in nets(packed)] == [3] * copies
    vectors = translations(copies)[1:]
    if copies == 3:
        # Room is the same in all directions that a cube regards as equal.
        vectors = vectors[(np.diff(vectors, axis=1) >= 0).all(axis=1)]
    rooms = [
        min(room(pm.interpenetrate(pcu, copies, shift=v)), 1.6) for v in vectors
    ]
    assert min(room(packed), 1.6) >= max(rooms) - 0.002


def test_copies_are_related_by_fractions_of_the_net_not_of_the_cell(
    pcu, database, cross, chain
):
    """A cell of eight nodes gives the same structure as one of a single node."""
    large = build(database.get_topo("pcu") * 2, cross, chain(8))
    packed = pm.interpenetrate(large, 2)
    assert_packed(large, packed)
    np.testing.assert_allclose(packed.info["packing"]["shifts"], [[0.25] * 3])
    small = pm.interpenetrate(pcu, 2)
    np.testing.assert_allclose(small.info["packing"]["shifts"], [[0.5] * 3])
    assert packed.info["packing"]["room"] == pytest.approx(
        small.info["packing"]["room"], abs=1e-3
    )
    assert pm.max_interpenetration(large) == pytest.approx(
        pm.max_interpenetration(pcu), abs=1e-3
    )


def test_as_many_copies_as_have_room(pcu):
    """A refusal tells how many copies fit and whether to invert them."""
    most, inverted, space = pm.max_interpenetration(pcu)
    assert most > 2
    assert not inverted
    packed = pm.interpenetrate(pcu, most)
    assert room(packed) == pytest.approx(space)
    assert space >= CLASH_FRACTION
    with pytest.raises(ValueError, match=f"largest number that fits is {most}"):
        pm.interpenetrate(pcu, most + 1)
    # Even alternating the copies would leave one too many upright.
    with pytest.raises(ValueError, match=f"fits is {most}.*without inversion"):
        pm.interpenetrate(pcu, 2 * most + 1, inverted=True)
    assert pm.max_interpenetration(pcu, limit=2).copies == 2
    assert pm.max_interpenetration(pcu, limit=1).copies == 1


def test_a_net_without_room_says_so(database, cross):
    dense = build(database.get_topo("pcu"), cross)
    assert pm.max_interpenetration(dense) == (1, False, np.inf)
    with pytest.raises(ValueError, match="nor for any other number"):
        pm.interpenetrate(dense)


def test_one_copy_is_the_framework_itself(pcu):
    packed = pm.interpenetrate(pcu, 1)
    assert_packed(pcu, packed)
    assert same_places(packed, pcu)
    assert packed.info["packing"]["room"] == np.inf
    assert packed.info["min_contact"] == pytest.approx(pcu.info["min_contact"])


def test_copies_go_where_the_user_wants_them(pcu, caplog):
    step = np.array([0.6, 0.6, 0.6])
    one_vector = pm.interpenetrate(pcu, 3, shift=step / 2)
    each = pm.interpenetrate(pcu, 3, shift=[step / 2, step])
    assert same_places(one_vector, each)
    # A quarter turn of the cubic net does not preserve these offsets.
    assert each.info["topology"].atoms.info["spacegroup"] == "P1"
    n = len(pcu.atoms)
    moves = one_vector.atoms.get_scaled_positions(wrap=False)[2 * n :]
    moves = moves - pcu.atoms.get_scaled_positions(wrap=False) - step
    np.testing.assert_allclose(moves, np.rint(moves), atol=1e-6)
    assert not caplog.records

    overlapping = pm.interpenetrate(pcu, 2, shift=(0.02, 0, 0))
    assert_packed(pcu, overlapping)
    assert "The copies overlap" in caplog.records[-1].getMessage()


def test_an_inverted_copy_can_fit_between_grid_points():
    """One site per cube leaves most room at the body center.

    The grid has three points per edge and misses the center. Even its
    best point is too close to a corner for another hydrogen.
    """
    side = 2.16
    atoms = ase.Atoms("H", cell=[side] * 3, pbc=True)
    framework = Framework(
        atoms,
        np.zeros((3, 2), int),
        ["S"] * 3,
        {},
        wrap=False,
        bond_images=np.eye(3, dtype=int),
    )
    copies = Nets(framework)
    diameter = 2 * copies.around.radii[0]
    assert side / np.sqrt(3) < diameter * CLASH_FRACTION < side * np.sqrt(3) / 2
    places = copies._inverted_places(np.zeros((1, 3)))
    _, best = max(places, key=lambda pair: pair[1])
    assert best == pytest.approx(side * np.sqrt(3) / 2 / diameter, abs=0.002)


def test_every_second_copy_can_be_inverted(pcu):
    packed = pm.interpenetrate(pcu, 2, inverted=True)
    assert_packed(pcu, packed)
    n = len(pcu.atoms)
    half = len(packed.bonds) // 2
    np.testing.assert_allclose(
        bond_vectors(packed)[half:], -bond_vectors(packed)[:half], atol=1e-6
    )
    # At least as good as a translation, for the framework has a center.
    straight = pm.interpenetrate(pcu, 2).info["packing"]["room"]
    assert packed.info["packing"]["room"] > straight - 0.005
    assert packed.info["packing"]["copy_of_atom"].tolist() == [0] * n + [1] * n

    again = pm.interpenetrate(
        pcu, 2, shift=packed.info["packing"]["shifts"], inverted=True
    )
    assert same_places(again, packed)


@pytest.mark.parametrize("inverted", [False, True])
def test_the_room_is_right_for_any_positions(pcu, inverted):
    rng = np.random.default_rng(5)
    for _ in range(4):
        shifts = rng.random((3, 3))
        packed = pm.interpenetrate(pcu, 4, shift=shifts, inverted=inverted)
        assert_packed(pcu, packed)


@pytest.mark.parametrize(
    ("copies", "shift", "message"),
    [
        (0, None, "positive integer"),
        (2.5, None, "positive integer"),
        (True, None, "positive integer"),
        ("2", None, "positive integer"),
        (np.inf, None, "positive integer"),
        (np.nan, None, "positive integer"),
        # As many positions would fill the memory of any computer.
        (10**9, None, "no room for 1000000000 copies"),
        (2, (1, 2), "one vector of three numbers"),
        (3, [(1, 2, 3)], "a list of 2 such vectors"),
        (2, (np.nan, 0, 0), "finite"),
    ],
)
def test_copies_without_sense_are_refused(pcu, copies, shift, message):
    with pytest.raises(ValueError, match=message):
        pm.interpenetrate(pcu, copies, shift=shift)


def test_only_nets_in_three_directions_interpenetrate(hcb):
    for function in (pm.interpenetrate, pm.max_interpenetration):
        with pytest.raises(ValueError, match=r"layers.*stack_layers"):
            function(hcb)


# --- Both --------------------------------------------------------------------


@pytest.mark.parametrize("name", ["hcb", "pcu"])
def test_the_given_framework_is_not_changed(name, request):
    given = request.getfixturevalue(name)
    before = copy.deepcopy(given)
    if name == "hcb":
        packed = pm.stack_layers(given, "staggered")
    else:
        packed = pm.interpenetrate(given, 2, inverted=True)
    packed.atoms.positions += 1.0
    packed.info["topology"].atoms.positions += 1.0
    packed.info["located_bbs"][0].atoms.positions += 1.0
    np.testing.assert_array_equal(given.atoms.positions, before.atoms.positions)
    np.testing.assert_array_equal(given.bonds, before.bonds)
    np.testing.assert_array_equal(given.bond_images, before.bond_images)
    assert given.info.keys() == before.info.keys()
    np.testing.assert_array_equal(
        given.info["topology"].atoms.positions,
        before.info["topology"].atoms.positions,
    )
    np.testing.assert_array_equal(
        given.info["located_bbs"][0].atoms.positions,
        before.info["located_bbs"][0].atoms.positions,
    )


def test_atoms_without_a_net_can_be_packed(hcb, pcu, tmp_path):
    """Only the atoms, the bonds and the cell are needed."""
    for given in (hcb, pcu):
        plain = Framework(
            given.atoms,
            given.bonds,
            given.bond_types,
            {},
            wrap=True,
            bond_images=given.bond_images,
        )
        if given is hcb:
            packed = pm.stack_layers(plain, "serrated")
        else:
            packed = pm.interpenetrate(plain, 2)
        assert packed.info.keys() == {"packing"}
        assert room(packed) >= CLASH_FRACTION
        packed.write_cif(tmp_path / "plain.cif")
        summary = packed.info["packing"]["summary"]
        assert f"Packing: {summary}" in (tmp_path / "plain.cif").read_text()


# --- Larger cells ------------------------------------------------------------


def assert_repeated(small, large, repeats):
    """Check that a packing is the same in a larger cell."""
    packing = large.info["packing"]
    copies = packing["copy_of_atom"]
    # Bonds lead to the same copy, also where a layer was folded.
    i, j = large.bonds.T
    np.testing.assert_array_equal(copies[i], copies[j])
    assert len(set(np.bincount(copies))) == 1
    assert copies.max() + 1 == packing["copies"] == len(pieces(large))
    assert packing["room"] == small.info["packing"]["room"]
    if packing["room"] < 1.5:
        assert room(large) == pytest.approx(packing["room"], abs=1e-6)
    np.testing.assert_allclose(
        large.atoms.cell.array, np.diag(repeats) @ small.atoms.cell.array
    )


def assert_same_copies(framework, other, repeats):
    """Check that two packings are the same.

    The atoms may be listed in any order, and the third cell vector may lead to
    another of the cells that were put together.
    """
    cell = framework.atoms.cell.array
    change = other.atoms.cell.array @ np.linalg.inv(cell)
    steps = change * repeats
    np.testing.assert_allclose(np.tril(np.rint(steps)), steps, atol=1e-6)
    np.testing.assert_allclose(np.diag(change), 1)
    moves = (framework.atoms.positions[:, None] - other.atoms.positions) @ (
        np.linalg.inv(cell)
    )
    distances = np.linalg.norm((moves - np.rint(moves)) @ cell, axis=2)
    partners = distances.argmin(axis=1)
    assert distances.min(axis=1).max() < 1e-6
    assert len(set(partners)) == len(framework.atoms)
    np.testing.assert_array_equal(
        framework.info["packing"]["copy_of_atom"],
        other.info["packing"]["copy_of_atom"][partners],
    )


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("repeats", [(2, 1, 1), (1, 2, 3)])
@pytest.mark.parametrize("stacking", STACKINGS)
def test_stacked_layers_in_a_larger_cell(hcb, stacking, repeats, known):
    """There are more layers, and their offsets still give the same structure."""
    given = hcb.atoms.copy()
    given.positions[:, 2] += 0.02 * (-1) ** np.arange(len(given))
    layer = Framework(
        given, hcb.bonds, hcb.bond_types, hcb.info if known else {}
    )
    offsets = pm.stack_layers(hcb, stacking).info["packing"]["offsets"]
    small = pm.stack_layers(layer, offsets)
    # The first layer goes to both sides of the bottom of the cell.
    lowest = small.info["packing"]["copy_of_atom"] == 0
    height = small.atoms.get_scaled_positions(wrap=False)[lowest, 2].mean()
    down = (0.001 - height) * small.atoms.cell.array[2]
    small.atoms.positions += down
    small.wrap()
    assert np.ptp(small.atoms.get_scaled_positions()[lowest, 2]) > 0.9
    large = pm.make_supercell(small, repeats)
    assert_repeated(small, large, repeats)

    packing = large.info["packing"]
    n = small.info["packing"]["copies"] * repeats[2]
    assert packing["copies"] == n
    assert packing["summary"].split(", ")[1].startswith(f"{n} layer")
    again = pm.stack_layers(
        pm.make_supercell(layer, (*repeats[:2], 1)), packing["offsets"]
    )
    again.atoms.positions += down
    assert_same_copies(large, again, repeats)


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("copies", [2, 3])
def test_interpenetrated_nets_in_a_larger_cell(pcu, copies, inverted):
    """There are as many nets as before, moved as before."""
    repeats = (2, 1, 3)
    small = pm.interpenetrate(pcu, copies, inverted=inverted)
    large = pm.make_supercell(small, repeats)
    assert_repeated(small, large, repeats)
    packing = large.info["packing"]
    assert packing["copies"] == copies
    again = pm.interpenetrate(
        pm.make_supercell(pcu, repeats),
        copies,
        shift=packing["shifts"],
        inverted=inverted,
    )
    assert again.info["packing"]["room"] == pytest.approx(packing["room"])
    assert_same_copies(large, again, repeats)


def test_a_packing_remembers_what_is_missing(hcb, pcu):
    """Slots that are empty stay empty in every copy, and in larger cells."""
    for given, pack in [
        (hcb, lambda framework: pm.stack_layers(framework, "serrated")),
        (pcu, lambda framework: pm.interpenetrate(framework, 2)),
    ]:
        slot = int(given.info["topology"].edge_indices[0])
        lacking = pm.remove_blocks(given, slot)
        packed = pack(lacking)
        n = given.info["topology"].n_slots
        large = pm.make_supercell(packed, (1, 1, 2))
        for framework in (packed, large):
            blocks = framework.info["located_bbs"]
            empty = [
                k
                for k, block in enumerate(blocks)
                if block is None or block.replaces is not None
            ]
            assert empty == [*range(slot, len(blocks), n)]
            assert_owned(framework)
        # They can also be taken out afterwards.
        after = pm.remove_blocks(pack(given), empty[:2])
        assert_owned(after)
        copies = after.info["packing"]["copy_of_atom"]
        i, j = after.bonds.T
        np.testing.assert_array_equal(copies[i], copies[j])


def test_layers_that_slipped_stay_whole_in_a_larger_cell(hcb):
    """Half a cell is neither here nor there, but it is for all atoms of a block."""
    small = pm.stack_layers(hcb, [(0, 0), (0, 0)])
    upper = small.info["packing"]["copy_of_atom"] == 1
    noise = np.random.default_rng(2).normal(0, 0.03, (upper.sum(), 3))
    small.atoms.positions[upper] += small.atoms.cell.array[0] / 2 + noise
    large = pm.make_supercell(small, (2, 1, 1))
    np.testing.assert_array_equal(large.atom_slots, np.sort(large.atom_slots))
    assert_owned(large)


def assert_owned(framework):
    """Check that the atoms of every slot are those of its block."""
    numbers = [
        framework.atoms.numbers[framework.atom_slots == k].tolist()
        for k in range(framework.info["topology"].n_slots)
    ]
    assert numbers == [
        []
        if block is None
        else block.atoms.numbers[block.atoms.numbers != 0].tolist()
        for block in framework.info["located_bbs"]
    ]


def test_a_layer_with_a_net_but_no_atom_assignments_can_be_stacked(hcb):
    """The topology alone gives no atom positions for aligning the nodes."""
    layer = Framework(
        hcb.atoms,
        hcb.bonds,
        hcb.bond_types,
        {"topology": hcb.info["topology"]},
        wrap=True,
        bond_images=hcb.bond_images,
    )
    packed = pm.stack_layers(layer, "serrated")
    assert len(packed.atoms) == 2 * len(hcb.atoms)


def test_two_unassigned_layers_cannot_be_matched_to_slots(two_layers):
    """There is no way to tell which of two copies has which blocks."""
    layers = Framework(
        two_layers.atoms.copy(),
        two_layers.bonds,
        two_layers.bond_types,
        {"topology": two_layers.info["topology"]},
        wrap=True,
        bond_images=two_layers.bond_images,
    )
    unit = find_layer(layers).unit
    assert unit.owners is None and unit.part is None
    assert len(unit.atoms) == len(two_layers.atoms)


def test_every_edge_stays_beside_its_first_end_across_the_cell(hcb):
    """An edge and its first node must come from corresponding images."""
    part = find_layer(pm.make_supercell(hcb, (2, 2, 1))).unit.part
    net = part.net
    positions = net.atoms.positions + part.slot_cells @ net.atoms.cell.array
    for edge in net.edge_indices:
        end = net.neighbor_list[edge][0]
        np.testing.assert_allclose(
            positions[end.index] - positions[edge],
            end.distance_vector,
            atol=1e-8,
        )


@pytest.mark.parametrize("width", [0.49, 1.01, 2.01, 3.01])
def test_a_push_includes_every_image_within_reach(width):
    """For a chain of period two the neighbors lie at even distances."""
    chain = Surroundings(
        np.array([6]), np.zeros((1, 3)), np.array([[2.0, 0, 0]])
    )
    pair = 1.0 + chain.radii[0]
    vectors, sums = chain.pushes(
        np.array([[10.0, 0, 0]]), np.ones(1), 2 * width / pair
    )
    n = int(width)
    np.testing.assert_allclose(np.sort(vectors[:, 0]), 2 * np.arange(-n, n + 1))
    np.testing.assert_allclose(vectors[:, 1:], 0)
    np.testing.assert_allclose(sums, pair)


def test_a_sheet_in_another_cell_has_the_same_height(hcb):
    """A shift by entire periods preserves the plane of the atoms."""
    layer = find_layer(hcb)
    for n in (-2, 1, 3):
        shifted = copy.deepcopy(hcb)
        shifted.atoms.positions += n * shifted.atoms.cell[2]
        again = find_layer(shifted)
        np.testing.assert_allclose(again.heights, layer.heights, atol=1e-8)
        np.testing.assert_allclose(again.nodes, layer.nodes, atol=1e-8)


def test_a_node_follows_the_atoms_of_its_own_ring(hcb):
    """Move just one triazine, leaving the other and the linkers alone."""
    before = find_layer(hcb)
    shifted = copy.deepcopy(hcb)
    slot = shifted.info["topology"].node_indices[0]
    shifted.atoms.positions[shifted.atom_slots == slot, 0] += 0.2
    steps = find_layer(shifted).nodes - before.nodes
    np.testing.assert_allclose(np.sort(steps[:, 0]), [0, 0.2], atol=1e-8)
    np.testing.assert_allclose(steps[:, 1:], 0, atol=1e-8)


@pytest.mark.parametrize("n", [2, 5, 13, 49])
def test_partial_contact_search_bounds_the_nearest_pair(n):
    """The first sample starts with atom zero and larger samples span the row."""
    x = np.zeros((n, 3))
    x[:, 0] = np.arange(n)
    row = Surroundings(np.full(n, 6), x, np.eye(3) * (2 * n))
    shifts = np.array([[0.5, 0, 0], [1, 0, 0], [n - 1, 0, 0]])
    for sign in (-1, 1):
        full = row.room(shifts, sign=sign)
        for sample in row.samples():
            assert sample[0] == 0
            assert np.all(np.diff(sample) > 0)
            if len(sample) > 1:
                assert sample[-1] == n - 1
            assert np.all(row.room(shifts, sample, sign) >= full)
        assert full[0] == pytest.approx(0.5 / (2 * row.radii[0]))
        np.testing.assert_allclose(full[1:], 0)


@pytest.mark.parametrize("distance", [0.0, 0.25, 0.5, 1.0, 2.0, 8.0, 10.0])
def test_contact_of_two_carbon_atoms(distance):
    """Pressure falls as the twelfth power and is bounded at half an angstrom."""
    around = Surroundings(np.array([6]), np.zeros((1, 3)), np.eye(3) * 30)
    expected = (
        (2 * around.radii[0] / max(distance, 0.5)) ** 12 if distance < 9 else 0
    )
    for image in (-30, 0, 30):
        assert around.contact(
            np.array([distance + image, 0.0, 0.0])
        ) == pytest.approx(expected)


@pytest.mark.parametrize("sign", [-1, 1])
def test_the_missing_linker_moves_with_its_caps(database, sign):
    """First move to the chosen image, then invert, then pack the copy."""
    capped = cap_ends(database.get_bb("E14"))
    move, shift = np.array([2.0, -3.0, 4.0]), np.array([0.25, 1.5, -0.1])
    original = capped.replaces.atoms.positions.copy()
    placed = _move_blocks(capped, sign, move, shift)
    np.testing.assert_allclose(
        placed.replaces.atoms.positions, shift + sign * (original + move)
    )
    np.testing.assert_allclose(
        placed.connection_points, placed.replaces.connection_points
    )
    np.testing.assert_array_equal(capped.replaces.atoms.positions, original)
