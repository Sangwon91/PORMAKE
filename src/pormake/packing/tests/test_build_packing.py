"""Layers and nets of real materials, compared with their crystals.

The cells are those of the CIF files that come with the publications. Blocks
are drawn with the usual bond lengths; nothing in them was fitted to a crystal.
"""

import math

import ase
import ase.io
import ase.neighborlist
import numpy as np
import pytest
from ase.data import covalent_radii
from net_tools import DATA, HEXAGONAL, layer_net
from scipy.spatial import cKDTree

import pormake as pm
from pormake.assembly.contacts import CLASH_FRACTION
from pormake.assembly.framework import Framework
from pormake.blocks.periodic_index import load_periodic_block
from pormake.nets.periodic_graph import PeriodicGraph, components
from pormake.rods_sheets.periodic_builder import PeriodicBuilder

from .packing_checks import assert_packed, nets, pieces, room

CRYSTALS = DATA / "crystals"


def turned(rows, n):
    """Repeat atoms n times around the z axis."""
    found = []
    for k in range(n):
        c, s = math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)
        found += [
            (symbol, c * x - s * y, s * x + c * y) for symbol, x, y in rows
        ]
    return found


# The B3O3 ring of COF-1.
BOROXINE = turned([("B", 1.38, 0), ("O", 0.69, 1.195), ("X", 2.16, 0)], 3)

# Hexahydroxytriphenylene with the boron atoms of COF-5.
TRIPHENYLENE = turned(
    [
        ("C", 1.21, 0.70),
        ("C", 1.21, -0.70),
        ("C", 2.42, 1.40),
        ("C", 2.42, -1.40),
        ("H", 2.42, 2.48),
        ("H", 2.42, -2.48),
        ("C", 3.63, 0.70),
        ("C", 3.63, -0.70),
        ("O", 4.94, 1.14),
        ("O", 4.94, -1.14),
        ("B", 5.74, 0),
        ("X", 6.52, 0),
    ],
    3,
)


def imine_linker(n_rings):
    """Return the flat N=CH-(C6H4)n-CH=N of COF-300 and COF-320."""
    half = 1.39
    centers = [0.0] if n_rings == 1 else [-half - 0.745, half + 0.745]
    rows = []
    for center in centers:
        for k in range(6):
            c, s = math.cos(math.pi * k / 3), math.sin(math.pi * k / 3)
            rows.append(("C", center + half * c, half * s))
            if k % 3:
                rows.append(("H", center + 2.47 * c, 2.47 * s))
    end = centers[-1] + half
    for sign in (1, -1):
        rows += [
            ("C", sign * (end + 1.47), 0),
            ("H", sign * (end + 2.01), sign * -0.94),
            ("N", sign * (end + 2.11), sign * 1.11),
            ("X", sign * (end + 2.81), sign * 1.13),
        ]
    return rows


@pytest.fixture(scope="module")
def flat_block(tmp_path_factory):
    """Return a function that makes a block from atoms in a plane."""
    folder = tmp_path_factory.mktemp("blocks")

    def make(name, rows):
        lines = [f"{symbol} {x:.5f} {y:.5f} 0" for symbol, x, y in rows]
        path = folder / f"{name}.xyz"
        path.write_text("\n".join([str(len(rows)), name, *lines, ""]))
        return pm.BuildingBlock(path)

    return make


def build(net, node, linker):
    """Build a framework from one kind of node and linker."""
    return pm.Builder().build_by_type(net, {0: node}, {(0, 0): linker})


# --- Layers ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("node", "stacking", "spacing", "cell", "n_atoms"),
    [
        # COF-1 and COF-5, 10.1126/science.1120411. The usual bond lengths make
        # COF-1 almost 5% smaller than the published cell.
        (BOROXINE, "staggered", 3.35, (15.653, 6.701), 84),
        (TRIPHENYLENE, "eclipsed", 3.46, (29.701, 3.460), 96),
        (TRIPHENYLENE, "serrated", 3.46, (29.701, 6.920), 192),
    ],
    ids=["COF-1", "COF-5", "COF-5-slipped"],
)
def test_layers_of_a_covalent_organic_framework(
    flat_block, database, node, stacking, spacing, cell, n_atoms
):
    net = layer_net("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0))
    layer = build(net, flat_block("node", node), database.get_bb("E14"))
    stacked = pm.stack_layers(layer, stacking, spacing=spacing)
    assert_packed(layer, stacked)
    assert len(stacked.atoms) == n_atoms
    a, b, c, *angles = stacked.atoms.cell.cellpar()
    assert [a, b] == pytest.approx([cell[0]] * 2, rel=0.05)
    assert c == pytest.approx(cell[1], abs=0.01)
    assert angles == pytest.approx([90, 90, 120], abs=0.01)
    assert stacked.info["packing"]["room"] > 0.9
    if stacking == "staggered":
        np.testing.assert_allclose(
            stacked.info["packing"]["offsets"][0], [1 / 3, 2 / 3], atol=0.01
        )


def test_a_layer_that_is_not_flat(database):
    """Triphenylphosphine makes layers almost 7 angstrom thick."""
    net = layer_net("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0))
    layer = build(net, database.get_bb("N163"), database.get_bb("E14"))
    assert np.ptp(layer.atoms.positions[:, 2]) > 4
    for stacking in ("eclipsed", "inclined", "serrated", "staggered", "abc"):
        stacked = pm.stack_layers(layer, stacking)
        assert_packed(layer, stacked)
        assert stacked.info["packing"]["room"] >= CLASH_FRACTION


def test_a_double_layer_stays_in_one_piece(database):
    cell = (90.0, "P4/mmm")
    net = layer_net("bilayer", cell, 1.0, 5, (0.0, 0.0, 0.05))
    layer = build(net, database.get_bb("N482"), database.get_bb("E14"))
    stacked = pm.stack_layers(layer, "staggered")
    assert_packed(layer, stacked)
    assert [piece.periodicity for piece in pieces(stacked)] == [2, 2]


# --- Nets --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("linker", "cell", "most"),
    [
        # MOF-5 grows alone and with two nets, 10.1021/ic200054b.
        ("E14", 25.82, 2),
        # IRMOF-10, 10.1039/d4cc03138e. Two nets are usual for this linker.
        ("E34", 34.397, 3),
    ],
    ids=["MOF-5", "IRMOF-10"],
)
def test_cubic_nets_of_zinc_carboxylates(database, linker, cell, most):
    net = database.get_topo("pcu") * 2
    single = build(net, database.get_bb("N16"), database.get_bb(linker))
    assert single.atoms.cell.lengths() == pytest.approx([cell] * 3, rel=0.01)
    packed = pm.interpenetrate(single, 2)
    assert_packed(single, packed)
    # The corner of one net lies in the middle of a pore of the other.
    np.testing.assert_allclose(
        packed.info["packing"]["shifts"], [[0.25] * 3], atol=1e-6
    )
    assert pm.max_interpenetration(single)[:2] == (most, False)
    with pytest.raises(ValueError, match=f"that fits is {most}"):
        pm.interpenetrate(single, most + 1)


@pytest.mark.parametrize(
    ("n_rings", "n_nets", "a"),
    [
        # COF-300 with five nets, 10.1021/ja8096256, a = 28.127.
        (1, 5, 28.127),
        # COF-320 with nine nets, 10.1021/ja409033p, a = 30.17. The real nets
        # are drawn out along c, which makes a smaller than here.
        (2, 9, None),
    ],
    ids=["COF-300", "COF-320"],
)
def test_diamond_nets_of_imine_frameworks(
    flat_block, database, n_rings, n_nets, a
):
    linker = flat_block("imine", imine_linker(n_rings))
    single = build(database.get_topo("dia"), database.get_bb("N600"), linker)
    packed = pm.interpenetrate(single, n_nets)
    assert_packed(single, packed)
    assert packed.info["packing"]["room"] > 0.8
    assert [net.periodicity for net in nets(packed)] == [3] * n_nets
    lengths = np.sort(single.atoms.cell.lengths())
    if a is not None:
        # This cell holds two of those in the paper, along the diagonals.
        assert lengths[:2] / 2**0.5 == pytest.approx([a, a], rel=0.01)
        assert single.info["settled_symmetry"] == "I41/a"


def one_net(path):
    """Take one net out of a crystal, with the atoms of the crystal.

    Returns
    -------
    framework : Framework
    crystal : ase.Atoms
        All nets.
    n_nets : int
    """
    crystal = ase.io.read(path)
    i, j, images = ase.neighborlist.neighbor_list(
        "ijS", crystal, 1.2 * covalent_radii[crystal.numbers]
    )
    images = images.astype(int)
    once = [
        (a, *s) < (b, *(-x for x in s))
        for a, b, s in zip(i.tolist(), j.tolist(), images.tolist(), strict=True)
    ]
    graph = PeriodicGraph(
        len(crystal), np.column_stack([i, j])[once], images[once]
    )
    found = [piece for piece in components(graph) if piece.periodicity == 3]
    net = found[0]
    lattice = net.lattice * round(np.sign(np.linalg.det(net.lattice)))
    ends = net.graph.ends
    across = net.cells[ends[:, 0]] + net.graph.images - net.cells[ends[:, 1]]
    fractional = crystal.get_scaled_positions(wrap=False)[net.vertices]
    atoms = ase.Atoms(
        crystal.numbers[net.vertices],
        positions=(fractional + net.cells) @ crystal.cell.array,
        cell=lattice @ crystal.cell.array,
        pbc=True,
    )
    framework = Framework(
        atoms,
        ends,
        ["S"] * len(ends),
        {},
        bond_images=np.rint(across @ np.linalg.inv(lattice)).astype(int),
    )
    return framework, crystal, sum(piece.copies for piece in found)


@pytest.mark.parametrize(
    ("name", "n_nets"), [("Cd-CN2", 2), ("COF-300", 7), ("COF-320", 9)]
)
def test_one_net_of_a_crystal_gives_the_crystal_back(name, n_nets):
    """The other nets come to lie where the experiment has them."""
    single, crystal, found = one_net(CRYSTALS / f"{name}.cif")
    assert found == n_nets
    packed = pm.interpenetrate(single, n_nets)
    assert room(packed) == pytest.approx(
        packed.info["packing"]["room"], abs=1e-6
    )
    cell = crystal.cell.array
    images = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 3)
    crystal.wrap()
    everywhere = (crystal.positions + (images @ cell)[:, None]).reshape(-1, 3)
    folded = packed.atoms.positions
    folded = folded - np.floor(folded @ np.linalg.inv(cell)) @ cell
    distances, _ = cKDTree(everywhere).query(folded)
    assert distances.max() < 0.01


def test_copy_numbers_pick_out_the_whole_crystal():
    """The Cd atoms of both copies precede the cyanides in a rebuild."""
    path = CRYSTALS / "Cd-CN2.cif"
    crystal = ase.io.read(path)
    sites = cKDTree(crystal.get_scaled_positions(), boxsize=1.0)
    shift = np.array([0.2, 0.34, 0.12])
    packed = pm.interpenetrate(pm.decompose(path).build(), 2, shift=shift)
    copies = packed.info["packing"]["copy_of_atom"]
    for k in range(2):
        atoms = packed.atoms[copies == k]
        distances, indices = sites.query(
            atoms.get_scaled_positions() - k * shift
        )
        assert distances.max() < 1e-6
        np.testing.assert_array_equal(np.sort(indices), np.arange(len(crystal)))
        np.testing.assert_array_equal(atoms.numbers, crystal.numbers[indices])


def test_mof_5_without_a_net_has_room_for_two():
    """Neighboring nodes are mirror images, so half a cell has to be tried."""
    single, _, found = one_net(CRYSTALS / "MOF-5.cif")
    assert found == 1
    assert pm.max_interpenetration(single)[:2] == (2, False)


def test_a_tight_second_net_can_be_told_from_a_loose_one():
    """The nets of crystals are at their van der Waals distance.

    HKUST-1 has a single one, and a second one would press its rings against
    those of the first. Still, a limit cannot forbid it: nine rigid nets of
    COF-320, which are known, are as tight.
    """
    rooms = {}
    for name in ("HKUST-1", "MOF-5", "COF-320"):
        single, _, n_nets = one_net(CRYSTALS / f"{name}.cif")
        most = pm.max_interpenetration(single)
        assert most.copies >= n_nets
        rooms[name] = most.room
    assert rooms["HKUST-1"] < 0.9 < rooms["COF-320"] < rooms["MOF-5"]


def test_a_net_that_its_blocks_have_bent_still_repeats(database):
    """Naphthalene pulls the corners of the cubic net 0.7 angstrom aside.

    The second net goes into the middle of the pores all the same, as in IRMOF-9
    and the other cubic zinc carboxylates with two nets.
    """
    single = build(
        database.get_topo("pcu"), database.get_bb("N16"), database.get_bb("E11")
    )
    assert pm.max_interpenetration(single)[:2] == (2, False)
    packed = pm.interpenetrate(single, 2)
    assert_packed(single, packed)
    np.testing.assert_allclose(
        np.abs(packed.info["packing"]["shifts"]), [[0.25] * 3], atol=1e-6
    )


def test_inverted_copies_are_tried_where_no_other_has_room(database):
    """Lonsdaleite has mirror planes across c, where diamond is staggered.

    No translation leads from the nodes of one net into the pores between them.
    """
    single = build(
        database.get_topo("lon"),
        database.get_bb("N600"),
        database.get_bb("E14"),
    )
    with pytest.raises(ValueError, match=r"is 2, with .* \(inverted=True\)"):
        pm.interpenetrate(single, 2)
    copies, inverted, space = pm.max_interpenetration(single)
    assert (copies, inverted) == (2, True)
    packed = pm.interpenetrate(single, copies, inverted=inverted)
    assert_packed(single, packed)
    assert room(packed) == pytest.approx(space)
    assert space > 1
    assert pm.max_interpenetration(single, limit=1).copies == 1


def test_nets_that_interpenetrate_take_further_copies(tmp_path, monkeypatch):
    """Five nets of diamond in one cell, joined by thin rods."""
    monkeypatch.setenv("PORMAKE_CACHE_DIR", str(CRYSTALS.parent / "rcsr"))
    corner = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    ends = "".join("X {} {} {}\n".format(*p) for p in corner * 0.77 / 3**0.5)
    (tmp_path / "node.xyz").write_text(f"5\nnode\nC 0 0 0\n{ends}")
    places = 1.3 * (np.arange(12) - 5.5)
    rod = "".join(f"C {x:.3f} 0 0\n" for x in places)
    end = places[-1] + 0.75
    (tmp_path / "rod.xyz").write_text(
        f"14\nrod\n{rod}X {end:.3f} 0 0\nX {-end:.3f} 0 0\n"
    )
    five = build(
        pm.Database().get_topo("dia-c5"),
        pm.BuildingBlock(tmp_path / "node.xyz"),
        pm.BuildingBlock(tmp_path / "rod.xyz"),
    )
    assert [piece.copies for piece in pieces(five)] == [5]
    packed = pm.interpenetrate(five, 5)
    assert_packed(five, packed)
    assert [piece.copies for piece in pieces(packed)] == [5] * 5


@pytest.mark.parametrize("inverted", [False, True])
def test_frameworks_with_rods_keep_their_description(inverted, caplog):
    """MOF-74 has no room, so the copy goes where the user wants it."""
    net = layer_net("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0))
    rod, linker = map(load_periodic_block, ("Zn-MOF-74", "dobdc-ring"))
    blocks = [
        rod if i in net.node_indices else linker for i in range(net.n_slots)
    ]
    single = PeriodicBuilder().build(net, blocks)
    with pytest.raises(ValueError, match="no room for 2 copies"):
        pm.interpenetrate(single, 2)
    # A rod is one block, however far it goes on.
    same = pm.interpenetrate(single, 1).info["min_contact"]
    assert same == pytest.approx(single.info["min_contact"])
    packed = pm.interpenetrate(
        single, 2, shift=(0.5, 0.5, 0.1), inverted=inverted
    )
    assert "The copies overlap" in caplog.records[-1].getMessage()
    assert_packed(single, packed)
    old, new = single.info, packed.info
    assert len(new["junctions"]) == 2 * len(old["junctions"])
    slots = old["topology"].n_slots
    for junction in new["junctions"]:
        assert junction.node in new["topology"].node_indices
        assert junction.edge in new["topology"].edge_indices
        assert junction.node // slots == junction.edge // slots
    assert set(new["strains"]) == {
        slot + k * slots for slot in old["strains"] for k in (0, 1)
    }
    # One of the two rods is a mirror image. An inverted copy has the other.
    (mirrored,) = old["mirrored"]
    (other,) = set(old["topology"].node_indices.tolist()) - {mirrored}
    assert new["mirrored"] == (
        mirrored,
        slots + (other if inverted else mirrored),
    )
    assert new["min_contact"] == pytest.approx(new["packing"]["room"])
    # With three copies, reversing their order swaps the last two rods.
    if not inverted:
        three = pm.interpenetrate(single, 3, shift=(0.3, 0.3, 0.1))
        assert_packed(single, three)
