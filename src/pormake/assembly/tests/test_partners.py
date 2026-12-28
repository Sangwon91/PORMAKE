"""Building by type with bonds cut from a crystal."""

from collections import Counter

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.assembly.bond_partners import End, Point, points_of
from pormake.nets.net import NetDescription, NetNode

AXES = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])


@pytest.fixture
def cyanides():
    """A square layer of Fe-C-N-Cu bridges."""
    atoms = ase.Atoms(
        "FeCuC4N4",
        np.vstack(([0, 0, 0], [5.2, 0, 0], 2 * AXES, 3.16 * AXES)),
        cell=[[5.2, 5.2, 0], [-5.2, 5.2, 0], [0, 0, 15]],
        pbc=True,
    )
    return pm.decompose(atoms, convention="ligand")


def bonds(result):
    symbols = result.atoms.symbols
    return Counter(
        tuple(sorted((symbols[i], symbols[j]))) for i, j in result.bonds
    )


def reversed_block(bb):
    """Renumber atoms, including the connection points."""
    return pm.BuildingBlock.from_atoms(
        bb.atoms[::-1], bb.name, bb.n_atoms - 1 - bb.bonds
    )


def plain(bb):
    atoms = ase.Atoms(bb.atoms.symbols, bb.atoms.positions)
    return pm.BuildingBlock.from_atoms(atoms, bb.name, bb.bonds)


def test_the_linker_alone_remembers_both_metals(cyanides, tmp_path):
    choice = cyanides.net.blocks_on_crystal
    cyanides.write(tmp_path)
    old = pm.BuildingBlock(tmp_path / "linker1.xyz")
    linker = reversed_block(old.copy())
    path = tmp_path / "backwards.xyz"
    linker.write(path)
    result = pm.Builder().build_by_type(
        choice.topology,
        {i: plain(node) for i, node in choice.node_bbs.items()},
        {(0, 1): pm.BuildingBlock(path)},
    )
    assert bonds(result)["C", "Fe"] == bonds(result)["Cu", "N"] == 4


@pytest.mark.parametrize("metals", [None, ("Ni", "Zn")])
def test_exchange_keeps_the_donor_even_with_new_metals(cyanides, metals):
    choice = cyanides.net.blocks_on_crystal
    old = choice.edge_bbs[0, 1]
    if metals is None:
        linker = plain(reversed_block(old))
    else:
        atoms = ase.Atoms(
            [metals[0], "N", "C", metals[1]],
            [[x, 0, 0] for x in (0, 2, 3.16, 5.2)],
        )
        _, linker, _ = pm.cut_blocks(atoms, [(0, 1), (2, 3)])
    result = pm.Builder().build_by_type(
        choice.topology, choice.node_bbs, {(0, 1): linker}
    )
    assert bonds(result)["Cu", "N"] == 4
    if metals is None:
        assert not pm.find_doubts(result)


def test_a_given_order_wins_and_the_change_is_reported(cyanides, caplog):
    choice = cyanides.net.blocks_on_crystal
    edge = int(choice.topology.edge_indices[0])
    builder = pm.Builder()
    blocks = builder.make_bbs_by_type(
        choice.topology, choice.node_bbs, choice.edge_bbs
    )
    first, *_ = choice.topology.get_edge_ends(edge)
    order = [1, 0] if first == 0 else [0, 1]
    result = builder.build(choice.topology, blocks, permutations={edge: order})
    np.testing.assert_array_equal(result.info["permutations"][edge], order)
    assert bonds(result)["C", "Cu"] == 1
    [change] = [s for s in pm.find_doubts(result) if "parts.build()" in s]
    assert all(s in change for s in ("1", "Cu", "N", "C", "Fe", "bond"))
    assert change in caplog.text


def test_node_points_with_different_donors():
    """Each N had a C neighbor and each O had a B neighbor."""
    atoms = ase.Atoms(
        "ZnNONOCBCB",
        np.vstack(([0, 0, 0], 2 * AXES, 3.4 * AXES)),
    )
    node, *_ = pm.cut_blocks(atoms, [(i, i + 4) for i in range(1, 5)])
    net = pm.Topology.from_net(
        NetDescription(
            "square",
            "P4/mmm",
            (1, 1, 10, 90, 90, 90),
            (NetNode("V", 4, (0, 0, 0)),),
            (),
            periodicity=2,
        )
    )
    for symbols in ("BC", "CB"):
        linkers = [
            pm.BuildingBlock.from_atoms(
                ase.Atoms(
                    [s, "X", "X"], [[0, 0, 0], [-0.7, 0, 0], [0.7, 0, 0]]
                ),
                s,
                [(0, 1), (0, 2)],
            )
            for s in symbols
        ]
        result = pm.Builder().build(net, [node, *linkers], settle=False)
        assert bonds(result)["C", "N"] == bonds(result)["B", "O"] == 2


def test_two_kinds_of_nitrogen(cyanides):
    """One N is bonded to C in the linker, the other to N."""
    choice = cyanides.net.blocks_on_crystal
    nodes = {}
    for i, metal, around in [(0, "Fe", "C"), (1, "Cu", "N")]:
        atoms = ase.Atoms(
            metal + "N4" + around + "4",
            np.vstack(([0, 0, 0], 2 * AXES, 3.35 * AXES)),
        )
        nodes[i], *_ = pm.cut_blocks(atoms, [(0, j) for j in range(1, 5)])
    linker = pm.BuildingBlock.from_atoms(
        ase.Atoms("NNCNXX", [[x, 0, 0] for x in (0, 1.3, 2.6, 3.9, -1, 4.9)]),
        "two_kinds",
        [(0, 1), (1, 2), (2, 3), (0, 4), (3, 5)],
    )
    result = pm.Builder().build_by_type(
        choice.topology, nodes, {(0, 1): linker}
    )
    for order in result.info["permutations"][2:]:
        np.testing.assert_array_equal(order, [1, 0])
    assert not any("parts.build()" in s for s in pm.find_doubts(result))


def test_two_bonds_at_one_point(tmp_path):
    """The shorter pair would exchange a nitrogen and an oxygen."""
    from pormake.assembly.several_bonds import join

    path = tmp_path / "metals.xyz"
    path.write_text(
        "3\npormake=joint-bonds pormake_partners=Fe-N,Cu-O\n"
        "Fe 0 0 0\nCu 1 0 0\nX 0.5 1 0\n0 2 S\n1 2 S\n"
    )
    metals = pm.BuildingBlock(path)
    donors = pm.BuildingBlock.from_atoms(
        ase.Atoms("ONX", [[0, 2, 0], [1, 2, 0], [0.5, 1, 0]]),
        "donors",
        [(0, 2), (1, 2)],
        joint_bonds=True,
    )
    assert join(metals, 0, donors, 0, np.zeros(3)) == [(0, 1), (1, 0)]


def test_equivalent_holders_keep_their_own_partners(tmp_path):
    """Two Cu atoms at the same X were bonded to different donors."""
    from pormake.assembly.several_bonds import join

    path = tmp_path / "metals.xyz"
    path.write_text(
        "3\npormake=joint-bonds pormake_partners=Cu-N,Cu-O\n"
        "Cu 0 0 0\nCu 1 0 0\nX 0.5 1 0\n0 2 S\n1 2 S\n"
    )
    block = pm.BuildingBlock(path)
    turned = pm.BuildingBlock.from_atoms(
        block.atoms[::-1], block.name, 2 - block.bonds, joint_bonds=True
    )
    turned.write(path)
    donors = pm.BuildingBlock.from_atoms(
        ase.Atoms("ONX", [[0, 2, 0], [1, 2, 0], [0.5, 1, 0]]),
        "donors",
        [(0, 2), (1, 2)],
        joint_bonds=True,
    )
    assert join(pm.BuildingBlock(path), 0, donors, 0, np.zeros(3)) == [
        (1, 0),
        (2, 1),
    ]


def test_a_point_with_other_bonds_forgets_its_partners(tmp_path):
    """Two atoms shared a point. Someone replaced them by a single one."""
    path = tmp_path / "metals.xyz"
    path.write_text(
        "3\npormake=joint-bonds pormake_partners=Fe-N,Cu-O\n"
        "Fe 0 0 0\nCu 1 0 0\nX 0.5 1 0\n0 2 S\n1 2 S\n"
    )
    pair = pm.BuildingBlock(path)
    [point] = points_of(pair)
    assert [end.partner for end in point.ends] == ["N", "O"]
    single = pm.BuildingBlock.from_atoms(pair.atoms[1:], "single", [(0, 1)])
    assert points_of(single) == [Point((End("Cu"),), (1,))]


def test_each_metal_can_bond_to_an_oxygen_only_once(tmp_path):
    """Nearest pairing doubles Fe-O. A valid pairing can keep both Cu-N."""
    from pormake.assembly.several_bonds import join

    path = tmp_path / "metals.xyz"
    path.write_text(
        "4\npormake=joint-bonds pormake_partners=Fe-O,Fe-O,Cu-N,Cu-N,Zn-O\n"
        "Fe 0 0 0\nCu 1 0 0\nZn 2 0 0\nX 1 1 0\n"
        "0 3 S\n0 3 S\n1 3 S\n1 3 S\n2 3 S\n"
    )
    donors = pm.BuildingBlock.from_atoms(
        ase.Atoms(
            "ONNOX", [[0, 2, 0], [1, 2, 0], [2, 2, 0], [3, 2, 0], [1, 1, 0]]
        ),
        "donors",
        [(0, 4), (0, 4), (1, 4), (2, 4), (3, 4)],
        joint_bonds=True,
    )
    pairs = join(pm.BuildingBlock(path), 0, donors, 0, np.zeros(3))
    assert set(pairs) == {(0, 0), (0, 3), (1, 1), (1, 2), (2, 0)}


def test_a_node_with_many_arms_needs_more_than_the_nearest_fit():
    """Two arms of a cube must exchange neighbors to keep their donors."""
    from itertools import product

    from pormake.assembly.fits import good_fits

    directions = np.array(list(product((-1.0, 1.0), repeat=3))) / np.sqrt(3)
    wanted = np.array([1, 0, 2, 3, 4, 5, 6, 7])
    fits = good_fits(
        directions,
        directions,
        widths=np.arange(8),
        changes=1 - np.eye(8)[wanted],
    )
    assert any(np.array_equal(fit.permutation, wanted) for fit in fits)
