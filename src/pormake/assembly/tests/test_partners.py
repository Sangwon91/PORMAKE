"""Building by type with bonds cut from a crystal."""

from collections import Counter

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.assembly.bond_partners import End, Point, on_bonds, points_of
from pormake.assembly.partner_orders import _score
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


def square_net():
    return pm.Topology.from_net(
        NetDescription(
            "square",
            "P4/mmm",
            (1, 1, 10, 90, 90, 90),
            (NetNode("V", 4, (0, 0, 0)),),
            (),
            periodicity=2,
        )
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
        result = pm.Builder().build(
            square_net(), [node, *linkers], settle=False
        )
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


def test_a_cap_is_not_a_changed_partner(cyanides):
    choice = cyanides.net.blocks_on_crystal
    builder = pm.Builder()
    blocks = builder.make_bbs_by_type(
        choice.topology, choice.node_bbs, choice.edge_bbs
    )
    edge = choice.topology.edge_indices[0]
    blocks[edge] = pm.cap_ends(blocks[edge], cap="H")
    result = builder.build(choice.topology, blocks)
    assert not any("partners" in d for d in pm.find_doubts(result))


def test_bonds_listed_in_a_different_order(tmp_path):
    path = tmp_path / "metals.xyz"
    path.write_text(
        "3\npormake=joint-bonds pormake_partners=Fe-N,Cu-O\n"
        "Fe 0 0 0\nCu 1 0 0\nX 0.5 1 0\n1 2 S\n0 2 S\n"
    )
    [point] = points_of(pm.BuildingBlock(path))
    assert tuple(e.partner for e in point.ends) == ("N", "O")


def test_a_linker_cannot_turn_if_the_donor_would_change(cyanides):
    from pormake.assembly.partner_orders import directed, local_changes
    from pormake.assembly.task import make_task

    choice = cyanides.net.blocks_on_crystal
    net = choice.topology
    blocks = pm.Builder().make_bbs_by_type(
        net, choice.node_bbs, choice.edge_bbs
    )
    given = {int(i): np.arange(2) for i in net.edge_indices}
    given[next(iter(given))] = np.array([1, 0])
    task = make_task(net, blocks, given, {}, None)
    orders = [np.arange(bb.n_connection_points) for bb in blocks]
    assert directed(task, orders) == set(given)
    costs = local_changes(task)
    assert any(a.any() for a in costs.values())


def test_distance_roundoff_does_not_exchange_tied_atoms():
    from pormake.assembly.several_bonds import pair_atoms

    first = np.array([[0.0, 0, 0], [0.0000001, 0, 0]])
    second = np.array([[np.sqrt(1.0005), 0, 0], [-np.sqrt(1.0005), 0, 0]])
    for sign in (1, -1):
        assert pair_atoms(first, second * sign, np.zeros((2, 2))) == [
            (0, 0),
            (1, 1),
        ]


@pytest.mark.parametrize("periodic", [False, True])
def test_only_finite_blocks_offer_to_reassign_connections(periodic):
    from pormake.assembly.bond_partners import describe_changes

    [warning] = describe_changes(
        [(End("Cu", "N"), End("O"))], periodic=periodic
    )
    assert "1 Cu-O (formerly Cu-N)" in warning
    assert "parts.build()" in warning
    assert ("permutations" in warning) == (not periodic)


def test_the_copies_of_one_unit_had_different_partners(tmp_path):
    """One Ag had two C neighbors and the other had two N neighbors."""
    from pormake.assembly.bond_partners import describe_changes

    path = tmp_path / "silver.xyz"
    path.write_text(
        "3\npormake_partners=Ag-C~N/Ag-C~N\n"
        "Ag 0 0 0\nX 1 0 0\nX -1 0 0\n0 1 S\n0 2 S\n"
    )
    silver = pm.BuildingBlock(path)
    silver.write(path)

    def report(pairs):
        return describe_changes(
            (point.ends[0], End(neighbor))
            for i, symbols in enumerate(pairs)
            for point, neighbor in zip(
                points_of(silver, slot=i), symbols, strict=True
            )
        )

    assert not report(["NN", "CC"])
    [change] = report(["NC", "CN"])
    assert "1 Ag-C (formerly Ag-N)" in change
    assert "1 Ag-N (formerly Ag-C)" in change
    assert "different partners" in change


def test_repeated_atoms_break_ties_in_input_order():
    from pormake.assembly.several_bonds import _distinct_pairs

    assert _distinct_pairs([0, 0, 1], [0, 1, 2], np.zeros((3, 3))) == [
        (0, 0),
        (0, 1),
        (1, 2),
    ]


def test_first_possible_pattern_breaks_ties_in_the_bond_counts():
    from pormake.assembly.several_bonds import first_assignment

    # One of the two nodes must turn. A difference below the tolerance
    # cannot decide which, even when the first solution found turns it.
    assert first_assignment(
        [1e-8, 0.0, 0.0, 0.0], [2, 2], [[0, 2], [1, 3]], 1e-6
    ) == [0, 3]


def test_the_holders_must_allow_distinct_bonds():
    from pormake.assembly.arranging import _compatible

    assert _compatible((2, 1, 1), (2, 2))
    assert not _compatible((2, 1, 1), (1,))
    assert not _compatible((3, 3, 1), (3, 3, 1))
    assert _compatible((1, 1), (1,))


def test_turning_two_bonds_on_the_same_atom_keeps_its_neighbors(tmp_path):
    from pormake.assembly.bond_partners import describe_changes

    path = tmp_path / "metal.xyz"
    path.write_text(
        "3\npormake_partners=Mo-N/Mo-O\n"
        "Mo 0 0 0\nX 1 0 0\nX -1 0 0\n0 1 S\n0 2 S\n"
    )
    a, b = points_of(pm.BuildingBlock(path), slot=0)
    assert not describe_changes([(a.ends[0], End("O")), (b.ends[0], End("N"))])


def test_equivalent_ends_can_trade_their_partners():
    """Three copies of a symmetric linker each had one C and one N."""
    from pormake.assembly.bond_partners import describe_changes

    def report(right):
        return describe_changes(
            (End("C.C.C", copies[0], tuple(copies), (i, k)), End(symbol))
            for i, second in enumerate(right)
            for k, (copies, symbol) in enumerate(
                [("NCC", "N"), ("CNN", second)]
            )
        )

    assert not report("CCC")
    [change] = report("CCN")
    assert "1 C-N (formerly C-C)" in change


def test_equal_linkers_can_have_different_records(cyanides):
    choice = cyanides.net.blocks_on_crystal
    net = choice.topology
    marked = reversed_block(choice.edge_bbs[0, 1])
    blocks = pm.Builder().make_bbs_by_type(
        net, {i: plain(b) for i, b in choice.node_bbs.items()}, {(0, 1): marked}
    )
    blocks[net.edge_indices[0]] = plain(marked)
    result = pm.Builder().build(net, blocks)
    assert bonds(result)["C", "Fe"] >= 3
    assert bonds(result)["Cu", "N"] >= 3
    located = result.info["located_bbs"]
    for k, slot in enumerate(net.edge_indices):
        expected = points_of(plain(marked) if k == 0 else marked)
        assert points_of(located[slot]) == expected
    assert not any("partners" in s for s in pm.find_doubts(result))


def test_bonds_to_two_kinds_of_nitrogen(tmp_path):
    path = tmp_path / "nitrogens.xyz"
    path.write_text(
        "5\npormake=joint-bonds pormake_partners=N.C-Fe,N.O-Cu\n"
        "N 0 0 0\nN 1 0 0\nC 0 -1 0\nO 1 -1 0\nX 0.5 1 0\n"
        "0 2 S\n1 3 S\n1 4 S\n0 4 S\n"
    )
    [point] = points_of(pm.BuildingBlock(path))
    assert tuple(e.partner for e in point.ends) == ("Fe", "Cu")


@pytest.mark.parametrize("metals", [1, 2])
def test_another_number_of_bonds_is_reported(metals, tmp_path):
    """An oxygen cut from one iron atom meets two. Both are iron."""
    height = 1.2 * (metals - 1)
    rows = [f"Fe 0 0 {z}" for z in (height, -height)[:metals]]
    rows += [f"X {x} {y} 0" for x, y, _ in AXES]
    rows += [
        f"{i} {j} S"
        for i in range(metals)
        for j in range(metals, metals + len(AXES))
    ]
    texts = {
        "iron": f"{metals + 4}\npormake=joint-bonds\n" + "\n".join(rows),
        "peroxide": "4\npormake_partners=O.O-Fe/O.O-Fe\nO -0.7 0 0\nO 0.7 0 0\n"
        "X -1.7 0 0\nX 1.7 0 0\n0 1 S\n0 2 S\n1 3 S\n",
    }
    blocks = []
    for name, text in texts.items():
        (tmp_path / f"{name}.xyz").write_text(text)
        blocks.append(pm.BuildingBlock(tmp_path / f"{name}.xyz"))
    result = pm.Builder().build_by_type(
        square_net(), {0: blocks[0]}, {(0, 0): blocks[1]}
    )
    assert bonds(result)["Fe", "O"] == 4 * metals
    named = [d for d in pm.find_doubts(result) if "number of bonds" in d]
    assert len(named) == metals - 1
    assert all("4 Fe-O" in d for d in named)


@pytest.mark.parametrize(
    ("ends", "changes"),
    [
        ((), (1, 0, 0)),
        (("O.C",), (0, 0, 0)),
        (("O.S",), (0, 0, 1)),
        (("N.C",), (0, 1, 0)),
        (("O.C", "N.C"), (1, 1, 0)),
    ],
)
def test_partners_count_missing_bonds_before_elements_and_neighbors(
    ends, changes
):
    """A zinc atom expects oxygen bonded to carbon, on either side of a cut."""
    zinc = Point((End("Zn", "O.C"),), (1,))
    other = Point(tuple(End(s) for s in ends), (1,) * len(ends))
    assert _score(zinc, other) == _score(other, zinc) == changes


@pytest.mark.parametrize("neighbors", [("O", "N"), ("N", "O")])
def test_a_repeated_holder_matches_by_element_within_its_own_bonds(neighbors):
    """Two donors on one metal can trade order, never their metal."""
    ends = (End("Zn", "N"), End("Zn", "O"), End("Cu", "N"))
    point = Point(ends, (2, 1))
    found = on_bonds(point, [3, 3, 5], [5, 3, 3], ["O", *neighbors])
    assert found[0] == ends[2]
    assert tuple(end.partner for end in found[1:]) == neighbors
