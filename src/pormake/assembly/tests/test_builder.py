"""Parts of the builder that can be checked without building anything."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from pormake.assembly.build_input import share_equal_blocks
from pormake.assembly.draft import find_best
from pormake.blocks.building_block import BuildingBlock
from pormake.blocks.periodic_index import load_periodic_block
from pormake.blocks.single_atoms import single_atom
from pormake.nets.net import NetDescription, NetNode
from pormake.nets.subgroups import to_p1
from pormake.nets.topology import Topology


@pytest.fixture(scope="module")
def two_edge_classes(database):
    """A net whose nodes are all alike but whose edges are not."""
    topology = database.get_topo("bnn")
    classes = np.unique(topology.node_types[topology.edge_indices])
    assert classes.tolist() == [-2, -1]
    assert topology.unique_edge_types.tolist() == [[0, 0]]
    return topology


def names_by_class(topology, bbs):
    """Return the linkers used for every symmetry class of edges."""
    names = {}
    for i in topology.edge_indices:
        name = None if bbs[i] is None else bbs[i].name
        names.setdefault(int(topology.node_types[i]), set()).add(name)
    return names


def missing_types(caplog):
    """Return what was said about edges that nobody chose a linker for."""
    said = "No edge building block", "bonded to each other"
    return [m for m in caplog.messages if any(part in m for part in said)]


def make(builder, database, topology, edge_bbs):
    return builder.make_bbs_by_type(
        topology, {0: database.get_bb("N133")}, edge_bbs
    )


def test_edge_class_takes_priority_over_the_node_type_pair(
    builder, database, two_edge_classes
):
    e14, e41 = database.get_bb("E14"), database.get_bb("E41")
    bbs = make(builder, database, two_edge_classes, {(0, 0): e14, -2: e41})
    assert names_by_class(two_edge_classes, bbs) == {-1: {"E14"}, -2: {"E41"}}


def test_none_for_an_edge_class_leaves_its_edges_empty(
    builder, database, two_edge_classes
):
    e14 = database.get_bb("E14")
    bbs = make(builder, database, two_edge_classes, {(0, 0): e14, -1: None})
    assert names_by_class(two_edge_classes, bbs) == {-1: {None}, -2: {"E14"}}


def test_pair_covered_by_its_classes_is_not_reported(
    builder, database, two_edge_classes, caplog
):
    e14 = database.get_bb("E14")
    with caplog.at_level(logging.INFO):
        make(builder, database, two_edge_classes, {-1: e14, -2: None})
    assert missing_types(caplog) == []


@pytest.mark.parametrize("with_class", [False, True])
def test_pair_left_open_is_reported_once(
    builder, database, two_edge_classes, caplog, with_class
):
    edge_bbs = {-1: database.get_bb("E14")} if with_class else None
    with caplog.at_level(logging.INFO):
        bbs = make(builder, database, two_edge_classes, edge_bbs)
    (message,) = missing_types(caplog)
    assert "(0, 0)" in message
    assert names_by_class(two_edge_classes, bbs)[-2] == {None}


def test_every_slot_gets_its_own_copy(builder, database, two_edge_classes):
    e14 = database.get_bb("E14")
    bbs = make(builder, database, two_edge_classes, {-1: e14})
    used = [bb for bb in bbs if bb is not None]
    assert len({id(bb) for bb in used}) == len(used)
    assert all(bb is not e14 for bb in used)


@pytest.fixture(scope="module")
def tbo(database):
    """A net with two node types and only one kind of edge, (0, 1)."""
    return database.get_topo("tbo")


def linkers(builder, database, topology, edge_bbs):
    """Return the names of the linkers that the edges receive."""
    nodes = {0: database.get_bb("N10"), 1: database.get_bb("N409")}
    bbs = builder.make_bbs_by_type(topology, nodes, edge_bbs)
    return {bbs[i] and bbs[i].name for i in topology.edge_indices}


def test_order_of_the_node_types_in_an_edge_type_is_free(
    builder, database, tbo
):
    e14 = database.get_bb("E14")
    assert linkers(builder, database, tbo, {(1, 0): e14}) == {"E14"}
    assert linkers(builder, database, tbo, {(1, 0): None}) == {None}


def test_edge_type_given_twice_must_agree(builder, database, tbo):
    e14, e41 = database.get_bb("E14"), database.get_bb("E41")
    same = {(1, 0): e14, (0, 1): e14}
    assert linkers(builder, database, tbo, same) == {"E14"}
    with pytest.raises(ValueError, match="two orders"):
        linkers(builder, database, tbo, {(1, 0): e14, (0, 1): e41})


@pytest.mark.parametrize("key", [0, "01", (0,), (0, 1, 1), (0, "1"), 0.5])
def test_malformed_edge_type_is_an_error(builder, database, tbo, key):
    with pytest.raises(ValueError, match="edge_bbs"):
        linkers(builder, database, tbo, {key: database.get_bb("E14")})


@pytest.mark.parametrize("key", [(0, 0), (1, 1), (2, 3), -7])
def test_linker_without_an_edge_is_an_error_if_edges_stay_empty(
    builder, database, tbo, key
):
    """It is almost certainly meant for the edges that have none."""
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        linkers(builder, database, tbo, {key: database.get_bb("E14")})


def test_an_edge_type_may_be_covered_by_its_classes(builder, database):
    """The linker for (1, 1) is not used, but it is no mistake either."""
    net = to_p1(database.get_topo("pcu") * (2, 1, 1))
    e14, e41 = database.get_bb("E14"), database.get_bb("E41")
    slots = [i for i in net.edge_indices if set(net.edge_types[i]) == {1}]
    classes = {int(net.node_types[i]): e41 for i in slots}
    nodes = dict.fromkeys((0, 1), database.get_bb("N16"))
    bbs = builder.make_bbs_by_type(net, nodes, {(1, 1): e14, **classes})
    names = {i: bbs[i].name for i in net.edge_indices if bbs[i]}
    assert names == dict.fromkeys(slots, "E41")
    with pytest.raises(ValueError, match=r"for edges of type \[\(2, 3\)\]"):
        builder.make_bbs_by_type(net, nodes, {(1, 1): e14, (2, 3): e14})


def test_linkers_may_be_shared_between_nets(builder, database, tbo):
    """Entries for other nets do no harm once every edge has its own."""
    e14, e41 = database.get_bb("E14"), database.get_bb("E41")
    shared = {(0, 0): e41, (1, 1): e41, -7: e41}
    assert linkers(builder, database, tbo, shared | {(0, 1): e14}) == {"E14"}
    assert linkers(builder, database, tbo, shared | {(0, 1): None}) == {None}
    # An entry that asks for nothing cannot be a mistake.
    assert linkers(builder, database, tbo, {(0, 0): None}) == {None}


def blocks_for(builder, database, net, names, linker=None):
    topology = database.get_topo(net)
    nodes = {t: database.get_bb(name) for t, name in enumerate(names)}
    bbs = builder.make_bbs_by_type(topology, nodes)
    for i in topology.edge_indices:
        bbs[i] = linker and database.get_bb(linker)
    return topology, bbs


@pytest.mark.parametrize(
    ("node", "count"), [("N10", 3), ("N409", 4), ("N337", 8), ("N107", 12)]
)
def test_node_block_must_have_one_connection_point_per_neighbor(
    builder, database, node, count
):
    assert database.get_bb(node).n_connection_points == count
    topology, bbs = blocks_for(builder, database, "pcu", [node])
    with pytest.raises(
        ValueError, match=rf"{node} has {count} .* slot 0 .* 6 neighbors"
    ):
        builder.build(topology, bbs)


def test_linker_must_have_two_connection_points(builder, database):
    topology, bbs = blocks_for(builder, database, "pcu", ["N16"], "N10")
    with pytest.raises(ValueError, match=r"N10 has 3 .* 2 neighbors"):
        builder.build(topology, bbs)


def test_a_node_with_one_neighbor_is_refused(builder, database, tmp_path):
    """Nothing turns its block. NumPy said that something did not converge."""
    path = tmp_path / "capped.cgd"
    path.write_text(
        "CRYSTAL\nNAME capped\nGROUP P4mm\nCELL 1 1 3 90 90 90\n"
        "NODE 1 5 0 0 0\nNODE 2 1 0 0 0.3333\nEDGE 1 1 0 0\nEDGE 1 2\nEND\n"
    )
    atoms = Atoms(
        "XCH3", [[0, 0, 0], [0.8, 0, 0], [1, 1, 0], [1, 0, 1], [1, 0, -1]]
    )
    blocks = {
        0: single_atom("Zn", "square_pyramidal"),
        1: BuildingBlock.from_atoms(atoms, "methyl"),
    }
    with pytest.raises(ValueError, match=r"only one neighbor.*block of its"):
        builder.build_by_type(Topology(path), blocks)


def test_a_linker_without_a_length_is_refused(builder, database):
    """Both of its connection points are at the same place."""
    atoms = Atoms("CX2", [(0, 0, 0), (1, 0, 0), (1, 0, 0)])
    linker = BuildingBlock.from_atoms(atoms, "short")
    with pytest.raises(ValueError, match=r"short cannot be used: .*center"):
        builder.build_by_type(
            database.get_topo("pcu"),
            {0: single_atom("Zn", "octahedral")},
            {(0, 0): linker},
        )


def test_every_node_needs_a_block(builder, database):
    topology, bbs = blocks_for(builder, database, "pcu", ["N16"])
    with pytest.raises(ValueError, match="No building block for node slot 0"):
        builder.build(topology, [None] * len(bbs))
    with pytest.raises(ValueError, match=r"3 building blocks .* 4 slots"):
        builder.build(topology, bbs[:3])


@pytest.mark.parametrize(
    "permutation", [[0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 4], [1, 2, 3, 4, 5, 6]]
)
def test_given_permutation_must_be_one(builder, database, permutation):
    topology, bbs = blocks_for(builder, database, "pcu", ["N16"])
    with pytest.raises(
        ValueError, match=r"slot 0 .* each of the numbers 0 to 5"
    ):
        builder.build(topology, bbs, permutations={0: permutation})


@pytest.mark.parametrize(
    ("strains", "rmsds", "best"),
    [
        ((3, 1, 2), (0.0, 0.2, 0.0), 1),
        # Equal strains, so the nodes decide, and among equal nodes the order.
        ((1.01, 1.0, 1.0), (0.1, 0.2, 0.1), 0),
        ((1.0, 1.01, 2.0), (0.1, 0.05, 0.0), 1),
        ((1.0, 1.0), (0.1, 0.1 - 1e-6), 0),
        # The worst node counts and not the average.
        ((1.0, 1.0), ((0.2, 0.0), (0.12, 0.12)), 1),
        # Collapsed cells lose, unless there is nothing else.
        ((np.inf, 5.0), (0.0, 0.3), 1),
        ((np.inf, np.inf), (0.2, 0.1), 0),
    ],
)
def test_best_of_several_structures(strains, rmsds, best):
    drafts = {
        n: SimpleNamespace(strain=strain, rmsds=np.array(rmsd), relax_obj=0.1)
        for n, (strain, rmsd) in enumerate(zip(strains, rmsds, strict=True))
    }
    assert find_best(drafts) == best


def test_misfit_of_the_net_counts_like_that_of_the_nodes():
    drafts = {
        n: SimpleNamespace(strain=1.0, rmsds=np.array([rmsd]), relax_obj=misfit)
        for n, (rmsd, misfit) in enumerate([(0.10, 0.09), (0.12, 0.05)])
    }
    assert find_best(drafts) == 1


def test_equal_blocks_are_shared(database):
    """Copies have to be recognized, names alone do not make blocks equal."""
    one, other = database.get_bb("N16"), database.get_bb("N105")
    other.name = one.name
    bbs = [one, other, None, one.copy(), other.copy()]
    assert share_equal_blocks(bbs) == [one, other, None, one, other]


def test_a_linker_may_be_a_node_as_well(builder, database):
    """It is one where a net has nodes with two neighbors."""
    topology = Topology.from_net(
        NetDescription(
            name="pcu with nodes on its edges",
            space_group="Pm-3m",
            cell=(2.0, 2.0, 2.0, 90.0, 90.0, 90.0),
            nodes=(
                NetNode("V1", 6, (0.0, 0.0, 0.0)),
                NetNode("V2", 2, (0.5, 0.0, 0.0)),
            ),
            edges=(),
        )
    )
    node, linker = database.get_bb("N16"), database.get_bb("E1")
    framework = builder.build_by_type(
        topology, {0: node, 1: linker}, {(0, 1): linker}
    )
    assert framework.info["max_joint_length"] < 2


def test_a_node_type_without_a_block_is_named(builder, database):
    with pytest.raises(ValueError, match=r"types \[0, 1\].*block for \[1\]"):
        builder.build_by_type(
            database.get_topo("tbo"), {0: database.get_bb("N10")}
        )


def test_a_rod_belongs_to_the_other_builder(builder, database):
    """The numbers of connection points would be a misleading reason."""
    pcu = database.get_topo("pcu")
    with pytest.raises(ValueError, match="use PeriodicBuilder"):
        builder.build_by_type(pcu, {0: load_periodic_block("Zn-MOF-74")})


class TestWhatIsMostLikelyAMistake:
    """A structure comes out, but hardly the one that was meant."""

    @pytest.fixture(autouse=True)
    def only_warnings(self, caplog):
        """Look at what is shown after ``disable_print()``, too."""
        caplog.set_level(logging.WARNING, logger="pormake")

    def test_nodes_of_one_type_without_linkers(self, builder, database, caplog):
        pcu, block = database.get_topo("pcu"), database.get_bb("N16")
        builder.build_by_type(pcu, {0: block})
        assert "edge_bbs={(0, 0): None}" in caplog.text
        caplog.clear()
        builder.build_by_type(pcu, {0: block}, {(0, 0): None})
        # The slots can still be filled one by one.
        builder.make_bbs_by_type(pcu, {0: block})
        # HKUST-1 has no linkers besides its nodes.
        blocks = {0: database.get_bb("N10"), 1: database.get_bb("N409")}
        builder.build_by_type(database.get_topo("tbo"), blocks)
        assert not caplog.messages

    def test_a_node_of_another_shape(self, builder, database, caplog):
        """The example of the README: a prism where an octahedron belongs."""
        prism, benzene = database.get_bb("N198"), database.get_bb("E14")
        for name, is_poor in [("pcu", True), ("acs", False)]:
            caplog.clear()
            builder.build_by_type(
                database.get_topo(name), {0: prism}, {(0, 0): benzene}
            )
            expected = f"N198 fits the nodes of type 0 of {name} poorly"
            assert (expected in caplog.text) == is_poor

    def test_a_wrong_permutation_does_not_blame_the_block(
        self, builder, database, caplog
    ):
        pcu, block = database.get_topo("pcu"), database.get_bb("N16")
        blocks = {0: block}, {(0, 0): database.get_bb("E14")}
        [slot] = pcu.node_indices
        built = builder.build_by_type(pcu, *blocks, max_enlarged_atoms=0)
        turned = np.roll(built.info["permutations"][slot], 1)
        assert not caplog.messages
        builder.build_by_type(pcu, *blocks, permutations={slot: turned})
        assert "permutations given for 1 nodes of pcu fit badly" in caplog.text
        assert "fits the nodes" not in caplog.text


def test_blocks_can_be_given_as_a_list(builder, database):
    """Types count from 0, so this has always worked."""
    tbo = database.get_topo("tbo")
    blocks = [database.get_bb("N10"), database.get_bb("N409")]
    assert None not in builder.make_bbs_by_type(tbo, blocks)[: tbo.n_nodes]
    with pytest.raises(ValueError, match=r"block for \[1\]"):
        builder.make_bbs_by_type(tbo, blocks[:1])


def test_permutations_can_be_taken_from_a_framework(builder, database):
    """A dictionary by slot and the list in the info mean the same."""
    topology = database.get_topo("pcu")
    blocks = {0: database.get_bb("N16")}, {(0, 0): database.get_bb("E14")}
    first = builder.build_by_type(topology, *blocks, max_enlarged_atoms=0)
    found = first.info["permutations"]
    for given in (found, dict(enumerate(found)), [], None):
        again = builder.build_by_type(
            topology, *blocks, permutations=given, max_enlarged_atoms=0
        )
        np.testing.assert_allclose(again.atoms.positions, first.atoms.positions)
    with pytest.raises(ValueError, match="3 permutations were given for the 4"):
        builder.build_by_type(topology, *blocks, permutations=found[:3])
