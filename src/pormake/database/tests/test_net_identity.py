"""Tests for the names of nets and what belongs to them."""

import logging
import re

import ase.cell
import numpy as np
import pytest
from net_tools import DATA, disguised, rcsr_nets, skewed

import pormake
from pormake.database import net_identity
from pormake.database.edge_matching import match_edges
from pormake.database.equilibrium import SearchLimitError
from pormake.database.graph_isomorphism import isomorphisms
from pormake.database.net_identity import (
    Certainty,
    PeriodicGraph,
    components,
    file_key,
    fingerprint,
    graph_from_topology,
    identify,
    identify_as,
    topology_from_graph,
)
from pormake.database.net_search import RCSR_NAMES
from pormake.nets.periodic_graph import count_cosets, lattice_basis, walk

SUPERCELL = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 2]])
UNIT_CELL = np.eye(3, dtype=int)
EYE = UNIT_CELL.tolist()


@pytest.fixture(scope="module")
def bundled():
    return pormake.Database(download=False)


@pytest.fixture(scope="module")
def with_rcsr(tmp_path_factory):
    """Return a database whose RCSR has only the nets kept for tests."""
    cache = tmp_path_factory.mktemp("cache")
    for source in (DATA / "rcsr").glob("*.txt"):
        (cache / source.name).write_bytes(source.read_bytes())
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PORMAKE_CACHE_DIR", str(cache))
        database = pormake.Database()
        assert "ecz" in database.rcsr_topology_list
    return database


def crystal(topology, rng, repeats=(1, 1, 1)):
    """Return a net as if it came from a CIF file.

    Returns
    -------
    graph : PeriodicGraph
        A supercell of the net, with other numbers and other images.
    cell, positions : numpy.ndarray
        Its cell, turned in space and enlarged, and the places of its vertices.
    """
    topology = topology * repeats
    base = graph_from_topology(topology)
    places = topology.atoms.get_scaled_positions(wrap=False)
    order = rng.permutation(base.n_vertices)
    shifts = rng.integers(-1, 2, (base.n_vertices, 3))
    positions = np.empty((base.n_vertices, 3))
    positions[order] = places[topology.node_indices] + shifts
    starts, stops = base.ends.T
    graph = PeriodicGraph(
        base.n_vertices,
        order[base.ends],
        base.images + shifts[starts] - shifts[stops],
    )
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.linalg.det(turn)
    return graph, 7 * topology.atoms.cell.array @ turn, positions


def check(graph, topology, found):
    """Check that corresponding edges join corresponding vertices."""
    basis = np.linalg.pinv(found.periods)

    def multiples(cells):
        """Tell by which periods cells differ, or None."""
        steps = np.rint(cells @ basis).astype(int)
        return steps if (steps @ found.periods == cells).all() else None

    rows = [
        row
        for table in (found.by_vertex, found.by_node_slot)
        for row in zip(
            table.elements,
            table.cells,
            table.slots,
            table.slot_cells,
            strict=True,
        )
    ]

    def slot_of(vertex, cell):
        for element, own_cell, slot, slot_cell in rows:
            if element == vertex:
                steps = multiples(cell - own_cell)
                if steps is not None:
                    return slot, tuple(slot_cell + steps @ found.slot_periods)
        return None

    known = 0
    for table in (found.by_edge, found.by_edge_slot):
        for edge, cell, slot, slot_cell, flipped in zip(
            table.elements,
            table.cells,
            table.slots,
            table.slot_cells,
            table.flipped,
            strict=True,
        ):
            start, stop = graph.ends[edge]
            here = [
                slot_of(start, cell),
                slot_of(stop, cell + graph.images[edge]),
            ]
            first, second, image = topology.get_edge_ends(slot)
            there = [
                (first, tuple(slot_cell)),
                (second, tuple(slot_cell + image)),
            ]
            if flipped:
                there.reverse()
            for found_slot, expected in zip(here, there, strict=True):
                assert found_slot in (None, expected)
                known += found_slot is not None
    assert known > graph.n_edges

    assert found.by_vertex.elements.tolist() == [*range(graph.n_vertices)]
    assert found.by_edge.elements.tolist() == [*range(graph.n_edges)]
    assert (found.by_node_slot.slots == topology.node_indices).all()
    assert (found.by_edge_slot.slots == topology.edge_indices).all()


@pytest.mark.parametrize("given", ["pcu", None])
def test_what_is_no_graph_is_refused(bundled, given):
    """A net has to be made into a graph first, and the message says how."""
    wrong = given and bundled.get_topology(given)
    with pytest.raises(TypeError, match="graph_from_topology makes"):
        identify(wrong, bundled)
    with pytest.raises(TypeError, match="graph_from_topology makes"):
        identify_as(wrong, bundled.get_topology("pcu"))


@pytest.mark.parametrize("basis", [UNIT_CELL, SUPERCELL])
@pytest.mark.parametrize(
    "name",
    # From one to several kinds of vertices; colliding ones; a rod.
    ["pcu", "bcu", "tbo", "nia", "llw-z", "lcw_component_3"],
)
def test_a_net_is_found_in_any_cell(bundled, name, basis):
    topology = bundled.get_topology(name)
    graph = disguised(
        graph_from_topology(topology), np.random.default_rng(4), basis
    )
    for piece in components(graph):
        net = identify(piece.graph, bundled)
        assert name in net.names
        assert net.certainty is Certainty.PROVEN
        assert net.periodicity == (1 if name == "lcw_component_3" else 3)
        assert not net.undecided and not net.notes
        check(piece.graph, topology, net.correspondences[name])


def test_a_primitive_cell_is_put_on_the_conventional_one(bundled):
    """One vertex of the graph is on two slots, half a cell apart."""
    vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
    graph = PeriodicGraph(1, [[0, 0]] * 4, vectors)
    net = identify(graph, bundled)
    assert net.names == ("bcu", "bcu-b")
    found = net.correspondences["bcu"]
    assert found.by_node_slot.elements.tolist() == [0, 0]
    assert found.by_node_slot.slot_cells.tolist() == [[0, 0, 0]] * 2
    assert found.by_node_slot.cells[0].tolist() != (
        found.by_node_slot.cells[1].tolist()
    )
    assert len(found.by_vertex.slots) == 1
    check(graph, bundled.get_topology("bcu"), found)


def test_names_of_rcsr_are_known(with_rcsr, bundled):
    snz = graph_from_topology(bundled.get_topology("snz"))
    assert identify(snz, bundled).names == ("snz",)
    net = identify(snz, with_rcsr)
    # RCSR published the same net under two names.
    assert net.names == ("snz", "ecz")
    assert not net.notes
    check(snz, with_rcsr.get_topology("ecz"), net.correspondences["ecz"])


def test_the_common_name_comes_first(bundled):
    for names in [
        ("raa", "raf"),
        ("tfy-a", "fff-a"),
        ("eye", "cuz"),
        ("pyr", "pry"),
    ]:
        graph = graph_from_topology(bundled.get_topology(names[-1]))
        assert identify(graph, bundled).name == names[0]


def test_files_with_another_name_than_their_net_do_not_name_it(bundled):
    """RCSR knows the net by the name in the file."""
    others = set()
    for path in bundled.topo_dir.glob("*.cgd"):
        name = re.search(r"^\s*NAME\s+(\S+)", path.read_text(), re.M | re.I)
        if name and name[1].strip('"') != path.stem:
            others.add(path.stem)
    assert others == {"pry"}
    assert others <= RCSR_NAMES.keys()


@pytest.mark.parametrize("name", ["hcb", "sdy", "qbb", "qbj"])
def test_layers_and_rods_are_found(with_rcsr, name):
    topology = with_rcsr.get_topology(name)
    graph = disguised(graph_from_topology(topology), np.random.default_rng(6))
    (piece,) = components(graph)
    net = identify(piece.graph, with_rcsr)
    assert net.name == name
    assert net.periodicity == topology.periodicity
    check(piece.graph, topology, net.correspondences[name])


def test_every_copy_of_an_interpenetrated_net_is_named(with_rcsr):
    graph = graph_from_topology(with_rcsr.get_topology("dia-c5"))
    pieces = components(graph)
    assert sum(piece.copies for piece in pieces) == 5
    for piece in pieces:
        net = identify(piece.graph, with_rcsr)
        assert net.name == "dia"
        # A net of several pieces is not the same as one of them.
        assert "dia-c5" not in net.names
    if len(pieces) > 1:
        with pytest.raises(ValueError, match="separate pieces"):
            identify(graph, with_rcsr)


def test_an_unknown_net_is_said_to_be_unknown(bundled):
    # A square lattice whose vertices are pairs, joined through one of them.
    graph = PeriodicGraph(
        2,
        [[0, 0], [0, 0], [0, 0], [0, 1]],
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]],
    )
    net = identify(graph, bundled)
    assert net.names == ()
    assert net.name is None
    assert net.certainty is Certainty.NOT_KNOWN
    assert net.coordination_sequences[:, 0].tolist() == [7, 1]


def test_equal_sequences_are_not_enough_for_a_name(bundled):
    graph = graph_from_topology(bundled.get_topology("hex"))
    net = identify(graph, bundled)
    assert net.names == ("hex",)
    assert not net.undecided
    bcu = graph_from_topology(bundled.get_topology("bcu")).shell_sizes(10)
    assert set(map(tuple, bcu)) == set(map(tuple, net.coordination_sequences))


def test_what_cannot_be_decided_is_not_named(bundled, monkeypatch):
    def give_up(*_):
        raise SearchLimitError("too many possibilities")
        yield

    monkeypatch.setattr(net_identity, "isomorphisms", give_up)
    net = identify(graph_from_topology(bundled.get_topology("srs")), bundled)
    assert net.names == ()
    assert net.certainty is Certainty.UNDECIDED
    assert net.undecided == ("srs",)
    assert "too many possibilities" in net.notes[0]


def test_an_ambiguous_source_gives_no_name(with_rcsr):
    # RCSR does not tell whether qaa is one thread or three.
    topology = with_rcsr.get_topology("qaa", copies=1)
    net = identify(graph_from_topology(topology), with_rcsr)
    assert "qaa" not in net.names
    assert net.undecided == ("qaa",)
    assert any("how many separate nets" in note for note in net.notes)


def test_a_graph_is_compared_with_one_net(bundled):
    """The net can be one that no database has."""
    stack = pormake.stack()
    chain = graph_from_topology(pormake.stack(3))
    found = identify_as(chain, stack)
    assert found.names == ("stack",)
    assert found.certainty == Certainty.PROVEN
    assert found.periodicity == 1
    check(chain, stack, found.correspondences["stack"])

    net = graph_from_topology(bundled.get_topo("dia"))
    other = identify_as(net, stack)
    assert other.names == ()
    assert other.certainty == Certainty.NOT_KNOWN
    assert other.correspondences == {}


def test_missing_rcsr_data_is_mentioned(bundled):
    # The tests run offline and without a cache.
    net = identify(graph_from_topology(bundled.get_topology("pcu")))
    assert net.name == "pcu"
    (note,) = net.notes
    assert note.startswith("RCSR was not searched: 3dall.txt is not cached")


def test_nets_of_the_user_are_compared(tmp_path, bundled):
    text = (bundled.topo_dir / "srs.cgd").read_text()
    (tmp_path / "mine.cgd").write_text(text)
    (tmp_path / "damaged.cgd").write_text("CRYSTAL\n")
    # Not a copy of a bundled file, so nothing is known about it.
    (tmp_path / "other.cgd").write_text(text + "# changed\n")
    database = pormake.Database(tmp_path, download=False)
    net = identify(graph_from_topology(bundled.get_topology("srs")), database)
    assert net.names == ("mine", "other")
    assert net.notes == (
        "Not compared, because they cannot be loaded: damaged.",
    )
    pcu = (bundled.topo_dir / "pcu.cgd").read_text()
    (tmp_path / "mine.cgd").write_text(pcu + "# replaced\n")
    net = identify(graph_from_topology(bundled.get_topology("srs")), database)
    assert net.names == ("other",)


def test_parallel_edges_are_pointed_out(bundled):
    graph = PeriodicGraph(
        1, [[0, 0]] * 4, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]
    )
    net = identify(graph, bundled)
    assert net.certainty is Certainty.NOT_KNOWN
    assert "joined by several edges" in net.notes[0]
    simple = graph.without_parallel_edges()
    assert simple.images.tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert identify(simple, bundled).name == "pcu"


def test_a_molecule_is_no_net(bundled):
    net = identify(PeriodicGraph(2, [[0, 1]], [[3, 0, 0]]), bundled)
    assert (net.periodicity, net.names) == (0, ())
    assert net.notes == ("The graph is finite.",)


@pytest.mark.parametrize("name", ["pcu", "sra", "tbo"])
def test_a_crystal_fits_its_net(bundled, name):
    topology = bundled.get_topology(name)
    graph, cell, positions = crystal(
        topology, np.random.default_rng(1), (2, 1, 1)
    )
    net = identify(graph, bundled, cell=cell, positions=positions)
    found = net.correspondences[name]
    assert found.misfit == pytest.approx(0, abs=1e-6)
    assert found.mirrored is False
    check(graph, topology, found)


def test_the_best_fit_is_chosen(bundled):
    # llw-z has twice as many symmetries as its drawing. Half of the ways to
    # put it onto itself bring together vertices that lie apart.
    topology = bundled.get_topology("llw-z")
    rng = np.random.default_rng(1)
    graph, cell, positions = crystal(topology, rng)
    positions = positions + 0.002 * rng.normal(size=positions.shape)
    net = identify(graph, bundled, cell=cell, positions=positions)
    assert 0 < net.correspondences["llw-z"].misfit < 0.05


def test_the_mirror_image_of_a_chiral_net_is_noticed(bundled):
    rng = np.random.default_rng(1)
    for name, chiral in [("qtz", True), ("pcu", False)]:
        graph, cell, positions = crystal(bundled.get_topology(name), rng)
        for hand, mirrored in [(cell, False), (-cell, chiral)]:
            net = identify(graph, bundled, cell=hand, positions=positions)
            found = net.correspondences[name]
            assert found.mirrored is mirrored
            assert found.misfit == pytest.approx(0, abs=1e-6)


def test_positions_need_a_cell(bundled):
    graph = graph_from_topology(bundled.get_topology("pcu"))
    with pytest.raises(ValueError, match="together"):
        identify(graph, bundled, positions=[[0, 0, 0]])
    with pytest.raises(ValueError, match="shape"):
        identify(graph, bundled, cell=np.eye(3), positions=[[0, 0]])


def test_a_supercell_of_a_topology_is_a_graph(bundled):
    topology = bundled.get_topology("dia") * (1, 2, 1)
    graph = graph_from_topology(topology)
    assert (graph.n_vertices, graph.n_edges) == (16, 32)
    assert identify(graph, bundled).name == "dia"


def test_corrections_of_other_nets_are_not_reported(
    with_rcsr, bundled, monkeypatch, caplog
):
    # Loading ecz tells which of its edges are misprinted.
    monkeypatch.setattr(pormake.platform.log.logger, "propagate", True)
    graph = graph_from_topology(bundled.get_topology("snz"))
    with caplog.at_level(logging.INFO, "pormake"):
        assert "ecz" in identify(graph, with_rcsr).names
        assert not caplog.records
        with_rcsr.get_topology("ecz")
        assert caplog.records


def index_entry(path):
    return file_key(path), fingerprint(pormake.Topology(path))


def test_every_bundled_net_is_in_the_index(bundled):
    paths = sorted(bundled.topo_dir.glob("*.cgd"))
    index = net_identity._index()
    missing = [path.stem for path in paths if file_key(path) not in index]
    assert not missing, "run `make data-nets`"
    assert len(index) == len({file_key(path) for path in paths})
    for path in paths[::100]:
        key, entry = index_entry(path)
        assert index[key] == entry


def test_bundled_nets_are_recognized(bundled):
    """The script that writes the index checks all; these are a sample."""
    rng = np.random.default_rng(0)
    for name in bundled.topology_list[::40]:
        graph = graph_from_topology(bundled.get_topology(name))
        pieces = components(disguised(graph, rng))
        for piece in pieces:
            net = identify(piece.graph, bundled)
            assert net.certainty is Certainty.PROVEN, name
            assert name in net.names or len(pieces) > 1 or piece.copies > 1


def test_the_kept_rcsr_nets_have_the_names_they_should(with_rcsr):
    """Every connected net of the sample is found under its name."""
    skipped = {"laf", "qyc", "qaa"}
    checked = 0
    for name in sorted(rcsr_nets().keys() - skipped):
        try:
            graph = graph_from_topology(with_rcsr.get_topology(name))
        except ValueError:
            continue
        (piece, *others) = components(graph)
        if others or piece.copies > 1 or not piece.periodicity:
            continue
        assert name in identify(piece.graph, with_rcsr).names
        checked += 1
    assert checked > 10


def edge_vectors(topology):
    """Return the vector along every edge of a topology."""
    ends = [topology.neighbor_list[e] for e in topology.edge_indices]
    return np.array([b.distance_vector - a.distance_vector for a, b in ends])


def check_slots(topology, graph):
    """Check that vertex k is node slot k, and edge k the k-th edge slot."""
    found = graph_from_topology(topology)
    n = graph.n_vertices
    assert topology.node_indices.tolist() == [*range(n)]
    assert topology.edge_indices.tolist() == [*range(n, n + graph.n_edges)]
    np.testing.assert_array_equal(found.ends, graph.ends)
    # As the ends are equal, the same walk leads through both graphs. Its
    # cycles do not depend on the cells in which the vertices are. Those of
    # one graph must be those of the other in another cell.
    cycles, others = (walk(g)[2] for g in (graph, found))
    change = np.linalg.lstsq(cycles, others, rcond=None)[0]
    np.testing.assert_allclose(cycles @ change, others, atol=1e-6)
    copies = [count_cosets(lattice_basis(c)) for c in (cycles, others)]
    assert copies[0] == copies[1]
    assert len(lattice_basis(cycles)) == topology.periodicity
    assert len(lattice_basis(others)) == topology.periodicity


@pytest.mark.parametrize("name", ["tbo", "srs", "sra", "llw-z"])
def test_a_topology_has_the_shape_of_the_crystal(bundled, name):
    graph, cell, positions = crystal(
        bundled.get_topology(name), np.random.default_rng(3), (1, 2, 1)
    )
    rng = np.random.default_rng(4)
    positions = positions + 0.003 * rng.normal(size=positions.shape)
    topology = topology_from_graph(graph, cell, positions, "new")
    assert topology.name == "new"
    check_slots(topology, graph)
    np.testing.assert_allclose(
        topology.atoms.cell.cellpar(), ase.cell.Cell(cell).cellpar()
    )
    # Equal products of all vectors: the same shape, turned in space.
    starts, stops = graph.ends.T
    given = (positions[stops] - positions[starts] + graph.images) @ cell
    found = edge_vectors(topology)
    np.testing.assert_allclose(found @ found.T, given @ given.T, atol=1e-6)
    turn = np.linalg.lstsq(given, found, rcond=None)[0]
    assert np.linalg.det(turn) == pytest.approx(1)


def test_a_left_handed_cell_does_not_give_the_mirror_image(bundled):
    topology = bundled.get_topology("qtz")
    graph, cell, positions = crystal(topology, np.random.default_rng(1))
    # The same crystal, described with the first cell vector reversed.
    graph = PeriodicGraph(
        graph.n_vertices, graph.ends, graph.images * [-1, 1, 1]
    )
    cell, positions = cell * [[-1], [1], [1]], positions * [-1, 1, 1]
    found = topology_from_graph(graph, cell, positions, "again")
    net = identify(
        graph_from_topology(found),
        bundled,
        cell=found.atoms.cell.array,
        positions=found.atoms.get_scaled_positions(wrap=False)[
            found.node_indices
        ],
    )
    assert net.correspondences["qtz"].misfit == pytest.approx(0, abs=1e-5)
    assert not net.correspondences["qtz"].mirrored


@pytest.mark.parametrize("basis", [UNIT_CELL, SUPERCELL])
@pytest.mark.parametrize(
    "name", ["pcu", "tbo", "llw-z", "dia-c5", "hcb", "sdy", "qbb"]
)
def test_a_topology_needs_no_positions(with_rcsr, tmp_path, name, basis):
    """Writing and reading it gives the same net, too."""
    known = with_rcsr.get_topology(name)
    graph = disguised(
        graph_from_topology(known), np.random.default_rng(7), basis
    )
    topology = topology_from_graph(graph, name="drawn")
    topology.write_cgd(tmp_path / "drawn.cgd")
    again = pormake.Topology(tmp_path / "drawn.cgd")
    pieces = components(graph)
    for found in (topology, again):
        assert found.periodicity == known.periodicity
        check_slots(found, graph)
        others = components(graph_from_topology(found))
        assert len(others) == len(pieces)
        for piece, other in zip(pieces, others, strict=True):
            assert other.copies == piece.copies
            iso = next(isomorphisms(piece, other))
            match_edges(piece.graph, other.graph, iso)


@pytest.mark.parametrize("seed", range(3))
def test_layers_of_a_crystal_are_turned_into_the_plane(with_rcsr, seed):
    known = with_rcsr.get_topology("hcb")
    rng = np.random.default_rng(seed)
    graph, cell, positions = crystal(known, rng)
    # In the new cell, the layers are normal to none of the vectors.
    change = skewed(rng)
    back = np.rint(np.linalg.inv(change)).astype(int)
    images = graph.images @ back
    assert images.any(axis=0).all()
    topology = topology_from_graph(
        PeriodicGraph(graph.n_vertices, graph.ends, images),
        change @ cell,
        positions @ back,
        "layers",
    )
    assert topology.periodicity == 2
    repeats = walk(graph_from_topology(topology))[2].any(axis=0)
    assert repeats.tolist() == [True, True, False]
    lengths = np.linalg.norm(edge_vectors(topology), axis=1)
    expected = 7 * np.linalg.norm(edge_vectors(known), axis=1)
    np.testing.assert_allclose(lengths, expected)
    assert topology.atoms.cell.lengths()[2] == pytest.approx(
        7 * known.atoms.cell.lengths()[2]
    )


def test_rounding_errors_do_not_matter():
    graph = PeriodicGraph(
        2,
        [[0, 1], [1, 0], [0, 0], [1, 1], [0, 0]],
        [[0, 0, 0], *EYE, [0, 1, 1]],
    )
    positions = [[-1e-17, 1 - 1e-16, 1e-17], [0.5, 0, 0]]
    topology = topology_from_graph(graph, UNIT_CELL, positions)
    check_slots(topology, graph)
    assert np.linalg.norm(edge_vectors(topology), axis=1).max() < 1.5


def test_blocks_can_be_put_on_a_topology_from_a_graph(bundled):
    graph = disguised(
        graph_from_topology(bundled.get_topology("pcu")),
        np.random.default_rng(2),
    )
    topology = topology_from_graph(graph)
    node, edge = (bundled.get_building_block(n) for n in ("N16", "E14"))
    framework = pormake.Builder().build(topology, [node, edge, edge, edge])
    expected = pormake.Builder().build_by_type(
        bundled.get_topology("pcu"), {0: node}, {(0, 0): edge}
    )
    assert len(framework.atoms) == len(expected.atoms)
    assert framework.atoms.get_volume() == pytest.approx(
        expected.atoms.get_volume(), rel=1e-3
    )


@pytest.mark.parametrize(
    "graph, cell, positions, message",
    [
        (([[0, 0]] * 4, [[1, 0, 0], *EYE]), None, None, "several edges"),
        (([[0, 0]] * 3, EYE), None, [[0, 0, 0]], "together"),
        (([[0, 0]] * 3, EYE), EYE, [[0, 0]], "shape"),
        (([[0, 0]] * 3, EYE), np.zeros((3, 3)), [[0, 0, 0]], "volume"),
        (([[0, 0]] * 3, EYE), EYE, [[0, 0, np.nan]], "finite"),
        (([[0, 1]], [[1, 2, 3]]), None, None, "finite"),
        (
            ([[0, 0], [0, 0], [0, 1], [1, 0]], [*EYE[:2], EYE[0], EYE[2]]),
            EYE,
            [[0.25, 0.5, 0], [-0.75, 0.5, 1]],
            "vertices 0 and 1 are at the same position",
        ),
        (
            ([[0, 0]] * 3 + [[1, 2], [2, 1]], [*EYE, [0, 0, 0], EYE[0]]),
            None,
            None,
            "vertex 3 has no edges",
        ),
    ],
)
def test_graphs_without_a_topology(graph, cell, positions, message):
    size = 1 + np.max(graph[0]) + ("no edges" in message)
    with pytest.raises(ValueError, match=message):
        topology_from_graph(PeriodicGraph(size, *graph), cell, positions)


def test_two_independent_cubic_nets_are_not_one(bundled):
    """Each vertex reaches its own images along a, b and c only."""
    pair = PeriodicGraph(2, [[0, 0]] * 3 + [[1, 1]] * 3, EYE * 2)
    parts = components(pair)
    assert len(parts) == 2
    assert all(net_identity.is_net(p.graph, "pcu", bundled) for p in parts)
    assert not net_identity.is_net(pair, "pcu", bundled)
