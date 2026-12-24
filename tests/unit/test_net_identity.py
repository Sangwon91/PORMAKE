"""Tests for the names of nets and what belongs to them."""

import logging

import numpy as np
import pytest
from net_checks import DATA, disguised, rcsr_nets

import pormake
from pormake import net_identity
from pormake.graph_isomorphism import SearchLimitError
from pormake.net_identity import (
    Certainty,
    PeriodicGraph,
    components,
    file_key,
    fingerprint,
    graph_from_topology,
    identify,
)

SUPERCELL = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 2]])
UNIT_CELL = np.eye(3, dtype=int)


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
    for names in [("raa", "raf"), ("tfy-a", "fff-a"), ("eye", "cuz")]:
        graph = graph_from_topology(bundled.get_topology(names[-1]))
        assert identify(graph, bundled).name == names[0]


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
    monkeypatch.setattr(pormake.log.logger, "propagate", True)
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
    assert not missing, "run .github/scripts/index_nets.py"
    assert len(index) == len({file_key(path) for path in paths})
    for path in paths[::100]:
        key, entry = index_entry(path)
        assert index[key] == entry


@pytest.mark.slow
@pytest.mark.parametrize("part", range(8))
def test_the_index_is_right(bundled, part):
    index = net_identity._index()
    for path in sorted(bundled.topo_dir.glob("*.cgd"))[part::8]:
        key, entry = index_entry(path)
        assert index[key] == entry


@pytest.mark.slow
@pytest.mark.parametrize("part", range(16))
def test_every_bundled_net_is_recognized(bundled, part):
    rng = np.random.default_rng(part)
    for name in bundled.topology_list[part::16]:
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
