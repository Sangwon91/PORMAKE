import contextlib
import io
import itertools
import json
import pickle
from pathlib import Path

import ase.io
import numpy as np
import pytest
from ase.data import chemical_symbols
from net_tools import rcsr_nets, shell_sizes

import pormake
from pormake import Topology
from pormake.nets.cgd import read_cgd_nets
from pormake.nets.neighbor_list import Neighbor
from pormake.nets.net import NetConnectivityError, NetFormatError
from pormake.nets.subgroups import lower_symmetry, maximal_subgroups
from pormake.utils import read_cgd

# (name, n_slots, n_nodes, n_edges, n_node_types, n_edge_types, spacegroup)
TOPOLOGY_FACTS = [
    ("tbo", 152, 56, 96, 2, 1, "Fm-3m"),
    ("pcu", 4, 1, 3, 1, 1, "Pm-3m"),
    ("acs", 8, 2, 6, 1, 1, "P63/mmc"),
    ("ith", 32, 8, 24, 2, 1, "Pm-3n"),
]

RECORDED = json.loads(
    Path(__file__).with_name("data").joinpath("slots.json").read_text()
)


def make_topology(database, name):
    # Build directly from the cgd path to avoid the .pickle side effect
    # that database.get_topo writes into the package directory.
    return pormake.Topology(database.topo_dir / f"{name}.cgd")


@pytest.mark.parametrize(
    "name, n_slots, n_nodes, n_edges, n_node_types, n_edge_types, sg",
    TOPOLOGY_FACTS,
)
def test_topology_metadata(
    database, name, n_slots, n_nodes, n_edges, n_node_types, n_edge_types, sg
):
    topo = make_topology(database, name)
    assert topo.n_slots == n_slots
    assert topo.n_nodes == n_nodes
    assert topo.n_edges == n_edges
    assert topo.n_node_types == n_node_types
    assert topo.n_edge_types == n_edge_types
    assert topo.spacegroup == sg


@pytest.mark.parametrize("name", [f[0] for f in TOPOLOGY_FACTS])
def test_topology_index_consistency(database, name):
    topo = make_topology(database, name)
    # nodes + edges partition all slots
    assert topo.n_nodes + topo.n_edges == topo.n_slots
    assert len(topo.node_indices) == topo.n_nodes
    assert len(topo.edge_indices) == topo.n_edges
    # unique type counts match the reported counts
    assert len(topo.unique_node_types) == topo.n_node_types
    assert len(topo.unique_edge_types) == topo.n_edge_types
    # one local structure per unique node type
    assert len(topo.unique_local_structures) == topo.n_node_types


def types_first_slots(topo):
    """Return the first slot of every node type."""
    return [
        int(np.argmax(topo.node_types == t)) for t in topo.unique_node_types
    ]


def sequences(topo, n_shells=5):
    """Return the coordination sequence of every node type."""
    return [shell_sizes(topo, i, n_shells) for i in types_first_slots(topo)]


@pytest.mark.parametrize("name", RECORDED)
def test_slots_are_those_of_earlier_releases(database, name):
    """Scripts address slots by index, so their order must never change.

    The record was written with PORMAKE 0.2.3, before the connectivity was
    computed from the symmetry.
    """
    topo = make_topology(database, name)
    recorded = RECORDED[name]
    assert topo.atoms.get_tags().tolist() == recorded["tags"]
    shift = topo.atoms.get_scaled_positions() - recorded["fractional"]
    np.testing.assert_allclose(shift, np.rint(shift), atol=2e-4)
    assert [
        sorted(topo.get_neighbor_indices(e)) for e in topo.edge_indices
    ] == recorded["ends"]


def test_neighbors_are_listed_in_a_defined_order(database):
    """Permutations of building blocks refer to this order."""
    topo = make_topology(database, "tbo")
    for i in topo.node_indices:
        assert topo.get_neighbor_indices(i) == sorted(
            topo.get_neighbor_indices(i)
        )
    # The source lists both edges from node type 0 to node type 1.
    for e in topo.edge_indices:
        first, second = topo.get_neighbor_indices(e)
        assert (topo.get_node_type(first), topo.get_node_type(second)) == (1, 0)


def test_neighbor_listing_distinguishes_images_of_one_edge():
    """The stack lists the same edge above and below its single node."""
    neighbors = pormake.stack().neighbor_list
    above, below = neighbors[0]
    assert above.index == below.index == 1
    assert repr(above) != repr(below)
    listing = repr(neighbors)
    assert repr(above) in listing and repr(below) in listing


def test_from_net_builds_what_the_file_gives(database):
    """The constructor only adds the reading of the file."""
    path = database.topo_dir / "ith.cgd"
    (net,) = read_cgd_nets(path)
    ours, theirs = Topology.from_net(net, abs), Topology(path)
    assert ours.net == theirs.net == net
    assert ours.local_structure_func is abs
    assert ours.name == "ith"
    np.testing.assert_array_equal(ours.atoms.positions, theirs.atoms.positions)
    assert as_records(ours) == as_records(theirs)


def test_a_file_with_several_nets_is_refused(tmp_path):
    """Picking the first one silently would hide the others."""
    record = (
        "CRYSTAL\n NAME a\n GROUP P1\n NODE 1 2 0 0 0\n EDGE 1 0 0 1\nEND\n"
    )
    path = tmp_path / "two.cgd"
    path.write_text(2 * record)
    with pytest.raises(NetFormatError, match="holds 2 nets"):
        Topology(path)


def as_records(topo):
    """Return the neighbor list as plain, comparable data."""
    return [
        [(n.index, *np.round(n.distance_vector, 9).tolist()) for n in neighbors]
        for neighbors in topo.neighbor_list
    ]


@pytest.mark.parametrize("name", ["pcu", "cdh", "hms", "srs"])
def test_edge_ends_locate_both_nodes(database, name):
    """Following the image from the first node arrives at the second."""
    topo = make_topology(database, name)
    positions, cell = topo.atoms.positions, topo.atoms.cell.array
    for e in topo.edge_indices:
        first, second, image = topo.get_edge_ends(e)
        assert [first, second] == topo.get_neighbor_indices(e)
        assert image.dtype.kind == "i"
        vector = positions[second] + image @ cell - positions[first]
        assert np.linalg.norm(vector) == pytest.approx(topo.get_edge_length(e))
        middle = positions[first] + vector / 2 - positions[e]
        in_cells = middle @ np.linalg.inv(cell)
        np.testing.assert_allclose(in_cells, np.rint(in_cells), atol=1e-6)


@pytest.mark.parametrize("name", ["pcu", "stack"])
@pytest.mark.parametrize("function", ["get_edge_ends", "get_edge_length"])
def test_a_node_is_no_edge(database, name, function):
    """A node of a stack has two neighbors as well, but they are edges."""
    topo = pormake.stack(2) if name == "stack" else database.get_topo(name)
    with pytest.raises(ValueError, match=r"slot 0 .* a node, not an edge"):
        getattr(topo, function)(0)


@pytest.mark.parametrize("m", [2, (1, 1, 1), (3, 1, 2)])
@pytest.mark.parametrize("name", ["pcu", "cdh", "hms"])
def test_a_supercell_is_the_same_net(database, name, m):
    """The nodes of every copy see what those of the unit cell see."""
    topo = make_topology(database, name)
    supercell = topo * m
    n_copies = supercell.n_slots // topo.n_slots
    assert n_copies == np.prod([m] * 3 if isinstance(m, int) else m)
    np.testing.assert_array_equal(
        supercell.atoms.get_tags(), np.tile(topo.atoms.get_tags(), n_copies)
    )
    expected = shell_sizes(topo, 0, 4)
    for start in range(0, supercell.n_slots, topo.n_slots):
        assert shell_sizes(supercell, start, 4) == expected
    # Copies keep the order of the neighbors, hence the permutations.
    for i, neighbors in enumerate(supercell.neighbor_list):
        for ours, theirs in zip(
            neighbors, topo.neighbor_list[i % topo.n_slots], strict=True
        ):
            assert ours.index % topo.n_slots == theirs.index
            np.testing.assert_array_equal(
                ours.distance_vector, theirs.distance_vector
            )


def test_supercell_keeps_edges_that_cross_at_their_midpoints(database):
    """Two edges with one midpoint cannot be told apart by position."""
    topo = make_topology(database, "scu-h")
    centers = np.round(topo.atoms.get_scaled_positions()[topo.edge_indices], 4)
    assert len(np.unique(centers % 1, axis=0)) < topo.n_edges
    assert sequences(topo * (2, 1, 1)) == sequences(topo)


@pytest.mark.parametrize("name", ["hcb", "sdc", "sdy"])
def test_layers_repeat_along_a_and_b(name):
    """Whatever axis the source stacks the layers along, here it is c."""
    layer = Topology.from_net(rcsr_nets()[name])
    assert layer.periodicity == 2
    assert layer.atoms.cell.lengths()[2] == pytest.approx(10.0)
    np.testing.assert_allclose(layer.atoms.cell.angles()[:2], 90.0)
    # Stacks of layers stay apart, whereas the layer itself goes on.
    assert sequences(layer * (1, 1, 2)) == sequences(layer)
    assert reachable_nodes(layer * (1, 1, 2)) == layer.n_nodes
    assert reachable_nodes(layer * (2, 2, 1)) == 4 * layer.n_nodes


@pytest.mark.parametrize("name", ["qaf", "qbb"])
def test_rods_repeat_along_c(name):
    """Rods stay apart along a and b."""
    rod = Topology.from_net(rcsr_nets()[name])
    assert rod.periodicity == 1
    single = reachable_nodes(rod)
    assert reachable_nodes(rod * (2, 2, 1)) == single
    assert reachable_nodes(rod * (1, 1, 2)) > single


def reachable_nodes(topo):
    """Count the nodes in the cell that a walk from the first one meets."""
    seen, todo = {0}, [0]
    while todo:
        for e in topo.get_neighbor_indices(todo.pop()):
            new = {*topo.get_neighbor_indices(e)} - seen
            seen |= new
            todo += new
    return len(seen)


@pytest.mark.parametrize("name", ["hcb", "sdc", "qbb", "nip"])
@pytest.mark.parametrize("with_edge_atoms", [False, True])
def test_every_kind_of_net_supports_the_whole_interface(
    name, with_edge_atoms, tmp_path
):
    """Layers and rods are used through the same methods as nets."""
    topo = Topology.from_net(rcsr_nets()[name])
    restored = pickle.loads(pickle.dumps(topo))
    for twin in (topo.copy(), restored):
        assert as_records(twin) == as_records(topo)
        assert twin.net == topo.net
        assert twin.periodicity == topo.periodicity
        assert repr(twin) == repr(topo)
    report = io.StringIO()
    topo.describe(symmetry_edge_type=True, slot_info=True, file=report)
    assert f"# of slots: {topo.n_slots}" in report.getvalue()
    assert len(topo.unique_local_structures) == topo.n_node_types
    topo.write_cif(tmp_path / "net.cif", with_edge_atoms)
    atoms = cif_section(tmp_path / "net.cif", "_atom_type_partial_charge")
    assert len(atoms) == (topo.n_slots if with_edge_atoms else topo.n_nodes)


def test_a_copy_is_independent(database):
    """Scaling a copy must not move the original."""
    topo = make_topology(database, "pcu")
    twin = topo.copy()
    twin.atoms.positions += 1.0
    twin.atoms.info["cn"][0] = 0
    assert topo.atoms.positions[0].tolist() == [0.0, 0.0, 0.0]
    assert topo.cn[0] == 6


def test_types_live_in_the_tags(database):
    """``subgroups`` splits types by rewriting the tags and the group.

    Everything after that must follow the tags, not the description that the
    net was read from, and custom entries of ``atoms.info`` must survive.
    """
    topo = make_topology(database, "acs")
    tags = topo.atoms.get_tags()
    tags[:2] = [0, 1]
    topo.atoms.set_tags(tags)
    topo.atoms.info["spacegroup"] = topo.spacegroup = "P-6m2"
    topo.atoms.info["custom"] = {"key": [1, 2]}
    topo.calculate_properties()
    for other in (
        topo,
        topo.copy(),
        topo * 2,
        pickle.loads(pickle.dumps(topo)),
    ):
        assert other.n_node_types == 2
        assert other.unique_edge_types.tolist() == [[0, 1]]
        assert other.spacegroup == "P-6m2"
        assert other.atoms.info["custom"] == {"key": [1, 2]}
        assert other.net.space_group == "P63/mmc"


def drop_a_neighbor(topo):
    """Make a node lose an edge."""
    del topo.neighbor_list[0][0]


def bend_an_edge(topo):
    """Move an edge center off the line between its nodes."""
    ends = topo.neighbor_list[topo.edge_indices[0]]
    ends[0] = Neighbor(ends[0].index, ends[0].distance_vector + 0.1)


@pytest.mark.parametrize("damage", [drop_a_neighbor, bend_an_edge])
def test_update_properties_refuses_a_broken_neighbor_list(database, damage):
    """Edited neighbors are checked before anything is derived from them."""
    topo = make_topology(database, "pcu")
    damage(topo)
    with pytest.raises(NetConnectivityError, match="does not match"):
        topo.update_properties()


@pytest.mark.parametrize("reverse", [False, True])
def test_both_images_of_an_edge_need_a_connection(database, reverse):
    """Node 0 sees the center of edge 3 half a cell above and below."""
    topo = make_topology(database, "pcu")
    above, below = topo.neighbor_list[0][-2:]
    assert above.index == below.index == 3
    np.testing.assert_allclose(above.distance_vector, [0, 0, 0.5])
    np.testing.assert_allclose(below.distance_vector, [0, 0, -0.5])
    if reverse:
        topo.neighbor_list[3].reverse()
    topo.update_properties()
    assert topo.neighbor_list[0][-2:] == [above, below]

    below.distance_vector = above.distance_vector.copy()
    assert topo.check_coordination_numbers() and topo.check_edge_zerosum()
    with pytest.raises(NetConnectivityError, match=r"pcu.*node 0.*edge 3"):
        topo.update_properties()
    assert not topo.check_validity()


@pytest.mark.parametrize("slot", [-1, 2, 4])
def test_an_edge_must_point_to_an_existing_node(database, slot):
    topo = make_topology(database, "pcu")
    for end in topo.neighbor_list[3]:
        end.index = slot
    assert not topo.check_validity()
    with pytest.raises(
        NetConnectivityError, match=rf"pcu.*edge 3.*slot {slot}"
    ):
        topo.update_properties()


def test_layers_can_be_lowered_to_a_subgroup():
    """Symmetry reduction works on the 3D cell of a layer."""
    hcb = Topology.from_net(rcsr_nets()["hcb"])
    split = next(r for r in maximal_subgroups(hcb) if r.space_group == "P-6m2")
    lowered = lower_symmetry(hcb, split)
    assert lowered.n_node_types == 2
    assert lowered.periodicity == 2
    assert as_records(lowered) == as_records(hcb)


def test_read_cgd_keeps_its_layout(database):
    """The function is public and predates ``Topology.from_net``."""
    path = database.topo_dir / "tbo.cgd"
    atoms = read_cgd(path)
    topo = Topology(path)
    assert atoms.get_chemical_symbols() == ["C"] * 56 + ["O"] * 96
    np.testing.assert_array_equal(atoms.get_tags(), topo.atoms.get_tags())
    np.testing.assert_allclose(atoms.positions, topo.atoms.positions)
    assert atoms.info == {
        "name": "tbo",
        "spacegroup": "Fm-3m",
        "cn": topo.cn,
    }


def cif_section(path, header):
    """Return the rows of the CIF loop whose last column is ``header``."""
    lines = path.read_text().splitlines()
    rows = lines[lines.index(header) + 1 :]
    return list(itertools.takewhile(lambda row: row != "loop_", rows))


@pytest.mark.parametrize(
    "name, repeats", [("tbo", (1, 1, 1)), ("srs", (1, 2, 1))]
)
def test_write_cgd(database, tmp_path, name, repeats):
    """Reading the file gives the same nodes and edges in the same order."""
    topo = make_topology(database, name) * repeats
    topo.write_cgd(tmp_path / "again")
    again = Topology(tmp_path / "again.cgd")
    assert again.name == topo.name
    order = np.r_[topo.node_indices, topo.edge_indices]
    np.testing.assert_array_equal(again.node_types, topo.node_types[order])
    assert again.periodicity == topo.periodicity
    assert (again.n_nodes, again.n_edges) == (topo.n_nodes, topo.n_edges)
    np.testing.assert_allclose(
        again.atoms.cell.cellpar(), topo.atoms.cell.cellpar(), atol=1e-5
    )
    numbers = {slot: k for k, slot in enumerate(topo.node_indices.tolist())}
    for old, new in zip(topo.edge_indices, again.edge_indices, strict=True):
        i, j, _ = topo.get_edge_ends(old)
        assert again.get_edge_ends(new)[:2] == (numbers[i], numbers[j])
        vectors = [
            t.neighbor_list[e][1].distance_vector @ np.linalg.inv(t.atoms.cell)
            for t, e in ((topo, old), (again, new))
        ]
        np.testing.assert_allclose(*vectors, atol=1e-5)


@pytest.mark.parametrize(
    "with_edge_atoms, n_atoms, n_bonds", [(False, 2, 6), (True, 8, 12)]
)
def test_write_cif_of_a_supercell(
    database, tmp_path, with_edge_atoms, n_atoms, n_bonds
):
    """Slots of a supercell are not sorted by kind, yet labels stay right."""
    topo = make_topology(database, "pcu") * (1, 1, 2)
    topo.write_cif(tmp_path / "pcu", with_edge_atoms, scale=2.0)
    path = tmp_path / "pcu.cif"
    assert "_cell_length_c     4.000" in path.read_text()
    atoms = cif_section(path, "_atom_type_partial_charge")
    bonds = cif_section(path, "_ccdc_geom_bond_type")
    labels = {row.split()[0] for row in atoms}
    assert len(atoms) == len(labels) == n_atoms
    assert {end for row in bonds for end in row.split()[:2]} == labels
    lengths = {row.split()[2] for row in bonds}
    assert lengths == {"1.000" if with_edge_atoms else "2.000"}


def test_topologies_pickled_by_version_0_2_stay_usable(database):
    """They have no description of the net, which was always 3-periodic."""
    topo = make_topology(database, "tbo")
    state = {**vars(topo)}
    del state["net"]
    old = Topology.__new__(Topology)
    old.__setstate__(state)
    assert old.periodicity == 3
    assert old.net is None
    assert as_records(old * 2) == as_records(topo * 2)
    assert as_records(pickle.loads(pickle.dumps(old))) == as_records(topo)


def test_describe_prints_to_the_current_stdout(database):
    """Notebooks and tests replace ``sys.stdout`` after the import."""
    topo = make_topology(database, "pcu")
    replacement = io.StringIO()
    with contextlib.redirect_stdout(replacement):
        topo.describe()
    explicit = io.StringIO()
    topo.describe(file=explicit)
    assert replacement.getvalue() == explicit.getvalue()
    assert "Topology pcu" in explicit.getvalue()


def bond_errors(path):
    """Compare the printed bond lengths with the printed positions."""
    cell = ase.io.read(path).cell
    atoms = {
        label: np.array(xyz, dtype=float)
        for label, _, *xyz in (
            row.split()[:5]
            for row in cif_section(path, "_atom_type_partial_charge")
        )
    }
    # A bond names the cell of its second atom: "." or "1_655" for the next.
    errors = []
    for row in cif_section(path, "_ccdc_geom_bond_type"):
        first, second, length, symmetry, _ = row.split()
        code = "555" if symmetry == "." else symmetry.split("_")[1]
        image = [int(digit) - 5 for digit in code]
        vector = (atoms[second] + image - atoms[first]) @ cell
        errors.append(np.linalg.norm(vector) - float(length))
    return np.abs(errors)


# Nets of these have nodes or edges on a face of the cell, for which the
# rounding of Cartesian coordinates may choose either side.
ON_A_FACE = ["aea-a", "alc-a", "ast-a", "ato", "kna-a"]


@pytest.mark.parametrize("name", ON_A_FACE)
def test_slots_on_a_face_of_the_cell_are_at_zero(database, name):
    """ASE turns -1e-17 into 1, which is a different image of the slot."""
    net = make_topology(database, name)
    for topo in (net, 3 * net):
        cell, positions = topo.atoms.cell, topo.atoms.positions
        np.testing.assert_allclose(
            topo.atoms.get_scaled_positions(),
            np.linalg.solve(cell.T, positions.T).T,
            atol=1e-9,
        )


@pytest.mark.parametrize("with_edge_atoms", [False, True])
@pytest.mark.parametrize("name", ON_A_FACE)
def test_bonds_in_a_cif_reach_the_right_cell(
    database, name, with_edge_atoms, tmp_path
):
    """Positions and lattice vectors in the file belong together."""
    topo = make_topology(database, name)
    # Moving the origin puts slots on both sides of the faces.
    for shift in [0.0, -0.1]:
        topo.atoms.translate([shift] * 3)
        topo.write_cif(tmp_path / "net.cif", with_edge_atoms)
        assert bond_errors(tmp_path / "net.cif").max() < 0.01


@pytest.mark.parametrize("name", ["pcu", "tbo", "ast-a"])
def test_a_cif_holds_every_edge_once(database, name, tmp_path):
    """An edge between images of one node has that node at both ends."""
    topo = make_topology(database, name)
    topo.write_cif(tmp_path / "net.cif")
    bonds = cif_section(tmp_path / "net.cif", "_ccdc_geom_bond_type")
    assert len(bonds) == topo.n_edges


def test_write_cif_reports_failure(database, tmp_path):
    """A file that cannot be written is an error, not a log entry."""
    topo = make_topology(database, "pcu")
    with pytest.raises(FileNotFoundError):
        topo.write_cif(tmp_path / "missing" / "pcu.cif")


def test_write_cif_with_more_types_than_elements(database, tmp_path):
    """A net of low symmetry has one type per slot."""
    topo = make_topology(database, "tbo") * 2
    tags = topo.atoms.get_tags()
    nodes, edges = topo.node_indices, topo.edge_indices
    tags[nodes] = range(len(nodes))
    tags[edges] = [-1 - k for k in range(len(edges))]
    topo.atoms.set_tags(tags)
    topo.calculate_properties()
    topo.write_cif(tmp_path / "tbo.cif", with_edge_atoms=True)
    atoms = cif_section(tmp_path / "tbo.cif", "_atom_type_partial_charge")
    assert len(atoms) == topo.n_slots
    assert {row.split()[1] for row in atoms} <= set(chemical_symbols[1:])


@pytest.mark.parametrize("missing", [1, 2])
def test_a_pickled_net_from_before_the_comments(database, monkeypatch, missing):
    """A saved database can still supply the descriptions of known nets."""
    net = make_topology(database, "pcu").net
    cls = type(net)
    state = cls.__getstate__
    monkeypatch.setattr(
        cls, "__getstate__", lambda self: state(self)[:-missing]
    )
    saved = pickle.dumps(net)
    again = Topology.from_net(pickle.loads(saved))
    assert again.node_types.tolist() == [0, -1, -1, -1]


def test_type_comment_is_optional_and_checked(database, tmp_path):
    path = tmp_path / "layer.cgd"
    make_topology(database, "pcu").write_cgd(path)
    text = path.read_text()
    assert "# PORMAKE_TYPES 0 -1 -1 -1" in text
    path.write_text(text.replace("PORMAKE_TYPES", "ordinary comment"))
    assert Topology(path).node_types.tolist() == [0, -1, -2, -3]
    for invalid in ["0 -1", "-1 -1 -1 -1", "0 x -1 -1"]:
        path.write_text(text.replace("0 -1 -1 -1", invalid))
        with pytest.raises(NetFormatError):
            Topology(path)


@pytest.mark.parametrize("name, reason", [("tbo", "degrees"), ("pcu", "ends")])
def test_type_comment_respects_the_graph(database, tmp_path, name, reason):
    net = make_topology(database, name) * (2, 1, 1)
    tags = net.atoms.get_tags()
    tags[net.node_indices] = 0
    tags[net.edge_indices] = -1
    if reason == "ends":
        # One class would cover both 0-1 and 0-0 edges.
        tags[net.node_indices[1]] = 1
    net.atoms.set_tags(tags)
    net.update_properties()
    path = tmp_path / "inconsistent.cgd"
    net.write_cgd(path)
    message = "different degrees" if reason == "degrees" else "end types"
    with pytest.raises(NetFormatError, match=message):
        Topology(path)


@pytest.mark.parametrize("name", ["pcu", "tbo"])
def test_describe_groups_every_slot_with_its_neighbors(database, name):
    """The listed nodes have the stated degree and no edge is a node."""
    net = make_topology(database, name)
    output = io.StringIO()
    net.describe(file=output)
    nodes, edges = [], []
    for row in output.getvalue().splitlines():
        if row.startswith("Node type:"):
            degree = int(row.split("CN:")[1])
            group = nodes
        elif row.startswith("Edge type:"):
            group = edges
        elif row.startswith("  slot indices:") or row.startswith(" " * 16):
            slots = [int(k) for k in row[16:].split(",")]
            if group is nodes:
                assert all(len(net.neighbor_list[k]) == degree for k in slots)
            group.extend(slots)
    assert sorted(nodes) == sorted(net.node_indices)
    assert sorted(edges) == sorted(net.edge_indices)


def test_a_chain_in_a_three_dimensional_array(tmp_path):
    """The CGD declaration determines which copies belong to the net."""
    path = tmp_path / "chain.cgd"
    record = """CRYSTAL
NAME chain
GROUP P1
CELL 10 8 4 90 90 90
VERTEX Ag 2 0 0 0
VERTEX I 2 0 1/8 1/2
BOND Ag I
BOND I 0 0 1
END
"""
    path.write_text(record)
    array = Topology(path)
    assert array.periodicity == 3
    assert reachable_nodes(array * (2, 2, 1)) == 2
    path.write_text(record.replace("END", "PERIODICITY 1\nEND"))
    chain = Topology(path)
    assert chain.periodicity == 1
    assert reachable_nodes(chain * (1, 1, 2)) == 4
