import itertools

import pytest
from ase.data import chemical_symbols

import pormake

# (name, n_slots, n_nodes, n_edges, n_node_types, n_edge_types, spacegroup)
TOPOLOGY_FACTS = [
    ("tbo", 152, 56, 96, 2, 1, "Fm-3m"),
    ("pcu", 4, 1, 3, 1, 1, "Pm-3m"),
    ("acs", 8, 2, 6, 1, 1, "P63/mmc"),
    ("ith", 32, 8, 24, 2, 1, "Pm-3n"),
]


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


def cif_section(path, header):
    """Return the rows of the CIF loop whose last column is ``header``."""
    lines = path.read_text().splitlines()
    rows = lines[lines.index(header) + 1 :]
    return list(itertools.takewhile(lambda row: row != "loop_", rows))


@pytest.mark.parametrize(
    "with_edge_atoms, n_atoms, n_bonds", [(False, 2, 10), (True, 8, 12)]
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
