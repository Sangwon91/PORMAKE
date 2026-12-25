"""Rebuild MOF-5 from its blocks and compare with the published crystal.

Neighboring Zn4O clusters of MOF-5 are mirror images of each other, and the
benzene rings are coplanar with the carboxylates. Both only come out right if
the builder chooses the orientations of nodes and linkers together.

Reference: Lock et al., J. Phys. Chem. C 2010, 114, 16181, at 280 K
(Crystallography Open Database entry 1516287).
"""

from collections import Counter

import ase.spacegroup
import numpy as np
import pytest
import spglib

import pormake
from pormake.assembly.edge_ends import resolve_edge_ends

A = 25.8247
SITES = {
    "Zn1": (0.206474, 0.293526, 0.206474),
    "O1": (0.25, 0.25, 0.25),
    "O2": (0.21951, 0.28049, 0.13385),
    "C1": (0.25, 0.25, 0.11148),
    "C2": (0.25, 0.25, 0.05365),
    "C3": (0.21787, 0.28213, 0.02653),
    "H3": (0.1957, 0.3043, 0.0443),
}
# The bond that joins cluster and linker.
SITES["X"] = tuple((np.array(SITES["C1"]) + SITES["C2"]) / 2)

CLUSTER_CENTER = (0.25, 0.25, 0.25)
RING_CENTER = (0.25, 0.25, 0.0)


@pytest.fixture(scope="module")
def crystal():
    """The published structure, 424 atoms in the cubic cell."""
    names = [name for name in SITES if name != "X"]
    return ase.spacegroup.crystal(
        [name.rstrip("123") for name in names],
        [SITES[name] for name in names],
        spacegroup=225,
        cellpar=[A, A, A, 90, 90, 90],
    )


def cut_out(path, center, radii):
    """Write the atoms around a point of the crystal as a building block.

    ``radii`` tells how far the atoms of each site reach.
    """
    lines = []
    for name, radius in radii.items():
        symbol = name.rstrip("123")
        images = ase.spacegroup.crystal(
            "He", [SITES[name]], spacegroup=225, cellpar=[A, A, A, 90, 90, 90]
        ).get_scaled_positions()
        offsets = images - center
        offsets = (offsets - np.rint(offsets)) * A
        for x, y, z in offsets[np.linalg.norm(offsets, axis=1) < radius]:
            lines.append(f"{symbol} {x:.8f} {y:.8f} {z:.8f}")
    path.write_text("\n".join([str(len(lines)), path.stem, *lines]) + "\n")
    return pormake.BuildingBlock(path)


@pytest.fixture(scope="module")
def blocks(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mof5")
    node = cut_out(
        folder / "zn4o_co2_6.xyz",
        CLUSTER_CENTER,
        {"Zn1": 2.5, "O1": 0.1, "O2": 3.5, "C1": 3.7, "X": 4.5},
    )
    linker = cut_out(
        folder / "phenylene.xyz",
        RING_CENTER,
        {"C2": 1.5, "C3": 1.5, "H3": 2.7, "X": 2.3},
    )
    assert node.atoms.get_chemical_formula() == "C6O13X6Zn4"
    assert linker.atoms.get_chemical_formula() == "C6H4X2"
    return node, linker


@pytest.fixture(scope="module")
def mof5(builder, database, blocks):
    node, linker = blocks
    return builder.build_by_type(
        database.get_topo("pcu") * 2, {0: node}, {(0, 0): linker}
    )


def space_group(atoms, symprec):
    cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
    return spglib.get_spacegroup(cell, symprec=symprec)


def test_composition_and_bonds(mof5):
    # Eight formula units Zn4O(C8H4O4)3.
    assert Counter(mof5.atoms.symbols) == {
        "Zn": 32,
        "O": 104,
        "C": 192,
        "H": 96,
    }
    # Per cluster 4 Zn-O(oxo), 12 Zn-O, 12 C-O and 6 C-C to the rings, per
    # linker 6 C-C and 4 C-H.
    assert len(mof5.bonds) == 8 * (4 + 12 + 12 + 6) + 24 * (6 + 4)


def test_cell_is_that_of_the_crystal(mof5):
    np.testing.assert_allclose(
        mof5.atoms.cell.cellpar(), [A, A, A, 90, 90, 90], atol=1e-3
    )


@pytest.mark.parametrize("symprec", [0.01, 0.1])
def test_space_group_is_that_of_the_crystal(mof5, symprec):
    assert space_group(mof5.atoms, symprec) == "Fm-3m (225)"


def test_every_atom_is_where_it_is_in_the_crystal(mof5, crystal):
    """Only the origin may differ: any cluster can sit at (1/4, 1/4, 1/4)."""
    found = mof5.atoms.get_scaled_positions()
    expected = crystal.get_scaled_positions()
    other_element = mof5.atoms.numbers[:, np.newaxis] != crystal.numbers

    def largest_deviation(shift):
        offsets = (found + shift)[:, np.newaxis] - expected
        distances = A * np.linalg.norm(offsets - np.rint(offsets), axis=-1)
        return (distances + 1e3 * other_element).min(axis=1).max()

    assert len(found) == len(expected) == 424
    node = mof5.info["topology"].node_indices[0]
    origin = mof5.info["topology"].atoms.get_scaled_positions()[node]
    deviations = [
        largest_deviation(np.array([x, 0.25, 0.25]) - origin)
        for x in (0.25, 0.75)
    ]
    assert min(deviations) < 0.03


def test_neighboring_clusters_are_mirror_images(mof5):
    """Reflecting a cluster across a linker gives the next cluster."""
    located = mof5.info["located_bbs"]
    for edge in resolve_edge_ends(mof5.info["topology"]):
        first, second = (
            located[node].atoms[located[node].atoms.symbols == "Zn"].positions
            - located[node].centroid
            for node in edge.nodes
        )
        axis = np.abs(edge.image @ mof5.atoms.cell[:]) + np.abs(
            located[edge.nodes[1]].centroid - located[edge.nodes[0]].centroid
        )
        flip = np.ones(3)
        flip[np.argmax(axis)] = -1
        distances = np.linalg.norm(
            (first * flip)[:, np.newaxis] - second, axis=-1
        )
        assert distances.min(axis=1).max() < 0.01
        # They are not the same cluster moved along the axis.
        distances = np.linalg.norm(first[:, np.newaxis] - second, axis=-1)
        assert distances.min(axis=1).min() > 1


def test_carboxylates_and_rings_are_coplanar(mof5):
    assert mof5.info["max_twist"] < 0.1


def test_bundled_blocks_give_the_same_symmetry(builder, database):
    framework = builder.build_by_type(
        database.get_topo("pcu") * 2,
        {0: database.get_bb("N16")},
        {(0, 0): database.get_bb("E14")},
    )
    assert space_group(framework.atoms, 0.01) == "Fm-3m (225)"
    assert framework.info["max_twist"] < 0.1


def test_direct_choice_of_orientations_is_what_makes_the_difference(
    builder, database, blocks
):
    node, linker = blocks
    framework = builder.build_by_type(
        database.get_topo("pcu") * 2,
        {0: node},
        {(0, 0): linker},
        optimize_orientation=False,
    )
    assert framework.info["max_twist"] > 10
    assert space_group(framework.atoms, 0.1) != "Fm-3m (225)"
