"""Nets in which nothing repeats: molecules alone in their cell.

Such a net is no framework, but version 0.2.3 built it, and RCSR has rings and
cages that hold together only because they are interlocked.
"""

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import pormake
from pormake.nets.net import NetDescription, NetEdge, NetNode

# Fractional coordinate of the corners of a cube around the origin.
CORNER = 0.125


def cubes(space_group):
    """Return separate cubes, one at every lattice point."""
    corner = (CORNER, CORNER, CORNER)
    return pormake.Topology.from_net(
        NetDescription(
            name="cubes",
            space_group=space_group,
            cell=(4.0, 4.0, 4.0, 90.0, 90.0, 90.0),
            nodes=(NetNode("V1", 3, corner),),
            edges=(
                NetEdge(
                    (CORNER, CORNER, 0.0), (corner, (CORNER, CORNER, -CORNER))
                ),
            ),
        )
    )


@pytest.mark.parametrize("settle", [True, False])
@pytest.mark.parametrize(("space_group", "n"), [("Pm-3m", 1), ("Im-3m", 2)])
def test_cages_are_built(database, space_group, n, settle):
    """Each is one molecule, and a doubt says that the cell is not given."""
    node, linker = database.get_bb("N10"), database.get_bb("E14")
    built = pormake.Builder().build_by_type(
        cubes(space_group), {0: node}, {(0, 0): linker}, settle=settle
    )
    n_atoms = 8 * (node.n_atoms - 3) + 12 * (linker.n_atoms - 2)
    assert len(built.atoms) == n * n_atoms
    ones = np.ones(len(built.bonds))
    n_parts, parts = connected_components(
        coo_matrix((ones, built.bonds.T), shape=(n * n_atoms, n * n_atoms))
    )
    assert n_parts == n
    assert (np.bincount(parts) == n_atoms).all()
    assert built.info["max_joint_length"] < 1.6
    assert any("do not determine its volume" in d for d in built.info["doubts"])
