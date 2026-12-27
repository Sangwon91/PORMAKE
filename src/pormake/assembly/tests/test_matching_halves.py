"""Joints with the same length on both sides of the cut."""

import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from pormake.assembly.settling import settle
from pormake.assembly.tests.ring_tools import make_block, ring


def ring_and_node(tmp_path, rise):
    """Raise both ends of a ring in xy by the same distance along y."""
    linker = ring(tmp_path, "phenylene")
    linker.atoms.positions[linker.connection_point_indices, 1] += rise
    linker.atoms.translate([6.14, -rise, 0])
    atoms = []
    bonds = []
    for sign in (1, -1):
        i = len(atoms)
        atoms.extend(
            [
                ("X", sign * 4, 0, 0),
                ("C", sign * 3.25, rise, 0),
                ("O", sign * 2.6, rise + 0.8, 0.8),
                ("O", sign * 2.6, rise - 0.8, -0.8),
            ]
        )
        bonds.extend((i + 1, j) for j in (i, i + 2, i + 3))
    for axis in (1, 2):
        for sign in (1, -1):
            along = sign * np.eye(3)[axis]
            i = len(atoms)
            atoms.extend([("X", *(4 * along)), ("C", *(3.25 * along))])
            bonds.append((i, i + 1))
    node = make_block(tmp_path, "node", atoms, bonds)
    joints = [
        (0, 0, 1, 1, 0, 0, 0),
        (0, 1, 1, 0, -1, 0, 0),
        (0, 2, 0, 3, 0, 1, 0),
        (0, 4, 0, 5, 0, 0, 1),
    ]
    return node, linker, joints, np.diag([12.28, 8, 8])


def test_inclined_bonds_fix_the_plane_of_the_ring(tmp_path):
    """Two nonparallel bonds determine the turn, even with tilted neighbours."""
    node, linker, joints, cell = ring_and_node(tmp_path, 0.15)
    start = linker.copy()
    turn = Rotation.from_euler("x", 40, degrees=True).as_matrix()
    start.atoms.positions[:] = start.atoms.positions @ turn + [0.4, 0, 0]
    result = settle([node, start], joints, cell)
    positions = np.vstack([b.atoms.positions for b in result.blocks])
    target = np.vstack([b.atoms.positions for b in (node, linker)])
    np.testing.assert_allclose(pdist(positions), pdist(target), atol=1e-3)


def test_collinear_bonds_leave_the_ring_free_to_turn(tmp_path):
    """Now the planes of the two groups on the node decide the twist."""
    node, linker, joints, cell = ring_and_node(tmp_path, 0)
    start = linker.copy()
    start.atoms.translate([0.4, 0, 0])
    result = settle([node, start], joints, cell)
    positions = np.vstack([b.atoms.positions for b in result.blocks])
    target = np.vstack([b.atoms.positions for b in (node, linker)])
    assert np.max(np.abs(pdist(positions) - pdist(target))) > 0.5
