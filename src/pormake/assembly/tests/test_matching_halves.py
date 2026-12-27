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


def test_disagreeing_half_lengths_are_not_a_midpoint_cut(tmp_path):
    """A gap can vanish even though one end gives a different length."""
    node, linker, joints, cell = ring_and_node(tmp_path, 0.15)
    # Move one carbon along its bond. All directions still agree.
    node.atoms.positions[1] += [0.0005, -0.0001, 0]
    linker.atoms.translate([0.4, 0, 0])
    result = settle([node, linker], joints, cell)
    assert result.changed
    assert not result.fixed_by_joints


def test_inclined_bonds_fix_a_volume_that_was_arbitrary(tmp_path):
    """The scale from point positions misses the directions of the bonds."""
    node, linker, joints, cell = ring_and_node(tmp_path, 0.15)
    result = settle(
        [node, linker], joints, np.diag([14, 8, 8]), keep_volume=True
    )
    assert not result.folded
    np.testing.assert_allclose(
        np.linalg.norm(result.cell, axis=1), np.diag(cell), atol=1e-4
    )


def test_overlapping_atoms_can_pass_before_the_joints_close(tmp_path):
    """A short cell puts the two side groups behind one another."""
    # X on each axis at +/- 5 fixes all three lengths at 10. Two
    # unbonded atoms 7 apart in the block then have 3 to the next copy.
    atoms = []
    bonds = []
    for axis in np.eye(3):
        for length, sign in ((4.2, 1), (4.3, -1)):
            i = len(atoms)
            atoms.extend(
                [("X", *(sign * 5 * axis)), ("C", *(sign * length * axis))]
            )
            bonds.append((i, i + 1))
    for anchor, x in ((3, -3.5), (1, 3.5)):
        for y in (-3, 3):
            for z in (-3, 3):
                bonds.append((anchor, len(atoms)))
                atoms.append(("C", x, y, z))
    block = make_block(tmp_path, "branches", atoms, bonds)
    joints = [
        (0, 0, 0, 1, 1, 0, 0),
        (0, 2, 0, 3, 0, 1, 0),
        (0, 4, 0, 5, 0, 0, 1),
    ]
    result = settle([block], joints, np.diag([6, 10, 10]))
    np.testing.assert_allclose(
        np.linalg.norm(result.cell, axis=1), 10, atol=1e-4
    )


def test_two_rigid_fits_of_stepped_rings(tmp_path):
    """Two rings span the same period. Both steps can go up or down."""
    atoms = []
    bonds = []
    rings = []
    for side in (1, -1):
        for sign in (1, -1):
            i = len(atoms)
            y = side * (5 - sign * 0.5)
            atoms.extend(
                [
                    ("X", sign * 4, y, 0),
                    ("C", sign * 3.25, y, 0),
                    ("O", sign * 2.4, y + 0.8, side * 0.8),
                    ("O", sign * 2.4, y - 0.8, -side * 0.8),
                ]
            )
            bonds.extend((i + 1, j) for j in (i, i + 2, i + 3))
        linker = ring(tmp_path, f"ring{side}", nitrogen=(1, 2, 4, 5))
        tilt = np.arcsin(np.sqrt(0.5) / 1.39)
        turn = Rotation.from_euler("z", side * tilt)
        linker.atoms.positions = turn.apply(linker.atoms.positions)
        for j, k, sign in ((0, 6, 1), (3, 7, -1)):
            linker.atoms.positions[k] = linker.atoms.positions[j] + [
                sign * 0.75,
                0,
                0,
            ]
        reach = linker.connection_points[0, 0] + 4
        # Start both pointing down. Only the upward steps keep all
        # four carboxyl groups in the planes of their rings.
        roll = Rotation.from_euler("x", -side * np.pi / 4)
        linker.atoms.positions = roll.apply(linker.atoms.positions)
        linker.atoms.translate([reach + 0.5, side * 5, -0.5])
        rings.append(linker)
    for axis in (1, 2):
        for sign in (1, -1):
            along = sign * np.eye(3)[axis]
            i = len(atoms)
            atoms.extend([("X", *(10 * along)), ("C", *(9.25 * along))])
            bonds.append((i, i + 1))
    node = make_block(tmp_path, "node", atoms, bonds)
    joints = [
        (0, 0, 1, 1, 0, 0, 0),
        (0, 1, 1, 0, -1, 0, 0),
        (0, 2, 2, 1, 0, 0, 0),
        (0, 3, 2, 0, -1, 0, 0),
        (0, 4, 0, 5, 0, 1, 0),
        (0, 6, 0, 7, 0, 0, 1),
    ]
    cell = np.diag([2 * reach, 20, 20])
    cell[0, 2] = -1
    result = settle([node, *rings], joints, cell)
    assert result.cell[0] @ result.cell[2] > 0
