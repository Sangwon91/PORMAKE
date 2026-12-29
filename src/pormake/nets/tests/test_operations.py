"""The operations of a net form a group, whatever its cell is."""

import numpy as np
import pytest

import pormake as pm
from pormake.nets.net import NetDescription, NetEdge, NetNode
from pormake.nets.operations import NetGroup, NetSlots


def group_of(cell):
    """Return the group of ``pcu`` with the lengths and angles of a cell."""
    edges = tuple(
        NetEdge(tuple(end / 2), ((0, 0, 0), tuple(end))) for end in np.eye(3)
    )
    net = NetDescription(
        *("pcu", "P1", cell, (NetNode("1", 6, (0, 0, 0)),), edges),
        slot_types=(0, -1, -1, -1),
    )
    slots = NetSlots(pm.Topology.from_net(net))
    return NetGroup(slots.symmetry(), slots)


@pytest.mark.parametrize(
    ("cell", "order"),
    [
        ((10, 10, 10, 90, 90, 90), 48),
        ((10, 10, 12.852, 90, 90, 90), 16),
        # The differences are smaller than the tolerance of 0.2 angstrom.
        ((10.0103, 9.9896, 12.852, 90, 90, 90), 16),
        ((10.0103, 9.9896, 12.852, 90, 90.2, 90), 16),
        # Here only some of the operations that exchange a and b fit.
        ((10.0103, 9.9896, 12.852, 90, 91.113, 90), 4),
        ((9.9896, 10.0103, 12.852, 91.113, 90, 90), 4),
        # The exchanges of a and b and of b and c fit equally well, but not
        # that of a and c. None of them is better than the other.
        ((9.85, 10, 10.15, 90, 90, 90), 8),
    ],
)
def test_operations_of_nearly_symmetric_cells_are_a_group(cell, order):
    group = group_of(cell)
    assert group.order == order
    # A product that is not among the operations raises a KeyError.
    for row in group.product:
        np.testing.assert_array_equal(np.sort(row), np.arange(order))
    assert group.excess.shape == (order, order)


@pytest.mark.parametrize(
    ("steps", "repeats"),
    [
        ((0.009, 0.007, 0.006), 2),
        ((0.009, 0.009, 0.009), 1),
        ((0.009, 0.007, 0.0), 4),
        ((0.0, 0.0, 0.0), 8),
    ],
)
def test_half_cell_shifts_compose_on_a_distorted_cube(database, steps, repeats):
    """Single shifts can fit the nodes while their sums miss the tolerance."""
    net = database.get_topology("pcu") * 2
    positions = net.atoms.positions[net.node_indices]
    unit = net.atoms.cell[0, 0] / 2
    motion = np.zeros_like(positions)
    motion[:, 0] = np.rint(positions / unit) @ steps
    group = distorted_group(net, motion * unit)
    # Keep the most accurate shifts. Tied shifts must go together.
    assert group.n_t == repeats
    check_products(group)


def distorted_group(net, motion):
    """Move the edge centres with their ends to preserve the cubic graph."""
    shifts = np.zeros_like(net.atoms.positions)
    shifts[net.node_indices] = motion
    for edge in net.edge_indices:
        a, b = net.neighbor_list[edge]
        shifts[edge] = (shifts[a.index] + shifts[b.index]) / 2
    net.atoms.positions[:] += shifts
    net.calculate_properties()
    slots = NetSlots(net)
    return NetGroup(slots.symmetry(), slots)


def check_products(group):
    """Composing the actual slot permutations must give another operation."""
    images = group.slot_permutations
    known = {row.tobytes() for row in images}
    for first in images:
        assert all(first[second].tobytes() in known for second in images)


@pytest.mark.parametrize(
    ("size", "directions"),
    [
        # Two turns together would require a missing third-cell shift.
        ((3, 1, 1), [[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
        # Averaging the offset can take a node outside the tolerance.
        ((2, 2, 1), [[0, 0, 0], [1, 0, 0], [1, 0, 0], [-1, 0, 0]]),
    ],
)
def test_turns_still_compose_after_the_offset_is_refined(
    database, size, directions
):
    """The operations must map the slots and compose for either sign of the distortion."""
    for scale in (-0.009, 0.009):
        net = database.get_topology("pcu") * size
        unit = net.atoms.cell[0, 0] / size[0]
        group = distorted_group(net, np.array(directions) * scale * unit)
        check_products(group)
