import numpy as np
import pytest

from pormake.assembly.edge_ends import list_joints, resolve_edge_ends

# pcu, bcu: edges between a node and its own image. dia, hxg: several edges
# between the same two nodes. tbo, she: two kinds of nodes.
NETS = ["pcu", "bcu", "dia", "hxg", "tbo", "she"]


@pytest.fixture(scope="module", params=NETS)
def topology(request, database):
    return database.get_topo(request.param)


def test_every_connection_of_every_node_is_used_once(topology):
    used = [
        (node, connection)
        for edge in resolve_edge_ends(topology)
        for node, connection in zip(edge.nodes, edge.connections, strict=True)
    ]
    expected = [
        (int(i), k)
        for i in topology.node_indices
        for k in range(len(topology.neighbor_list[i]))
    ]
    assert sorted(used) == expected


def test_connections_point_to_the_edge_and_back(topology):
    for edge in resolve_edge_ends(topology):
        ends = topology.neighbor_list[edge.slot]
        for end, node, connection in zip(
            ends, edge.nodes, edge.connections, strict=True
        ):
            there = topology.neighbor_list[node][connection]
            assert end.index == node
            assert there.index == edge.slot
            np.testing.assert_allclose(
                there.distance_vector, -end.distance_vector, atol=1e-2
            )


def test_image_leads_from_the_first_to_the_second_node(topology):
    positions = topology.atoms.positions
    cell = topology.atoms.cell[:]
    for edge in resolve_edge_ends(topology):
        first, second = topology.neighbor_list[edge.slot]
        i, j = edge.nodes
        np.testing.assert_allclose(
            positions[j] + np.array(edge.image) @ cell - positions[i],
            second.distance_vector - first.distance_vector,
            atol=1e-2,
        )


def test_an_edge_can_be_looked_up_again_by_its_ends(topology):
    slots = {edge: edge.slot for edge in resolve_edge_ends(topology)}
    assert len(slots) == len(topology.edge_indices)
    for edge in resolve_edge_ends(topology):
        assert slots[edge] == edge.slot


def test_pcu_joins_its_only_node_to_its_neighboring_images(database):
    edges = resolve_edge_ends(database.get_topo("pcu"))
    assert all(edge.nodes[0] == edge.nodes[1] for edge in edges)
    # One edge along each axis, in whichever direction.
    images = np.abs([edge.image for edge in edges])
    np.testing.assert_array_equal(
        images[np.argsort(-images @ [4, 2, 1])], np.eye(3)
    )


def test_joints_lead_from_every_linker_to_its_nodes(topology):
    """One edge is left without a linker, so its nodes meet each other."""
    edges = resolve_edge_ends(topology)
    bbs = [object()] * topology.n_slots
    bbs[edges[0].slot] = None
    permutations = [
        list(reversed(range(len(topology.neighbor_list[i]))))
        for i in range(topology.n_slots)
    ]
    joints = list_joints(edges, bbs, permutations)
    assert len(joints) == 2 * len(edges) - 1
    slot, _, other, _, image = joints[0]
    assert ((slot, other), image) == (edges[0].nodes, edges[0].image)
    # Every connection point is used once.
    used = [joint[:2] for joint in joints] + [joint[2:4] for joint in joints]
    assert sorted(used) == [
        (slot, point)
        for slot, bb in enumerate(bbs)
        if bb is not None
        for point in sorted(permutations[slot])
    ]
    for edge, (slot, point, *_), (_, _, *second) in zip(
        edges[1:], joints[1::2], joints[2::2], strict=True
    ):
        assert (slot, point) == (edge.slot, 1)
        connection = permutations[edge.nodes[1]][edge.connections[1]]
        assert second == [edge.nodes[1], connection, edge.image]
