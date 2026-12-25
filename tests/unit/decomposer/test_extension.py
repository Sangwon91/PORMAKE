"""The net of the points of extension, on shapes and on built frameworks."""

from collections import Counter

import numpy as np
import pytest

import pormake as pm
from pormake.decomposer.extension import ExtensionNet, join_nearest

NONE = np.zeros((0, 3))


def degrees(n, edges):
    """Return how many neighbors the points have, with their frequency."""
    found = Counter()
    for i, j, _ in edges:
        found[i] += 1
        found[j] += 1
    return Counter(found[i] for i in range(n))


OCTAHEDRON = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
]
CUBOCTAHEDRON = [
    p
    for a in (-1, 1)
    for b in (-1, 1)
    for p in ([a, b, 0], [a, 0, b], [0, a, b])
]


@pytest.mark.parametrize(
    "corners, n",
    [
        ([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], 2),
        ([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], 3),
        (OCTAHEDRON, 4),
        (CUBOCTAHEDRON, 4),
        ([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], 3),
    ],
    ids=["square", "tetrahedron", "octahedron", "cuboctahedron", "cube"],
)
def test_corners_of_a_polyhedron_are_joined_along_its_edges(corners, n):
    rng = np.random.default_rng(0)
    corners = np.array(corners) * 3.0
    corners += rng.uniform(-0.1, 0.1, corners.shape)
    assert degrees(len(corners), join_nearest(corners, NONE)) == {
        n: len(corners)
    }


def test_points_on_a_rod_make_a_helix_or_a_ladder():
    angles = np.radians([0, 120, 240])
    helix = np.stack(
        [2.4 * np.cos(angles), 2.4 * np.sin(angles), [0, 2.2, 4.4]], axis=1
    )
    period = np.array([[0, 0, 6.6]])
    assert sorted(join_nearest(helix, period)) == [
        (0, 1, (0,)),
        (0, 2, (-1,)),
        (1, 2, (0,)),
    ]
    ladder = np.array([[2.5, 0, 0], [-2.5, 0, 0]])
    assert degrees(2, join_nearest(ladder, np.array([[0, 0, 3.4]]))) == {3: 2}


def test_all_points_are_connected():
    rng = np.random.default_rng(3)
    for _ in range(20):
        places = rng.uniform(0, 8, (12, 3))
        reached, edges = {0}, join_nearest(places, NONE)
        for _ in places:
            for i, j, _ in edges:
                if i in reached or j in reached:
                    reached |= {i, j}
        assert len(reached) == 12


@pytest.mark.parametrize(
    "name, blocks, expected, points",
    [
        # Six carboxylates around a cluster, as in MOF-5.
        ("pcu", {0: "N16", (0, 0): "E14"}, "cab", {("point", 5): 6}),
        # Four around a paddlewheel, and rings with three arms.
        (
            "tbo",
            {0: "N10", 1: "N409"},
            None,
            {("branch", 3): 32, ("point", 3): 96},
        ),
    ],
)
def test_points_of_built_frameworks(name, blocks, expected, points):
    database = pm.Database()
    blocks = {slot: database.get_bb(block) for slot, block in blocks.items()}
    crystal = pm.Builder().build_by_type(
        database.get_topo(name), *split(blocks), max_enlarged_atoms=0
    )
    net = pm.decompose(crystal).nets()["points-of-extension"]
    assert isinstance(net, ExtensionNet)
    assert net.name == expected
    assert net.coordination == points


def split(blocks):
    """Return the blocks of nodes and those of edges."""
    nodes = {k: b for k, b in blocks.items() if isinstance(k, int)}
    return nodes, {k: b for k, b in blocks.items() if k not in nodes}


def test_points_of_extension_have_no_blocks():
    database = pm.Database()
    crystal = pm.Builder().build_by_type(
        database.get_topo("pcu"), {0: database.get_bb("N16")}
    )
    with pytest.raises(ValueError, match="names a net only"):
        pm.decompose(crystal, convention="points-of-extension")
