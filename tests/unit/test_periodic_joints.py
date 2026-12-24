"""Where the ends of linkers fit on rods and sheets."""

import itertools

import numpy as np
import pytest

from pormake.periodic_joints import PORT_TOLERANCE, Linker, Sites, _Ports


def sites(points):
    """Return connection points at some places, directions do not matter."""
    n = len(points)
    zeros = np.zeros((n, 3))
    return Sites(points, zeros, zeros, zeros, np.ones(n))


@pytest.mark.parametrize("seed", range(4))
def test_every_place_for_an_end_is_found(seed):
    """Compare with a search through all combinations."""
    rng = np.random.default_rng(seed)
    lattice = np.array([[0.0, 0.0, 3.0]])
    points = rng.uniform(0, 3, size=(5, 3))
    ports = [3, 0, 4, 1]
    # One end of the linker fits to three of the ports, two in other periods.
    end = points[[4, 3, 0]] + np.array([[0], [1], [-1]]) @ lattice
    linker = Linker(sites(np.vstack([end, end + 9.0])))

    found = list(
        _Ports(sites(points), ports, lattice).placements(linker, (0, 1, 2))
    )

    def misfit(chosen, shifts):
        """Return the errors of the distances to the first, and of the last."""
        places = points[list(chosen)] + np.array(shifts) @ lattice
        return [
            abs(
                np.linalg.norm(places[a] - places[b])
                - np.linalg.norm(end[a] - end[b])
            )
            for a, b in ((0, 1), (0, 2), (1, 2))
        ]

    expected = []
    for chosen in itertools.permutations(ports, 3):
        for shifts in itertools.product(((0,), (-1,), (1,)), repeat=2):
            one, two, across = misfit(chosen, ((0,), *shifts))
            if max(one, two, across / 2) < PORT_TOLERANCE:
                expected.append((chosen, ((0,), *shifts)))
    assert found == expected
    assert ((4, 3, 0), ((0,), (1,), (-1,))) in found
