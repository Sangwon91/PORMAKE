import pytest

from pormake.assembly.chirality import find_stereocenters

H, C, N, OX, F, P, CL, ZN, BR = 1, 6, 7, 8, 9, 15, 17, 30, 35


def star(center, *others):
    """Return a molecule whose first atom is bonded to all the others."""
    return [center, *others], [(0, k + 1) for k in range(len(others))]


@pytest.mark.parametrize(
    ("numbers", "bonds", "expected"),
    [
        (*star(C, H, F, CL, BR), [0]),
        (*star(C, H, H, CL, BR), []),
        (*star(C, F, CL, BR), []),
        # A connection point is a substituent like others.
        (*star(C, 0, F, CL, BR), [0]),
        # Nitrogen turns inside out easily.
        (*star(N, H, F, CL, BR), []),
        # Butan-2-ol: methyl and ethyl only differ in their next atoms.
        (
            [C, H, OX, H, C, H, H, H, C, H, H, C, H, H, H],
            [
                *[(0, 1), (0, 2), (2, 3), (0, 4), (4, 5), (4, 6), (4, 7)],
                *[(0, 8), (8, 9), (8, 10), (8, 11)],
                *[(11, 12), (11, 13), (11, 14)],
            ],
            [0],
        ),
        # The oxygen atoms of a phosphonate can change places.
        ([P, C, OX, OX, OX, ZN], [(0, 1), (0, 2), (0, 3), (0, 4), (4, 5)], []),
        ([C], [], []),
    ],
)
def test_stereocenters(numbers, bonds, expected):
    assert find_stereocenters(numbers, bonds).tolist() == expected


def test_which_oxygens_share_a_metal_does_not_fix_a_phosphorus_atom():
    numbers = [P, C, OX, OX, OX, 0, 0, 0, 0]
    bonds = [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (2, 5),
        (2, 6),
        (3, 6),
        (4, 7),
        (4, 8),
    ]
    assert not len(find_stereocenters(numbers, bonds, joint_bonds=True))
