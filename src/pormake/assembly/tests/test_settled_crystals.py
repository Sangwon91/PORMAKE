"""Compare settled zeolites and zeolitic imidazolates with their crystals.

The blocks have the usual shape of their type, not that in the crystal, and
nothing is fitted. Cells, bonds and angles come from the entries of the
Crystallography Open Database with the given numbers.
"""

from typing import NamedTuple

import numpy as np
import pytest

from pormake.assembly.settling import settle

from .settling_tools import bonds_and_angles, build, joined_blocks

ZINC, SILICON = "N_tetrahedral_Zn", "N_tetrahedral_Si"


class Crystal(NamedTuple):
    """What was measured, and how far a framework may be from it.

    The bond is the mean one (angstrom) at the tetrahedral atoms, and the
    angles (degrees) there are the smallest and the largest.
    """

    case: tuple
    cell: tuple
    bond: float
    angles: tuple
    bond_limit: float = 0.02
    angle_limit: float = 3.0


CRYSTALS = {
    # COD 4118891 and 7236367, both with an R value below 0.03. The second
    # one has cobalt on half of the metal sites. With zinc alone, the cell is
    # 17.012 long (Wong-Ng et al., Powder Diffr. 2011, 26, 234).
    "sod-imidazolate": Crystal(
        ("sod", ZINC, "E_imidazolate"), (16.830,) * 3, 1.977, (109.0, 110.4)
    ),
    "ZIF-8": Crystal(
        ("sod", ZINC, "E_2-methylimidazolate"),
        (17.099,) * 3,
        1.991,
        (109.2, 110.0),
    ),
    # COD 4133208. Its tetrahedra are flattened, although joints without any
    # strain are possible.
    "ZIF-65": Crystal(
        ("sod", ZINC, "E_2-nitroimidazolate"),
        (17.302,) * 3,
        2.018,
        (104.3, 120.5),
        bond_limit=0.03,
        angle_limit=12.0,
    ),
    # COD 4121899, with hexagonal axes.
    "ZIF-7": Crystal(
        ("sod", ZINC, "E_benzimidazolate"),
        (22.989, 22.989, 15.763),
        1.991,
        (103.6, 115.2),
    ),
    # COD 7224240, 4003210, 9013321.
    "faujasite": Crystal(
        ("fau", SILICON, "E_oxide"), (24.260,) * 3, 1.604, (108.4, 111.2)
    ),
    "LTA": Crystal(
        ("lta", SILICON, "E_oxide"), (11.857,) * 3, 1.602, (108.6, 109.8)
    ),
    "quartz": Crystal(
        ("qtz", SILICON, "E_oxide"),
        (4.913, 4.913, 5.405),
        1.608,
        (108.7, 110.3),
    ),
    # COD 1541168. With ethylene glycol in the cages the angle at oxygen is
    # 160 degrees and the bond looks short.
    "sodalite": Crystal(
        ("sod", SILICON, "E_oxide"),
        (8.827,) * 3,
        1.586,
        (109.0, 110.4),
        bond_limit=0.03,
    ),
    # The cell is COD 4115457. Bonds and angles are from a single crystal of
    # the monoclinic form, COD 1505106.
    "MFI": Crystal(
        ("mfi", SILICON, "E_oxide"),
        (20.071, 19.907, 13.385),
        1.594,
        (106.6, 111.9),
    ),
}


def settled(case):
    blocks, joints, cell = joined_blocks(build(*case))
    result = settle(blocks, joints, cell)
    return result, joints


def lengths_of(name, cell):
    """Return the cell lengths in the setting of the crystal."""
    if name == "ZIF-7":
        a, b, c = cell
        cell = np.array([a - b, b - c, (a + b + c) / 2])
    return np.linalg.norm(cell, axis=1)


@pytest.mark.parametrize("name", CRYSTALS)
def test_framework_equals_the_crystal(name):
    crystal = CRYSTALS[name]
    result, joints = settled(crystal.case)
    symbol = crystal.case[1].rpartition("_")[2]
    bonds, angles = bonds_and_angles(result.blocks, joints, result.cell, symbol)
    assert lengths_of(name, result.cell) == pytest.approx(
        crystal.cell, rel=0.02
    )
    np.testing.assert_allclose(bonds, crystal.bond, atol=crystal.bond_limit)
    assert (angles.min(), angles.max()) == pytest.approx(
        crystal.angles, abs=crystal.angle_limit
    )


@pytest.mark.parametrize(
    ("net", "volume"),
    [
        # 15.4 Si per 1000 cubic angstrom, by Diaz-Cabanas et al., Chem.
        # Commun. 1998, 1881.
        ("cha", 1000 / 15.4),
        # Cristobalite at room temperature, COD 9001578. The cell is that of
        # the more symmetric form.
        ("dia", 4.972**2 * 6.922 / 4),
    ],
)
def test_volume_equals_that_of_the_crystal(net, volume):
    """The volume of a tetrahedron, compared as a length."""
    result, joints = settled((net, SILICON, "E_oxide"))
    n_silicon = len(joints) / 4
    built = abs(np.linalg.det(result.cell)) / n_silicon
    assert built ** (1 / 3) == pytest.approx(volume ** (1 / 3), rel=0.02)
    bonds, angles = bonds_and_angles(result.blocks, joints, result.cell, "Si")
    np.testing.assert_allclose(bonds, 1.61, atol=2e-3)
    np.testing.assert_allclose(angles, 109.47, atol=1.0)


@pytest.mark.slow
def test_rho_imidazolate():
    """The cell of COD 7108644, a cobalt 2-nitroimidazolate."""
    case = ("rho", "N_tetrahedral_Co", "E_2-nitroimidazolate")
    result, joints = settled(case)
    assert result.space_group == "Im-3m"
    assert np.linalg.norm(result.cell, axis=1) == pytest.approx(
        [29.030] * 3, rel=0.01
    )
    bonds, _ = bonds_and_angles(result.blocks, joints, result.cell, "Co")
    np.testing.assert_allclose(bonds, 1.99, atol=5e-3)


def test_zni_has_a_soft_cell():
    """The joints hardly care about the ratio of c to a.

    COD 4104048 has the symmetry I4_1cd. The least strain with it is at a cell
    that is 2 % shorter along a and 3 % longer along c. In I4_1/acd, which is
    as good within the accuracy of the blocks, the cell is 2 % longer along a,
    and the distances between zinc atoms deviate half as much.
    """
    result, joints = settled(("zni", ZINC, "E_imidazolate"))
    lengths = np.linalg.norm(result.cell, axis=1)
    assert lengths == pytest.approx([23.503, 23.503, 12.461], rel=0.02)
    assert np.prod(lengths) == pytest.approx(23.503**2 * 12.461, rel=0.035)
    bonds, angles = bonds_and_angles(result.blocks, joints, result.cell, "Zn")
    np.testing.assert_allclose(bonds, 1.985, atol=0.02)
    assert (angles.min(), angles.max()) == pytest.approx((104.3, 116.3), abs=3)


@pytest.mark.slow
def test_joints_leave_dense_qtz_open():
    """Zn(mIm)2 on qtz is 13 % denser than its joints ask for.

    The crystal (doi 10.1039/D2CC04241J, 17.36 and 24.07 angstrom) forms from
    amorphous ZIF-8 and has a third less volume than that. Attraction between
    the linkers is not part of the strain, so what comes out is a more open
    form with good joints.
    """
    case = ("qtz", ZINC, "E_2-methylimidazolate", (2, 2, 2))
    result, joints = settled(case)
    bonds, angles = bonds_and_angles(result.blocks, joints, result.cell, "Zn")
    np.testing.assert_allclose(bonds, 1.99, atol=0.02)
    np.testing.assert_allclose(angles, 109.47, atol=7.0)
    assert abs(np.linalg.det(result.cell)) / 24 > 261.8
