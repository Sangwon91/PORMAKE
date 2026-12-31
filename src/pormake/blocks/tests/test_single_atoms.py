import numpy as np
import pytest
from ase.data import atomic_numbers, covalent_radii

from pormake.blocks.metal_bonds import BONDS
from pormake.blocks.metals import METAL_LIKE
from pormake.blocks.single_atoms import (
    ELEMENTS,
    GEOMETRIES,
    single_atom,
    usual_arm,
)
from pormake.database import BuildingBlockNotFoundError

# Number of connection points and the smallest angle between two of them.
SHAPES = {
    "linear": (2, 180.0),
    "bischelate": (2, 180.0),
    "trigonal": (3, 120.0),
    "tetrahedral": (4, 109.47),
    "square": (4, 90.0),
    "square_pyramidal": (5, 90.0),
    "trigonal_bipyramidal": (5, 90.0),
    "octahedral": (6, 90.0),
    "trigonal_prismatic": (6, 81.79),
    "pentagonal_bipyramidal": (7, 72.0),
    "cubic": (8, 70.53),
    "square_antiprismatic": (8, 74.86),
    "tricapped_trigonal_prismatic": (9, 67.79),
    "cuboctahedral": (12, 60.0),
    "icosahedral": (12, 63.43),
}


def angles(block):
    arms = block.connection_points - block.atoms.positions[0]
    arms /= np.linalg.norm(arms, axis=1, keepdims=True)
    cosines = (arms @ arms.T)[np.triu_indices(len(arms), 1)]
    return np.degrees(np.arccos(np.clip(cosines, -1, 1)))


def test_every_geometry_is_checked():
    assert SHAPES.keys() == GEOMETRIES.keys()


@pytest.mark.parametrize("geometry", SHAPES)
def test_shape(geometry):
    n, smallest = SHAPES[geometry]
    block = single_atom("Pt", geometry)
    assert block.n_connection_points == n
    assert angles(block).min() == pytest.approx(smallest, abs=0.01)
    arms = np.linalg.norm(block.connection_points, axis=1)
    arm = 1.36 / np.sqrt(2) if geometry == "bischelate" else 1.36
    assert arms == pytest.approx([arm] * n)
    bonds = [(0, i) for i in range(1, n + 1)]
    if geometry == "bischelate":
        bonds *= 2
    assert sorted(map(tuple, block.bonds.tolist())) == sorted(bonds)


@pytest.mark.parametrize(
    ("geometry", "vertices", "n_edges"),
    [("trigonal_prismatic", 6, 9), ("square_antiprismatic", 8, 16)],
)
def test_edges_of_prisms_are_equally_long(geometry, vertices, n_edges):
    found = np.sort(angles(single_atom("Zr", geometry)))
    assert len(found) == vertices * (vertices - 1) // 2
    assert np.ptp(found[:n_edges]) < 1e-6
    assert found[n_edges] > found[0] + 5


def test_arm_can_be_given():
    block = single_atom("Cu", "square", arm=1.3)
    arms = np.linalg.norm(block.connection_points, axis=1)
    assert arms == pytest.approx([1.3] * 4)


@pytest.mark.parametrize(
    ("symbol", "geometry", "donor", "bond"),
    [
        # From articles on the crystals that the files of these nodes name.
        ("Zn", "tetrahedral", "N", 1.99),
        ("Co", "tetrahedral", "N", 1.99),
        ("Cd", "tetrahedral", "N", 2.20),
        # Sums of the radii of ions with their usual charge, and 1.36 for O2-.
        # R. D. Shannon, Acta Cryst. A32, 751 (1976).
        ("Zn", "octahedral", "O", 2.10),
        ("Mg", "octahedral", "O", 2.08),
        ("Mn", "octahedral", "O", 2.19),
        ("Al", "octahedral", "O", 1.90),
        ("Ga", "octahedral", "O", 1.98),
        ("Zr", "square_antiprismatic", "O", 2.20),
        ("Hf", "cubic", "O", 2.19),
        ("La", "square_antiprismatic", "O", 2.52),
        ("Eu", "square_antiprismatic", "O", 2.43),
        ("Yb", "square_antiprismatic", "O", 2.35),
    ],
)
def test_bonds_are_as_long_as_in_crystals(symbol, geometry, donor, bond):
    """With the radius of the linker's atom, an arm adds up to a bond."""
    arm = usual_arm(symbol, geometry)
    radius = covalent_radii[atomic_numbers[donor]]
    assert arm + radius == pytest.approx(bond, abs=0.06)


def test_measured_bonds_are_those_of_metal_atoms():
    """Errors of a file or a bond to something else would stick out."""
    for symbol, shapes in BONDS.items():
        assert symbol in METAL_LIKE
        assert shapes.keys() <= GEOMETRIES.keys()
        radius = covalent_radii[atomic_numbers[symbol]]
        for geometry, bonds in shapes.items():
            assert any(bonds)
            assert abs(usual_arm(symbol, geometry) - radius) < 0.4
            both = [
                bond - covalent_radii[atomic_numbers[donor]]
                for donor, bond in zip("NO", bonds, strict=True)
                if bond is not None
            ]
            assert np.ptp(both) < 0.2, (symbol, geometry)


def test_arm_without_a_measured_bond():
    # The same number of neighbors comes first, then the closest one.
    assert "cubic" not in BONDS["Zr"] and "tetrahedral" not in BONDS["Zr"]
    assert usual_arm("Zr", "cubic") == usual_arm("Zr", "square_antiprismatic")
    assert usual_arm("Zr", "tetrahedral") == usual_arm("Zr", "octahedral")
    # Nothing is known about platinum but its radius.
    assert "Pt" not in BONDS
    assert usual_arm("Pt", "square") == pytest.approx(1.36)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("Zn", "round"), "unknown geometry"),
        (("Xx", "cubic"), "unknown element"),
        (("X", "cubic"), "unknown element"),
        (("Og", "cubic"), "radius"),
        (("Zn", "cubic", 0), "positive"),
        (("Zn", "cubic", float("nan")), "positive"),
        (("Zn", "cubic", float("inf")), "positive"),
    ],
)
def test_what_cannot_be_made_is_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        single_atom(*arguments)


class TestDatabase:
    def test_name_describes_a_node(self, database):
        block = database.get_building_block("N_square_pyramidal_Cu")
        assert block.name == "N_square_pyramidal_Cu"
        assert block.atoms.get_chemical_formula() == "CuX5"

    def test_file_comes_first(self, database):
        """The bond in crystals is known for these."""
        block = database.get_building_block("N_tetrahedral_Zn")
        arms = np.linalg.norm(block.connection_points, axis=1)
        assert arms == pytest.approx([1.28] * 4, abs=1e-3)

    @pytest.mark.parametrize("symbol", ELEMENTS)
    def test_every_element_with_a_radius_is_known(self, database, symbol):
        """The radius of Pa is what ASE gives the elements without one."""
        name = f"N_cubic_{symbol}"
        assert database.get_building_block(name).name == name

    @pytest.mark.parametrize(
        "name",
        ["N_cubic_Xy", "N_cubic_X", "N_cubic_Og", "N_round_Fe", "N_cubic"],
    )
    def test_other_names_are_unknown(self, database, name):
        with pytest.raises(BuildingBlockNotFoundError):
            database.get_building_block(name)


def test_the_help_names_every_geometry():
    """The table is not public, so its names must be in the text."""
    for name in GEOMETRIES:
        assert f'``"{name}"``' in single_atom.__doc__
