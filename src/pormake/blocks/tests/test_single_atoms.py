import numpy as np
import pytest

from pormake.blocks.single_atoms import ELEMENTS, GEOMETRIES, single_atom
from pormake.database import BuildingBlockNotFoundError

# Number of connection points and the smallest angle between two of them.
SHAPES = {
    "linear": (2, 180.0),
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
    block = single_atom("Zr", geometry)
    assert block.n_connection_points == n
    assert angles(block).min() == pytest.approx(smallest, abs=0.01)
    arms = np.linalg.norm(block.connection_points, axis=1)
    assert arms == pytest.approx([1.75] * n)
    assert sorted(map(tuple, block.bonds.tolist())) == [
        (0, i) for i in range(1, n + 1)
    ]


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
    ("arguments", "message"),
    [
        (("Zn", "round"), "unknown geometry"),
        (("Xx", "cubic"), "unknown element"),
        (("X", "cubic"), "unknown element"),
        (("Og", "cubic"), "radius"),
        (("Zn", "cubic", 0), "positive"),
        (("Zn", "cubic", float("nan")), "positive"),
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
