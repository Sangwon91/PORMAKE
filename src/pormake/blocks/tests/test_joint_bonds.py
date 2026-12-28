"""Several bonds to one neighbor in block files."""

import pickle

import pytest

import pormake as pm


@pytest.mark.parametrize("marked", [False, True])
def test_all_listed_bonds_count_only_on_request(tmp_path, marked):
    path = tmp_path / "two.xyz"
    marker = "pormake=joint-bonds" if marked else ""
    path.write_text(
        f"3\n{marker}\nO 0.8 0 0\nO -1 0 0\nX 0 1 0\n0 2 S\n2 1 S\n"
    )
    block = pm.BuildingBlock(path)
    expected = [[0, 1]] if marked else [[0]]
    assert block.holders == expected
    assert block.has_several_bonds == marked
    pickle.loads(pickle.dumps(block)).write(path)
    assert pm.BuildingBlock(path).holders == expected


def test_the_marker_needs_bonds(tmp_path):
    path = tmp_path / "missing.xyz"
    path.write_text("2\npormake=joint-bonds\nO 0 0 0\nX 0 1 0\n")
    with pytest.raises(ValueError, match="explicit list of bonds"):
        pm.BuildingBlock(path)


def test_one_metal_keeps_both_of_its_bonds_to_the_same_neighbour(tmp_path):
    path = tmp_path / "iron.xyz"
    path.write_text("2\npormake=joint-bonds\nFe 0 0 0\nX 0 1 0\n0 1 S\n0 1 S\n")
    block = pm.BuildingBlock(path).make_chiral_building_block()
    block.write(path)
    assert pm.BuildingBlock(path).holders == [[0, 0]]


@pytest.mark.parametrize("partners", ["Fe-?", "Fe-N/Fe-N"])
def test_invalid_partners_are_refused(tmp_path, partners):
    path = tmp_path / "iron.xyz"
    path.write_text(
        f"2\npormake_partners={partners}\nFe 0 0 0\nX 1 0 0\n0 1 S\n"
    )
    with pytest.raises(ValueError, match="partners"):
        pm.BuildingBlock(path)
