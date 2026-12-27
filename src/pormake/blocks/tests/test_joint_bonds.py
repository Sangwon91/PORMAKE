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
    pickle.loads(pickle.dumps(block)).write_xyz(path)
    assert pm.BuildingBlock(path).holders == expected
