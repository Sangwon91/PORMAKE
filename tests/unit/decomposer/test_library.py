"""Many crystals become one collection of distinct blocks."""

import json

import numpy as np
import pytest

import pormake as pm
from pormake.decomposer import Library
from pormake.decomposer import library as library_module


def build(net, nodes, linkers):
    database = pm.Database()
    return pm.Builder().build_by_type(
        database.get_topo(net),
        {t: database.get_bb(name) for t, name in nodes.items()},
        {t: database.get_bb(name) for t, name in linkers.items()},
    )


@pytest.fixture(scope="module")
def cifs(tmp_path_factory):
    """Return a folder with four crystals, one of which consists of molecules."""
    folder = tmp_path_factory.mktemp("cifs")
    (folder / "inner").mkdir()
    build("pcu", {0: "N16"}, {(0, 0): "E14"}).write_cif(folder / "a.cif")
    build("pcu", {0: "N16"}, {(0, 0): "E34"}).write_cif(folder / "b.cif")
    build("tbo", {0: "N10", 1: "N17"}, {}).write_cif(folder / "inner" / "c.cif")
    (folder / "d.cif").write_text(
        "data_d\n_cell_length_a 9\n_cell_length_b 9\n_cell_length_c 9\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_symmetry_space_group_name_H-M 'P 1'\nloop_\n_atom_site_label\n"
        "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
        "O1 0 0 0\nH1 0.1 0 0\nH2 -0.02 0.1 0\n"
    )
    return folder


@pytest.fixture(scope="module")
def library(cifs, tmp_path_factory):
    library = Library(tmp_path_factory.mktemp("library"))
    library.add(cifs)
    return library


def test_equal_blocks_are_kept_once(library, cifs):
    assert {
        name: entry["status"] for name, entry in library.entries.items()
    } == {
        (cifs / "a.cif").as_posix(): "done",
        (cifs / "b.cif").as_posix(): "done",
        (cifs / "d.cif").as_posix(): "refused",
        (cifs / "inner/c.cif").as_posix(): "done",
    }
    assert {block.name for block in library.blocks} == {
        *("N16", "E14", "E34", "N10", "N17")
    }
    assert library.blocks[0].name == "N16"
    assert library["N16"].files == [
        (cifs / name).as_posix() for name in ("a.cif", "b.cif")
    ]
    assert "consists of molecules" in library.summary()


def test_nothing_is_done_twice(library, cifs):
    before = (library.folder / "index.jsonl").read_text()
    again = Library(library.folder)
    assert again.summary() == library.summary()
    assert again.add(cifs) == {}
    assert (library.folder / "index.jsonl").read_text() == before


def test_interrupted_work_continues(library, cifs, tmp_path):
    lines = (library.folder / "index.jsonl").read_text().splitlines()
    text = "\n".join([*lines[:2], lines[2][:40]])
    (tmp_path / "index.jsonl").write_text(text)
    continued = Library(tmp_path)
    assert len(continued.entries) == 2
    assert len(continued.add(cifs)) == 2
    assert Library(tmp_path).summary() == continued.summary()
    assert set(continued.entries) == set(library.entries)


def test_changed_files_and_options_are_read_again(cifs, tmp_path):
    source = tmp_path / "x.cif"
    source.write_bytes((cifs / "a.cif").read_bytes())
    library = Library(tmp_path / "library")
    library.add(source, verify=False)
    assert library.blocks[0].files == [source.as_posix()]
    assert library.add([source], verify=False) == {}
    assert list(library.add([source], verify=False, solvent="remove"))
    source.write_bytes((cifs / "b.cif").read_bytes())
    library.add([source], verify=False)
    assert {block.name for block in library.blocks} == {"N16", "E34"}
    assert len(library["N16"].sources) == 1
    with pytest.raises(TypeError, match="index can hold"):
        library.add([source], database=pm.Database())


def test_new_blocks_get_files_that_can_be_built_with(tmp_path):
    """A block unlike all bundled ones, found in two crystals."""
    database = pm.Database()
    linker = database.get_bb("E14")
    other = linker.copy()
    # Chlorine in the place of one hydrogen atom.
    other.atoms.numbers[np.flatnonzero(other.atoms.numbers == 1)[0]] = 17
    for name, net in (("p", "pcu"), ("f", "fcu")):
        node = database.get_bb({"p": "N16", "f": "N419"}[name])
        pm.Builder().build_by_type(
            database.get_topo(net), {0: node}, {(0, 0): other}
        ).write_cif(tmp_path / f"{name}.cif")
    library = Library(tmp_path / "library")
    library.add(tmp_path, verify=False)
    (new,) = (block for block in library.blocks if not block.is_bundled)
    assert new.name == "C6H3Cl-1"
    assert len(new.files) == 2
    assert new.path.exists()
    found = pm.Database(bb_dir=library.folder / "blocks").get_bb(new.name)
    assert found.n_connection_points == 2


def test_files_that_take_too_long_are_named(cifs, tmp_path):
    library = Library(tmp_path)
    library.add(cifs / "a.cif", seconds=0.01)
    (entry,) = library.entries.values()
    assert entry["status"] == "failed"
    assert entry["reason"] == "stopped after 0.01 seconds"
    line = (tmp_path / "index.jsonl").read_text()
    assert json.loads(line)["reason"] == entry["reason"]


def test_blocks_are_kept_if_the_time_ends_during_the_check(
    cifs, tmp_path, monkeypatch
):
    def run(worker, path, verify, options, seconds):
        # The time is over as soon as the crystal has been taken apart.
        return library_module._analyze(path, verify, options, 0.0)

    monkeypatch.setattr(library_module.BoundedWorker, "run", run)
    library = Library(tmp_path)
    library.add(cifs / "a.cif", seconds=5)

    (entry,) = library.entries.values()
    assert entry["status"] == "done"
    assert entry["reproduced"] is None
    assert len(library) == 2
    assert "for 1 the time was too short" in library.summary()
    assert not library.add(cifs / "a.cif", seconds=5)
    assert library.add(cifs / "a.cif", seconds=6)


def test_files_that_failed_get_another_chance_with_wider_limits(cifs, tmp_path):
    library = Library(tmp_path)
    library.add(cifs / "a.cif", seconds=0.01)
    assert not Library(tmp_path).add(cifs / "a.cif", seconds=0.01)
    (entry,) = Library(tmp_path).add(cifs / "a.cif", seconds=60).values()
    assert entry["status"] == "done"
    assert not Library(tmp_path).add(cifs / "a.cif", seconds=120)
