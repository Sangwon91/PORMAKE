"""Many crystals become one collection of distinct blocks."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from net_tools import DATA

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


def test_bundled_blocks_have_no_file_but_the_folder_exists(library):
    """A script may open the folder before a crystal had a new block."""
    folder = library.folder / "blocks"
    assert not [*folder.iterdir()]
    assert not pm.Database(bb_dir=folder).bb_list
    assert library["N16"].is_bundled


def test_nothing_is_done_twice(library, cifs):
    before = (library.folder / "index.jsonl").read_text()
    again = Library(library.folder)
    assert again.summary() == library.summary()
    assert again.add(cifs) == {}
    assert (library.folder / "index.jsonl").read_text() == before


def test_libraries_that_were_filled_at_the_same_time_become_one(
    cifs, new_blocks, tmp_path
):
    """A block that both have found is there once, with the files of both."""
    parts = []
    for files in (
        ("a.cif", new_blocks / "p.cif"),
        (
            *("b.cif", "d.cif"),
            new_blocks / "f.cif",
        ),
    ):
        parts.append(Library(tmp_path / str(len(parts))))
        parts[-1].add([cifs / name for name in files], verify=False)
    whole = Library(tmp_path / "whole")
    assert whole.merge(parts[0]) == parts[0].entries
    assert len(whole.merge(parts[1].folder)) == 3
    assert whole.merge(parts[1]) == {}
    assert len(whole.entries) == 5
    assert {name: len(whole[name].files) for name in ("N16", "E14", "E34")} == {
        "N16": 3,
        "E14": 1,
        "E34": 1,
    }
    (new,) = (block for block in whole.blocks if not block.is_bundled)
    assert len(new.files) == 2
    assert new.path.parent.parent == whole.folder
    assert Library(whole.folder).summary() == whole.summary()
    with pytest.raises(FileNotFoundError, match="no library"):
        whole.merge(tmp_path / "nowhere")


def test_what_is_no_file_and_no_library_is_refused(tmp_path):
    library = Library(tmp_path)
    with pytest.raises(TypeError):
        library.merge(5)
    with pytest.raises(TypeError):
        library.add(5)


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
    with pytest.raises(TypeError, match="index can store"):
        library.add([source], database=pm.Database())


@pytest.fixture(scope="module")
def new_blocks(tmp_path_factory):
    """Return a folder with two crystals of a linker unlike all bundled ones."""
    folder = tmp_path_factory.mktemp("new")
    database = pm.Database()
    linker = database.get_bb("E14")
    other = linker.copy()
    # Chlorine in the place of one hydrogen atom.
    other.atoms.numbers[np.flatnonzero(other.atoms.numbers == 1)[0]] = 17
    for name, net in (("p", "pcu"), ("f", "fcu")):
        node = database.get_bb({"p": "N16", "f": "N419"}[name])
        pm.Builder().build_by_type(
            database.get_topo(net), {0: node}, {(0, 0): other}
        ).write_cif(folder / f"{name}.cif")
    return folder


def test_new_blocks_get_files_that_can_be_built_with(new_blocks, tmp_path):
    library = Library(tmp_path / "library")
    library.add(new_blocks, verify=False)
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
    assert "1 reached the time limit" in library.summary()
    assert not library.add(cifs / "a.cif", seconds=5)
    assert library.add(cifs / "a.cif", seconds=6)


def test_the_summary_tells_a_skipped_check_from_a_failed_one(cifs, tmp_path):
    library = Library(tmp_path)
    library.add(cifs / "a.cif", verify=False)
    assert "0 of 1 were rebuilt with all atoms in place, 1 not verified" in (
        library.summary()
    )


def test_files_that_failed_get_another_chance_with_wider_limits(cifs, tmp_path):
    library = Library(tmp_path)
    library.add(cifs / "a.cif", seconds=0.01)
    assert not Library(tmp_path).add(cifs / "a.cif", seconds=0.01)
    (entry,) = Library(tmp_path).add(cifs / "a.cif", seconds=60).values()
    assert entry["status"] == "done"
    assert not Library(tmp_path).add(cifs / "a.cif", seconds=120)


def test_files_read_by_another_version_are_read_again(
    cifs, tmp_path, monkeypatch, caplog
):
    Library(tmp_path).add([cifs / "a.cif", cifs / "d.cif"], verify=False)
    monkeypatch.setattr(library_module, "package_version", lambda: "99.0")
    library = Library(tmp_path)
    assert "2 files were processed with a different version of PORMAKE" in (
        library.summary()
    )

    monkeypatch.setattr(library_module.logger, "propagate", True)
    with caplog.at_level("INFO"):
        new = library.add(cifs, verify=False)

    assert len(new) == 4
    assert {entry["version"] for entry in new.values()} == {"99.0"}
    assert "2 files will be read again" in caplog.text
    assert "different version" not in library.summary()
    assert library.add(cifs, verify=False) == {}


def test_files_that_cannot_be_read_are_entered_as_failed(cifs, tmp_path):
    missing = tmp_path / "missing.cif"
    library = Library(tmp_path / "library")
    files = [missing, cifs / "a.cif"]
    library.add(files, verify=False)

    states = {name: e["status"] for name, e in library.entries.items()}
    assert states == {
        missing.as_posix(): "failed",
        files[1].as_posix(): "done",
    }
    assert "cannot be read" in library.entries[missing.as_posix()]["reason"]
    assert library.add(files, verify=False) == {}


@pytest.mark.skipif(sys.platform == "win32", reason="has no such permission")
def test_a_file_that_becomes_readable_is_read(cifs, tmp_path):
    locked = tmp_path / "locked.cif"
    locked.write_bytes((cifs / "a.cif").read_bytes())
    locked.chmod(0)
    library = Library(tmp_path / "library")
    (entry,) = library.add([locked], verify=False).values()
    assert entry["status"] == "failed"
    assert library.add([locked], verify=False) == {}

    locked.chmod(0o600)
    (entry,) = library.add([locked], verify=False).values()
    assert entry["status"] == "done"


@pytest.mark.parametrize(
    "damage",
    [
        b"[]",
        b"null",
        b'{"file": "x.cif"}',
        b'{"file": "x.cif", "status": "done", "units": [{}]}',
        '{"file": "caf\u00e9'.encode()[:-1],
    ],
)
def test_damaged_lines_do_not_lock_the_library(library, cifs, tmp_path, damage):
    whole = (library.folder / "index.jsonl").read_bytes()
    (tmp_path / "index.jsonl").write_bytes(damage + b"\n" + whole + damage)

    continued = Library(tmp_path)

    assert continued.summary() == library.summary()
    assert continued.add(cifs) == {}


@pytest.mark.parametrize("field", ["units", "nets"])
def test_an_incomplete_update_preserves_the_last_valid_entry(tmp_path, field):
    """A line of valid JSON can still lack the details of a unit or a net."""
    header = {"file": "x.cif", "options": {"verify": False}, "sha256": "a" * 64}
    previous = dict(header, status="refused", reason="only molecules")
    update = dict(header, status="done", reproduced=None, units=[], nets=[])
    update[field] = [{}]
    (tmp_path / "index.jsonl").write_text(
        json.dumps(previous) + "\n" + json.dumps(update)
    )
    assert Library(tmp_path).entries == {"x.cif": previous}


def test_files_whose_blocks_are_gone_are_read_again(cifs, tmp_path):
    library = Library(tmp_path)
    library.add(cifs / "a.cif", verify=False)
    path = tmp_path / "index.jsonl"
    path.write_text(path.read_text().replace('"block": "E14"', '"block": "-"'))

    library = Library(tmp_path)

    assert not library.entries
    assert len(library.add(cifs / "a.cif", verify=False)) == 1


@pytest.mark.parametrize(
    "option, error, text",
    [
        ({"solvnt": "remove"}, TypeError, "solvnt.*solvent"),
        ({"solvent": "none"}, ValueError, "solvent must be one of keep"),
        ({"bonds": "list"}, ValueError, "bonds must be one of auto"),
        ({"hydrogen_bonds": "yes"}, ValueError, "hydrogen_bonds must be"),
    ],
)
def test_wrong_options_are_refused_once(cifs, tmp_path, option, error, text):
    library = Library(tmp_path / "library")
    with pytest.raises(error, match=text):
        library.add(cifs, **option)
    assert not library.entries
    assert not library.folder.exists()


def test_names_differ_in_more_than_upper_and_lower_case(tmp_path):
    """Co-1.xyz and CO-1.xyz are one file on macOS and Windows."""
    ends = [[-0.7, 0.0, 0.0], [1.9, 0.0, 0.0]]
    metal = Atoms("CoX2", [[0.6, 0.0, 0.0], *ends])
    linker = Atoms("COX2", [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], *ends])
    blocks = [pm.BuildingBlock.from_atoms(a, "new") for a in (metal, linker)]
    library = Library(tmp_path)

    names = [library._keep(block, None)[0] for block in blocks]

    assert [name.lower() for name in names] == ["co-1", "co-2"]
    for block, name in zip(blocks, names, strict=True):
        assert Library(tmp_path)._keep(block, None)[0] == name
    for name, block in zip(names, blocks, strict=True):
        kept = Library(tmp_path)[name].block
        assert kept.atoms.get_chemical_formula() == (
            block.atoms.get_chemical_formula()
        )


def test_an_interruption_leaves_no_half_of_a_block(
    new_blocks, tmp_path, monkeypatch
):
    write = pm.BuildingBlock.write

    def stop_half_way(self, filename):
        write(self, filename)
        text = Path(filename).read_text(encoding="utf-8")
        Path(filename).write_text(text[: len(text) // 2], encoding="utf-8")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(pm.BuildingBlock, "write", stop_half_way)
        with pytest.raises(KeyboardInterrupt):
            Library(tmp_path).add(new_blocks, verify=False)

    library = Library(tmp_path)
    assert not library.entries
    assert len(library.add(new_blocks, verify=False)) == 2


def test_a_library_keeps_all_bonds_at_a_connection_point(tmp_path):
    library = Library(tmp_path / "library")
    library.add(DATA / "crystals" / "MFU-4-Co.cif")
    blocks = [entry.block for entry in Library(library.folder).blocks]
    assert sorted(block.n_connection_points for block in blocks) == [2, 6]
    assert all(len(g) == 3 for block in blocks for g in block.holders)
