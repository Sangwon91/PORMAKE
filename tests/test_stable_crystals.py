"""The crystal measurements must find an error even when the run continues."""

import dataclasses
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from net_tools import DATA

import pormake as pm

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def gate():
    """Import the scripts in the same way as the stable command."""
    folder = str(ROOT / ".github/scripts/stable")
    sys.path.insert(0, folder)
    import crystals

    yield crystals
    sys.path.remove(folder)
    for name in (
        "crystals",
        "sealed_sample",
        "crystal_checks",
        "crystal_accuracy",
        "larger_cells",
        "limits",
        "record",
    ):
        sys.modules.pop(name, None)


def errors(gate, result):
    """Several failures of one crystal still count only once."""
    _, values, _ = gate.summarize({("2D", "case"): result}, "seventh")
    return values["serious defects in %"] / 100


@pytest.mark.parametrize(
    "fault",
    [
        "missing bond",
        "surplus bond",
        "wrong element",
        "moved atom",
        "wrong connection in net",
        "moved atom or point",
    ],
)
def test_one_bad_answer_counts_once(gate, fault, cif):
    """Damage one answer from the zinc net while keeping its file intact."""
    import crystal_checks as checks

    parts = pm.decompose(cif)
    c = parts.crystal
    structure = checks.source(cif, parts)
    checks.distances(structure, c)
    checks.decomposition(parts)
    if fault == "missing bond":
        k = next(
            k
            for k, (i, j) in enumerate(c.bonds)
            if c.atoms.symbols[i] == c.atoms.symbols[j] == "C"
        )
        c.bonds = np.delete(c.bonds, k, axis=0)
        c.bond_images = np.delete(c.bond_images, k, axis=0)
    elif fault == "surplus bond":
        c.bonds = np.vstack((c.bonds, [0, 1]))
        c.bond_images = np.vstack((c.bond_images, [2, 0, 0]))
    elif fault == "wrong element":
        c.atoms.numbers[0] = 2
    elif fault == "moved atom":
        c.atoms.positions[0, 0] += 0.25
    elif fault == "moved atom or point":
        parts.units[0].block.atoms.positions[0, 1] += 0.2
    else:
        edges = parts.net.network.edges
        a, b, z = edges[0].cell
        edges[0] = dataclasses.replace(edges[0], cell=(a, b, z + 1))

    result = gate.Result(gate.FINITE)
    gate._attempt(result, "CIF", lambda: checks.source(cif, parts))
    gate._attempt(result, "bonds", lambda: checks.distances(structure, c))
    gate._attempt(result, "net", lambda: checks.decomposition(parts))
    assert any(fault in reason for reason in result.defects)
    result.defects.append("another failure of the same crystal")
    assert errors(gate, result) == 1


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        ("import os; os._exit(7)", "exited 7"),
        ("import time; time.sleep(20)", "time limit"),
    ],
)
def test_dead_worker_still_counts(gate, tmp_path, monkeypatch, command, reason):
    """The parent must count a hang even if the worker cannot report it."""
    monkeypatch.setattr(gate, "_memory", lambda pid: 0)
    seconds = 0.3 if reason == "time limit" else 5
    result = gate.supervise(
        [sys.executable, "-c", command], tmp_path, seconds=seconds
    )
    assert reason in result.defects[0]
    assert errors(gate, result) == 1


def test_above_memory_limit(gate, tmp_path, monkeypatch):
    """Use a simulated footprint instead of allocating gigabytes."""
    monkeypatch.setattr(gate, "_memory", lambda pid: 2)
    command = [sys.executable, "-c", "import time; time.sleep(3)"]
    result = gate.supervise(command, tmp_path, memory=1)
    assert "memory limit" in result.defects[0]
    assert errors(gate, result) == 1


def test_empty_sample_stops_measurement(gate, tmp_path):
    """No cases must never mean no defects."""
    with pytest.raises(ValueError, match="empty"):
        gate.collect([], tmp_path, "tests", 1)
    with pytest.raises(ValueError, match="empty"):
        gate.summarize({}, "known")
    assert not list(tmp_path.iterdir())


def test_the_rehearsal_holds_no_crystal_of_a_sample(gate):
    """What is looked at before the measurement must not be in it."""
    names = {
        path.stem: set(path.read_text().splitlines())
        for path in gate.SAMPLES.glob("*.txt")
    }
    for kind in ("mofs", "cofs"):
        known = names.pop(f"{kind}-development")
        assert known.isdisjoint(set().union(*names.values()))


@pytest.mark.parametrize("sample", ["third", "fourth", "fifth", "sixth"])
@pytest.mark.parametrize("flags", [[], ["--final"]])
def test_used_samples_cannot_qualify_again(
    gate, sample, flags, tmp_path, capsys
):
    """Even a formerly valid final command must stop before reading any CIF."""
    with pytest.raises(SystemExit, match="2"):
        gate.main(
            [
                "--sample",
                sample,
                "--out",
                str(tmp_path),
                "--data",
                str(tmp_path),
                *flags,
            ]
        )
    assert "invalid choice" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_documented_refusal_and_retry(gate, monkeypatch):
    """Keep both outcomes. A bare ValueError is an internal error."""
    calls = []

    def refuse(path, **options):
        """Only the advice in the first error allows another try."""
        calls.append(options)
        if not options:
            raise pm.DecompositionError(
                "ambiguous", options={"ambiguous": "accept"}
            )
        raise pm.DecompositionError("only molecules")

    monkeypatch.setattr(pm, "decompose", refuse)
    result = gate.Result()
    assert gate._decompose("unused", result) is None
    assert calls == [{}, {"ambiguous": "accept"}]
    assert len(result.refused) == 2 and errors(gate, result) == 0
    gate._attempt(result, "build", lambda: int("broken"))
    assert errors(gate, result) == 1


@pytest.mark.parametrize(
    ("lost", "expected"), [(38, 1), (39, 3900 / 3800), (-38, -1)]
)
def test_largest_loss_is_measured_per_group(gate, lost, expected):
    rows = {}
    for group, hits, total in [
        ("MOFs", 2525 - lost, 3800),
        ("COFs", 350, 647),
        ("development", 750, 1000),
    ]:
        for i in range(total):
            rows[group, str(i)] = gate.Result(accurate=i < hits)
    rows["MOFs", "3799"].refused.append("default refused")
    rows["development", "999"].defects.append("crash")
    _, values, _ = gate.summarize(rows, "known")
    assert values == {
        "known crystals": 5447,
        "serious defects in %": 100 / 5447,
        "largest loss of accuracy in points": expected,
    }
    rows.pop(("COFs", "646"))
    with pytest.raises(ValueError, match="incomplete"):
        gate.summarize(rows, "known")


def test_new_defects_count_every_file_and_report_uncertainty(gate):
    rows = {
        ("2D" if i < 594 else "3D", str(i)): gate.Result() for i in range(757)
    }
    for i in range(7):
        rows["2D", str(i)].defects.extend(["first", "second"])
    _, values, notes = gate.summarize(rows, "seventh")
    rule = gate.limits.LIMITS[1]["serious defects in %"]
    assert rule.allows(values["serious defects in %"])
    assert "7/594" in str(notes) and "0/163" in str(notes)
    rows["3D", "756"].defects.append("time limit")
    _, values, _ = gate.summarize(rows, "seventh")
    assert not rule.allows(values["serious defects in %"])
    _, _, notes = gate.summarize({("3D", "a"): gate.Result()}, "seventh")
    assert "95.0000%" in str(notes)
    _, _, notes = gate.summarize(
        {("2D", str(i)): gate.Result() for i in range(757)}, "seventh"
    )
    assert f"{1 - 0.05 ** (1 / 757):.4%}" in str(notes)


def test_a_wrong_claim_of_accuracy_counts(gate, cif):
    """Use the actual geometry of a comparison, never its reported maximum."""
    import crystal_accuracy as accuracy

    parts = pm.decompose(cif)
    check = SimpleNamespace(
        kind="own net",
        framework=parts.build(),
        max_heavy_displacement=0.0,
        reason="",
        is_reproduced=True,
    )
    proof = SimpleNamespace(checks=[[check]])
    fake = SimpleNamespace(frameworks=parts.frameworks, verify=lambda: proof)
    result = gate.Result(gate.FINITE)
    accuracy.accuracy(fake, result)
    assert result.accurate
    check.framework.atoms.positions[0, 0] += 0.2
    result = gate.Result(gate.FINITE)
    gate._attempt(result, "verify", lambda: accuracy.accuracy(fake, result))
    assert not result.accurate and errors(gate, result) == 1


def test_same_method_must_work_for_every_framework(gate, monkeypatch):
    """A mirror image or success on a different method is insufficient."""
    import crystal_accuracy as accuracy

    def check(kind, is_reproduced=True):
        """Describe a build exactly at the inclusive threshold."""
        return SimpleNamespace(
            kind=kind,
            reason="",
            is_reproduced=is_reproduced,
            max_heavy_displacement=0.5,
            framework=None,
        )

    checks = [[check("own net")], [check("ideal net"), check("own net", False)]]
    proof = SimpleNamespace(checks=checks)
    parts = SimpleNamespace(frameworks=[None, None], verify=lambda: proof)
    monkeypatch.setattr(accuracy, "maximum", lambda *_: 0.5)
    result = gate.Result()
    accuracy.accuracy(parts, result)
    assert not result.accurate
    checks[0].append(check("ideal net"))
    accuracy.accuracy(parts, result)
    assert result.accurate


def test_resume_and_trial(gate, tmp_path, monkeypatch):
    """Invalidate stale cases and keep trials out of the release check."""
    source = tmp_path / "sample.cif"
    source.write_text("a")
    out = tmp_path / "results"
    jobs = [(gate.DEVELOPMENT, source)]
    calls = []

    def run(path):
        """Record each attempt, with no need for a crystal."""
        calls.append(path.read_text())
        return gate.Result(gate.FINITE, True)

    monkeypatch.setattr(gate, "cases", lambda _: jobs)
    monkeypatch.setattr(gate, "run", run)
    monkeypatch.setattr(gate, "signature", lambda _: "one")
    monkeypatch.setattr(gate.record, "git", lambda *_: "")
    monkeypatch.setattr(gate.record, "hash_sources", lambda: "present")
    arguments = ["--out", str(out), "--data", str(tmp_path)]
    gate.main(arguments)
    with (out / "crystals.jsonl").open("ab") as stream:
        stream.write(b'{"unfinished"')
    gate.main(arguments)
    source.write_text("b")
    gate.main(arguments)
    monkeypatch.setattr(gate, "signature", lambda _: "two")
    gate.main(arguments)
    assert calls == ["a", "b", "b"]
    assert not list(out.glob("limit-*.json"))
    assert json.loads((out / "trial-2.json").read_text())["limit"] == 2


def test_by_type_bonds_even_with_same_atom_counts(gate, cif):
    """An unrelated overlap warning cannot excuse a changed bond."""
    import crystal_checks as checks

    parts = pm.decompose(cif)
    built = parts.build()
    checks.by_type(built, parts.net, [])
    symbols = built.atoms.symbols
    carbon = next(i for i, s in enumerate(symbols) if s == "C")
    zinc = next(i for i, s in enumerate(symbols) if s == "Zn")
    built.bonds[0] = [carbon, zinc]
    result = gate.Result()
    gate._attempt(
        result,
        "by type",
        lambda: checks.by_type(built, parts.net, ["Atoms overlap"]),
    )
    assert errors(gate, result) == 1
    assert "C-Zn" in result.defects[0]


@pytest.mark.parametrize("fault", ["cell", "bonds"])
def test_wrong_written_crystal(gate, tmp_path, monkeypatch, fault, cif):
    """Read the new CIF independently of the object that wrote it."""
    import crystal_checks as checks

    parts = pm.decompose(cif)
    built = parts.build()
    write = built.write_cif

    def wrong(path):
        """Change just one cell parameter or one bond image in the output."""
        write(path)
        text = path.read_text()
        if fault == "bonds":
            field = next(line for line in text.splitlines() if " 1_" in line)
            columns = field.split()
            columns[-2] = "."
            path.write_text(text.replace(field, " ".join(columns)))
            return
        field = next(
            line
            for line in text.splitlines()
            if line.startswith("_cell_length_a")
        )
        path.write_text(text.replace(field, "_cell_length_a  30.0"))

    monkeypatch.setattr(built, "write_cif", wrong)
    result = gate.Result()
    gate._attempt(
        result,
        "write",
        lambda: checks.check_output(built, tmp_path / "x.cif", []),
    )
    assert errors(gate, result) == 1
    assert "written CIF" in result.defects[0] and fault in result.defects[0]


@pytest.fixture(scope="module")
def cif(tmp_path_factory):
    """A cubic net of zinc atoms linked by linear N-C-C-N groups."""
    path = tmp_path_factory.mktemp("net") / "zinc.cif"
    positions = [[0, 0, 0]]
    for axis in np.eye(3):
        positions.extend(axis * x for x in (2, 3.2, 4.6, 5.8))
    write(path, Atoms("Zn" + "NCCN" * 3, positions, cell=[7.8] * 3, pbc=True))
    return path


def test_a_linker_next_to_other_nodes_in_a_larger_cell_is_found(gate):
    """The crystal is right, but its slots are those of another cell."""
    from crystal_checks import Difference
    from larger_cells import larger_cell

    built = pm.decompose(DATA / "crystals" / "MOF-5.cif").build()
    larger_cell(built)
    net, located = built.info["topology"], [*built.info["located_bbs"]]
    # The cell is repeated along the first axis, and so goes this edge.
    slot = next(
        slot
        for slot in net.edge_indices
        if abs(net.neighbor_list[slot][0].distance_vector[0]) > 1
    )
    linker = located[slot].copy()
    linker.atoms.positions -= net.atoms.cell.array[0]
    located[slot] = linker
    built.info["located_bbs"] = located
    with pytest.raises(Difference, match="but its edge joins"):
        larger_cell(built)


def example(symbols, positions, bonds):
    """Return a small P1 structure with explicit images."""
    atoms = Atoms(symbols, positions, cell=[16] * 3, pbc=True)
    return pm.Framework(
        atoms,
        np.array(bonds),
        ["S"] * len(bonds),
        {},
        bond_images=np.zeros((len(bonds), 3), dtype=int),
    )


@pytest.mark.parametrize(
    "fault", ["rewired", "moved", "image", "file", "short"]
)
def test_impossible_bonds(gate, tmp_path, monkeypatch, fault):
    """Keep every local neighbor count the same while breaking a bond."""
    import crystal_checks as checks

    built = example(
        "CoOCoO",
        [[0, 0, 0], [0, 2, 0], [4.3, 0, 0], [4.3, 2, 0]],
        [[0, 1], [2, 3]],
    )
    path = tmp_path / "bonds.cif"
    checks.check_output(built, path, [])
    if fault == "rewired":
        built.bonds[:] = [[0, 3], [2, 1]]
    elif fault == "moved":
        built.atoms.positions[1, 2] += 4.3
    elif fault == "short":
        built.atoms.positions[1, 1] = 1
    elif fault == "image":
        built.bond_images = np.array([[1, 0, 0], [0, 0, 0]])
    else:
        built.bond_images = None
        write_cif = built.write_cif

        def corrupt(file):
            """Alter the image in the file alone."""
            write_cif(file)
            rows = file.read_text().splitlines()
            fields = rows[-1].split()
            assert fields[-2] == "."
            fields[-2] = "1_655"
            rows[-1] = " ".join(fields)
            file.write_text("\n".join(rows) + "\n")

        monkeypatch.setattr(built, "write_cif", corrupt)
    with pytest.raises(checks.Difference, match="bond length"):
        checks.check_output(built, path, ["Atoms overlap"])
    if fault == "short":
        checks.check_output(
            built,
            path,
            [
                "Bonds between blocks have an unusual length: "
                "Co-O measures 1.00 angstrom"
            ],
        )


@pytest.fixture
def collapsed_cell(database, caplog):
    """A carbon atom bonded to its own images, one only 0.40 Å away."""

    class Compress(pm.Scaler):
        def scale(self, topology, bbs, perms, return_result=False):
            net, result = super().scale(
                topology, bbs, perms, return_result=True
            )
            factor = 0.4 / net.atoms.cell.lengths()[2]
            net.atoms.set_cell(
                net.atoms.cell.array * [1, 1, factor], scale_atoms=True
            )
            for ends in net.neighbor_list:
                for end in ends:
                    end.distance_vector[2] *= factor
            return net, result

    points = 0.76 * np.vstack([np.eye(3), -np.eye(3)])
    node = pm.BuildingBlock.from_atoms(
        Atoms("CX6", np.vstack([np.zeros(3), points])),
        "unit",
        bonds=[(0, i) for i in range(1, 7)],
    )
    with caplog.at_level(logging.WARNING):
        built = pm.Builder(scaler=Compress()).build_by_type(
            database.get_topo("pcu"), {0: node}, {(0, 0): None}
        )
    assert len(built.atoms) == 1 and built.info["min_contact"] == 0
    assert caplog.messages == pm.find_doubts(built)
    return built


def test_collapsed_cell_warns_of_possible_overlap(
    gate, collapsed_cell, tmp_path
):
    import crystal_checks as checks

    atoms = collapsed_cell.atoms
    assert checks._clashes(atoms)["C", "C"] == pytest.approx([0.4, 0.4])
    notes = pm.find_doubts(collapsed_cell)
    generic = ["The net can fold up.", "The structure is not usable."]
    for other in ([], generic, [m for m in notes if "overlap" not in m]):
        with pytest.raises(checks.Difference, match="overlap"):
            checks._overlaps(atoms, other, None, None)
    checks.check_output(collapsed_cell, tmp_path / "collapsed.cif", notes)
    [warning] = [m for m in notes if "too small for its atoms" in m]
    assert "building block unit" in warning and "not usable" in warning
    assert "may overlap" in warning and "angstrom" not in warning


def test_collapsed_cell_reports_the_short_joint(gate, collapsed_cell):
    import crystal_checks as checks

    edges = [checks.bond(i, j, s) for (i, j), s in checks.pairs(collapsed_cell)]
    notes = pm.find_doubts(collapsed_cell)
    generic = ["The net can fold up.", "The structure is not usable."]
    for other in ([], generic, [m for m in notes if "unusual length" not in m]):
        with pytest.raises(checks.Difference, match="bond length"):
            checks._lengths(collapsed_cell.atoms, edges, other)
    checks._lengths(collapsed_cell.atoms, edges, notes)
    assert any("C-C measures 0.40 angstrom" in m for m in notes)


_TEXT_CIF = """data_info
loop_
_note_id
_note_text
1 '_looks_like_a_tag'
2 'data_not_a_header'
3 'loop_'

data_crystal
_cell_length_a 9
_cell_length_b 10
_cell_length_c 11
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
'x,y,z'
'-x,-y,-z'
_publ_section_comment
;Input follows
{body}
;
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
C1 C 0.3333 0.125 0.25 1
O1 O 0 0 0 0

data_trailer
_note 'another real block'
"""


@pytest.mark.parametrize(
    "body", ["data_example", "data_example\nloop_\n_a\n_b\n1"]
)
def test_source_reads_sites_after_block_names_in_text(gate, tmp_path, body):
    """The quoted header and even a broken loop are just text.

    The real loop gives two inversion partners, without rounding 0.3333,
    and one unoccupied site. The checker must still catch a moved atom.
    """
    import crystal_checks as checks

    path = tmp_path / "example.cif"
    expected = [[0.3333, 0.125, 0.25], [0.6667, 0.875, 0.75]]
    atoms = Atoms("C2", scaled_positions=expected, cell=[9, 10, 11], pbc=True)
    parts = SimpleNamespace(
        crystal=SimpleNamespace(atoms=atoms, labels=["C1", "C1"]),
        set_aside=[
            SimpleNamespace(label="O1", symbol="", reason="empty", count=1)
        ],
        contents=[
            SimpleNamespace(
                kind="framework", atoms=(0, 1), formula="C2", count=1
            )
        ],
    )
    for indent in ("", "\n \t"):
        for newline in ("\n", "\r\n"):
            path.write_text(
                _TEXT_CIF.format(body=indent + body), newline=newline
            )
            result = checks.source(path, parts)
            np.testing.assert_allclose(result.frac_coords, expected, atol=1e-10)
    atoms.positions[1, 1] += 0.01
    with pytest.raises(checks.Difference, match="moved atom"):
        checks.source(path, parts)


@pytest.mark.parametrize(
    ("tail", "error"),
    [
        ("_details\n;open text\ndata_other\n", "unterminated CIF text"),
        ("_details\n;open text\n;bad end\n", "closing delimiter"),
        ("loop_\n_a\n_b\n1 2 3\n", "incomplete CIF loop"),
        ("loop_\n_a\n_b\n1\n", "incomplete CIF loop"),
        ("loop_\n_a\n_b\n", "incomplete CIF loop"),
    ],
)
def test_bad_text_or_loop_after_real_sites_fails(gate, tmp_path, tail, error):
    """A readable crystal must not excuse damaged text or an incomplete loop."""
    import crystal_checks as checks

    path = tmp_path / "broken.cif"
    path.write_text(_TEXT_CIF.format(body="notes") + tail)
    with pytest.raises(ValueError, match=error):
        checks.read_sites(path)


def test_source_needs_coordinates_outside_text(gate, tmp_path):
    """A quoted atom table cannot supply the missing structure."""
    import crystal_checks as checks

    path = tmp_path / "no-sites.cif"
    path.write_text(
        "data_info\n_note\n;example\ndata_x\n_atom_site_fract_x 0\n;\n"
    )
    with pytest.raises(ValueError, match="no CIF block"):
        checks.read_sites(path)


def test_no_evidence_for_omission(gate, tmp_path):
    """An intact nitrate cannot be dropped even with a matching count."""
    import crystal_checks as checks

    path = tmp_path / "nitrate.cif"
    atoms = Atoms(
        "ZnNOOO",
        [[0, 0, 0], [5, 5, 5], [6.2, 5, 5], [4.4, 6, 5], [4.4, 4, 5]],
        cell=[12] * 3,
        pbc=True,
    )
    write(path, atoms)
    crystal = SimpleNamespace(atoms=atoms[:1], labels=["Zn1"])
    parts = SimpleNamespace(
        crystal=crystal,
        set_aside=[
            SimpleNamespace(
                label=label, symbol=label[0], reason="omitted", count=1
            )
            for label in ("N1", "O1", "O2", "O3")
        ],
        contents=[
            SimpleNamespace(kind="framework", atoms=(0,), formula="Zn", count=1)
        ],
    )
    with pytest.raises(checks.Difference, match="omission"):
        checks.source(path, parts)


@pytest.mark.parametrize("kind", ["guest", "ion"])
def test_hidden_framework(gate, cif, kind):
    """A connected component with a nonzero cycle is no molecule."""
    import crystal_checks as checks

    parts = pm.decompose(cif)
    fake = SimpleNamespace(
        crystal=parts.crystal,
        set_aside=[],
        contents=[dataclasses.replace(parts.contents[0], kind=kind)],
    )
    with pytest.raises(checks.Difference, match="periodic"):
        checks.source(cif, fake)


@pytest.mark.parametrize(("symbols", "is_long"), [("SbO", 0), ("SiO", 1)])
def test_only_metals_and_antimony_have_long_bonds(gate, symbols, is_long):
    """The sixth donor of antimony is half an angstrom farther away."""
    import crystal_checks as checks

    length = 2.54 if symbols == "SbO" else 2.3
    built = example(symbols, [[0, 0, 0], [length, 0, 0]], [[0, 1]])
    a = built.atoms
    s = checks.Structure(
        a.cell.array, list(a.symbols), a.get_scaled_positions()
    )
    if is_long:
        with pytest.raises(checks.Difference, match="surplus bond"):
            checks.distances(s, built)
    else:
        checks.distances(s, built)


def test_chelating_donors_need_the_same_images(gate):
    """A metal behind two oxygen donors can be near phosphorus."""
    import crystal_checks as checks

    built = example(
        "PrPOO",
        [[0, 0, 0], [3.1, 0, 0], [2, 1.1, 0], [2, -1.1, 0]],
        [[0, 2], [0, 3], [1, 2], [1, 3]],
    )
    a = built.atoms
    s = checks.Structure(
        a.cell.array, list(a.symbols), a.get_scaled_positions()
    )
    # The oxygen at -1.1 is in the preceding cell.
    checks.distances(s, built)
    built.bonds = built.bonds[:-1]
    with pytest.raises(checks.Difference, match="missing bond"):
        checks.distances(s, built)


def test_disorder_needs_both_the_contact_and_the_warning(gate, tmp_path):
    """Only a contact at least as short in the file may be inherited."""
    import crystal_checks as checks

    def hydrogens(gap):
        """Two close hydrogen atoms bonded to different carbons."""
        return example(
            "CHHC",
            [[0, 0, 0], [1, 0, 0], [1 + gap, 0, 0], [2 + gap, 0, 0]],
            [[0, 1], [2, 3]],
        )

    built = hydrogens(0.55)
    parts = SimpleNamespace(
        warnings=[
            "One arrangement of the disordered atoms was chosen "
            "for all unit cells."
        ],
        crystal=hydrogens(0.55),
        contents=[SimpleNamespace(kind="framework", atoms=range(4))],
    )
    path = tmp_path / "contact.cif"
    checks.check_output(built, path, [], parts)
    parts.warnings = []
    with pytest.raises(checks.Difference, match="overlap"):
        checks.check_output(built, path, [], parts)
    parts.warnings = ["One arrangement of the disordered atoms was chosen."]
    parts.crystal = hydrogens(0.75)
    with pytest.raises(checks.Difference, match="overlap"):
        checks.check_output(built, path, [], parts)


@pytest.mark.parametrize("stage", ["build", "verify", "CIF", "by type 1"])
@pytest.mark.parametrize("periodic", [True, False])
def test_error_after_an_answer_is_no_refusal(gate, stage, periodic):
    """An error in the checks after a successful build must count too."""
    from pormake.rods_sheets.periodic_builder import PeriodicBuildError

    def crash():
        """Fail after the operation that could legitimately refuse."""
        raise (PeriodicBuildError if periodic else pm.DecompositionError)(
            "failed"
        )

    result = gate.Result()
    gate._attempt(result, stage, crash)
    assert errors(gate, result) == 1 and not result.refused


@pytest.mark.parametrize("problem", ["C-C", "two metals", "neighbors"])
def test_carbon_warning_is_specific(gate, problem):
    """Only a named metal may exchange a previous donor for carbon."""
    import crystal_checks as checks

    def graph(bonds):
        """Keep element totals identical for each reattachment."""
        return SimpleNamespace(atoms=Atoms("CoOCCNN"), bonds=bonds)

    original = graph([(0, 1), (2, 3), (2, 4), (3, 5)])
    piece = SimpleNamespace(cells=range(6))
    net = SimpleNamespace(
        crystal=original,
        network=SimpleNamespace(part=SimpleNamespace(piece=piece)),
    )
    warned = ["2 bonds between building blocks join Co, Fe to carbon atoms"]
    single = ["join Co to carbon atoms"]
    if problem == "C-C":
        with pytest.raises(checks.Difference, match="bonds"):
            checks.by_type(graph([(0, 1), (0, 3), (2, 4), (3, 5)]), net, single)
    elif problem == "two metals":
        checks.by_type(graph([(0, 3), (2, 3), (2, 4), (3, 5)]), net, warned)
    else:
        with pytest.raises(checks.Difference, match="neighbors"):
            checks.by_type(graph([(0, 3), (2, 3), (2, 4), (2, 5)]), net, single)


def test_changed_partners_have_to_be_named(gate):
    """Atoms may only differ by the bonds that the warning is about."""
    import crystal_checks as checks

    def graph(*bonds):
        """Two metal atoms and two cyanides."""
        bonds = [*bonds, (2, 3), (4, 5)]
        return SimpleNamespace(atoms=Atoms("FeCuCNCN"), bonds=bonds)

    piece = SimpleNamespace(cells=range(6))
    net = SimpleNamespace(
        crystal=graph((0, 2), (1, 3)),
        network=SimpleNamespace(part=SimpleNamespace(piece=piece)),
    )
    warning = (
        "Compared with the source blocks, changes in bond partners affect "
        "1 C-Cu (formerly Cu-N), 1 Fe-N (formerly C-Fe)."
    )
    turned = graph((0, 3), (1, 2))
    checks.by_type(turned, net, [warning])
    for warnings in ([], [warning.replace("Fe-N", "Fe-O")]):
        with pytest.raises(checks.Difference, match="neighbors"):
            checks.by_type(turned, net, warnings)
    with pytest.raises(checks.Difference, match="neighbors"):
        checks.by_type(graph((0, 1), (2, 5)), net, [warning])
    more = graph((0, 2), (0, 4), (1, 3), (1, 5))
    counted = (
        "Compared with the source blocks, the number of bonds changes at some "
        "joints (1 C-Fe, 1 Cu-N)."
    )
    checks.by_type(more, net, [counted])
    for warnings in ([], [warning], [counted.replace("Cu-N", "Cu-O")]):
        with pytest.raises(checks.Difference, match="neighbors"):
            checks.by_type(more, net, warnings)


@pytest.mark.parametrize("refusal", [True, False])
def test_only_a_documented_builder_error_can_refuse(gate, monkeypatch, refusal):
    """Only the periodic builder gives a documented refusal here."""
    from pormake.assembly.several_bonds import IncompatibleJoint
    from pormake.rods_sheets.periodic_builder import PeriodicBuildError

    def stop(*args):
        """Raise the exception before returning a framework."""
        if refusal:
            raise PeriodicBuildError("Choose compatible periods")
        raise IncompatibleJoint("would bond the same atoms twice")

    blocks = SimpleNamespace(topology=None, node_bbs={}, edge_bbs={})
    net = SimpleNamespace(blocks_by_type=blocks, has_rods=refusal)
    builder = pm.PeriodicBuilder if refusal else pm.Builder
    monkeypatch.setattr(builder, "build_by_type", stop)
    result = gate.Result()
    gate._attempt(
        result,
        "by type 1",
        lambda: gate._build(result, None, None, net, "by type 1"),
    )
    assert bool(result.refused) is refusal
    assert result.crashed is not refusal
    assert errors(gate, result) == int(not refusal)


@pytest.mark.parametrize("change", ["hydrogen", "supercell", "stretch"])
def test_geometry_of_a_claim(gate, change):
    """Check the heavy atoms in a common cell with a reasonable strain."""
    import crystal_accuracy as accuracy

    atoms = Atoms(
        "CNH",
        [[1, 1, 1], [2.3, 1, 1], [3.3, 1, 1]],
        cell=[12, 13, 14],
        pbc=True,
    )
    piece = SimpleNamespace(cells=dict.fromkeys(range(3), (0, 0, 0)))
    network = SimpleNamespace(
        rank=3, basis=np.eye(3), part=SimpleNamespace(piece=piece)
    )
    net = SimpleNamespace(network=network, crystal=SimpleNamespace(atoms=atoms))
    proof = atoms.copy()
    if change == "hydrogen":
        proof.positions[-1, 1] += 3.5
    elif change == "supercell":
        proof = proof.repeat((1, 2, 1))
    else:
        proof.set_cell(proof.cell.array * 1.5, scale_atoms=True)
    distance = accuracy.maximum(net, SimpleNamespace(atoms=proof), 0)
    if change == "stretch":
        assert distance > 0.5
    else:
        assert distance == pytest.approx(0, abs=1e-10)


def test_mirrored_block(gate, cif):
    """A fixed ordering of four noncoplanar points has a handedness."""
    import crystal_checks as checks

    parts = pm.decompose(cif)
    unit = parts.units[0]
    checks._turn(parts, unit)
    unit.block.atoms.positions[:, 0] *= -1
    with pytest.raises(checks.Difference, match="moved atom"):
        checks._turn(parts, unit)


@pytest.mark.parametrize("case", ["shared hydrogen", "crowded hydrogens"])
def test_disorder_can_affect_retained_hydrogens(gate, case):
    """Check both sides of the choice between incompatible positions."""
    import crystal_checks as checks

    if case == "shared hydrogen":
        labels = ("C", "H", "O")
        x = (0, 0.97, 1.81)
        kept = [1, 2]
    else:
        labels = ("C", "H", "H", "C")
        x = (0, 0.99, 2.16, 3.15)
        kept = [2, 3]
    sites = [
        (f"{symbol}{i}", symbol, [x[i] / 10, 0, 0])
        for i, symbol in enumerate(labels)
    ]
    checks._omissions(checks.Lattice.cubic(10), sites, {}, kept)


TETRAHEDRON = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])


def _dropped_from_methane(more, dropped):
    """Look for a reason why atoms of methane and others were left out."""
    import crystal_checks as checks

    points = [[0, 0, 0], *(0.63 * TETRAHEDRON), *(x for _, x in more)]
    symbols = [*"CHHHH", *(symbol for symbol, _ in more)]
    sites = [
        (f"{symbol}{i}", symbol, (np.array(x) + 5) / 10)
        for i, (symbol, x) in enumerate(zip(symbols, points, strict=True))
    ]
    kept = [i for i in range(len(sites)) if i not in dropped]
    checks._omissions(checks.Lattice.cubic(10), sites, {}, kept)


def test_a_fifth_neighbor_of_carbon_can_be_left_out(gate):
    """Nothing speaks against a hydrogen of methane until carbon has five."""
    import crystal_checks as checks

    with pytest.raises(checks.Difference, match="omission of H1"):
        _dropped_from_methane([], [1])
    _dropped_from_methane([("S", [1.98, 0, 0])], [1])
    with pytest.raises(checks.Difference, match="omission of H1"):
        _dropped_from_methane([("Zn", [2.1, 0, 0])], [1])


@pytest.mark.parametrize(("arms", "is_known"), [(3, True), (2, False)])
def test_a_nitrogen_can_hold_two_positions_of_a_molecule(gate, arms, is_known):
    """Its carbon atoms are 1.8 Å apart, so only their number is evidence."""
    import crystal_checks as checks

    turns = np.pi / 3 * np.arange(6)
    ring = np.c_[np.cos(turns), np.sin(turns), 0.5 * (-1.0) ** np.arange(6)]
    ring *= 1.45 / np.linalg.norm(ring[0])
    ring = [ring[k] for k in (0, 2, 4, 1, 3, 5)[: 2 * arms]]
    sites = [("N0", "N", np.zeros(3))] + [
        (f"C{i}", "C", point / 10) for i, point in enumerate(ring, 1)
    ]
    kept = [0, *range(1, arms + 1)]
    if is_known:
        checks._omissions(checks.Lattice.cubic(10), sites, {}, kept)
    else:
        with pytest.raises(checks.Difference, match="omission"):
            checks._omissions(checks.Lattice.cubic(10), sites, {}, kept)


@pytest.mark.parametrize(("angle", "is_known"), [(75, True), (105, False)])
def test_a_hydrogen_belongs_to_one_place_of_its_group(gate, angle, is_known):
    """A hydroxyl hydrogen cannot be 1.4 Å from the carbon next to oxygen."""
    import crystal_checks as checks

    turn = np.radians(angle)
    points = [[0, 0, 0], [1.42, 0, 0], [np.cos(turn), np.sin(turn), 0]]
    points[2] = 0.82 * np.array(points[2])
    sites = [
        (f"{symbol}{i}", symbol, np.array(point) / 10)
        for i, (symbol, point) in enumerate(zip("OCH", points, strict=True))
    ]
    if is_known:
        checks._omissions(checks.Lattice.cubic(10), sites, {}, [0, 1])
    else:
        with pytest.raises(checks.Difference, match="omission of H2"):
            checks._omissions(checks.Lattice.cubic(10), sites, {}, [0, 1])


@pytest.mark.parametrize("gap", [1.25, 1.6])
def test_a_hydrogen_leaves_with_its_distant_carbon(gate, gap):
    """The carbon is too close to another atom. The hydrogen alone is not."""
    import crystal_checks as checks

    more = [("C", [3, 0, 0]), ("C", [4, 0, 0]), ("H", [4 + gap, 0, 0])]
    if gap < 1.4:
        _dropped_from_methane(more, [6, 7])
    else:
        with pytest.raises(checks.Difference, match="omission of H7"):
            _dropped_from_methane(more, [6, 7])


@pytest.mark.parametrize(
    ("symbols", "gap", "is_known"),
    [
        ("FF", 1.3, True),
        ("OO", 1.08, True),
        ("OO", 1.21, False),
        ("SeSe", 1.95, True),
        ("SeSe", 2.3, False),
    ],
)
def test_one_of_two_positions_can_be_left_out(gate, symbols, gap, is_known):
    """Both are bonded to phosphorus. An O-O or Se-Se bond is no evidence."""
    import crystal_checks as checks

    symbol = symbols[: len(symbols) // 2]
    side = {"F": 1.55, "O": 1.5, "Se": 2.2}[symbol]
    x = np.sqrt(side**2 - gap**2 / 4)
    points = [[0, 0, 0], [x, gap / 2, 0], [x, -gap / 2, 0]]
    sites = [
        (f"{element}{i}", element, np.array(point) / 10)
        for i, (element, point) in enumerate(
            zip(["P", symbol, symbol], points, strict=True)
        )
    ]
    if is_known:
        checks._omissions(checks.Lattice.cubic(10), sites, {}, [0, 1])
    else:
        with pytest.raises(checks.Difference, match=f"omission of {symbol}2"):
            checks._omissions(checks.Lattice.cubic(10), sites, {}, [0, 1])


@pytest.mark.parametrize("neighbor", ["O", "P"])
def test_four_nonmetals_compete_for_one_oxygen(gate, neighbor):
    """A fourth nonmetal is evidence of alternatives, a metal is not."""
    import crystal_checks as checks

    lattice = checks.Lattice.cubic(10)
    symbols = ["O", "C", "C", neighbor]
    points = [[0, 0, 0], *(1.45 * TETRAHEDRON / np.sqrt(3))]
    for extra in ("Zn", "O"):
        sites = [
            (f"{s}{i}", s, np.array(p) / 10)
            for i, (s, p) in enumerate(
                zip([*symbols, extra], points, strict=True)
            )
        ]
        if extra == "Zn":
            sites[-1] = ("Zn4", "Zn", sites[-1][2] * 1.25)
            with pytest.raises(checks.Difference, match="omission"):
                checks._omissions(lattice, sites, {}, [0, 1, 2, 4])
        else:
            checks._omissions(lattice, sites, {}, [0, 1, 2, 3])
            if neighbor == "P":
                with pytest.raises(checks.Difference, match="omission of P3"):
                    checks._omissions(lattice, sites, {}, [0, 1, 2, 4])
            # The short O–O contact cannot explain a missing carbon.
            with pytest.raises(checks.Difference, match="omission of C1"):
                checks._omissions(lattice, sites, {}, [0, 2, 3])
            sites.append(("Na5", "Na", np.full(3, 0.5)))
            with pytest.raises(checks.Difference, match="omission"):
                checks._omissions(lattice, sites, {}, [5])


def test_removing_both_hydrogens_has_no_support(gate):
    """Two alternative P–O–H groups require a hydrogen on the retained O."""
    import crystal_checks as checks

    sites = [
        ("O0", "O", [0, 0, 0]),
        ("H1", "H", [0.082, 0, 0]),
        ("H2", "H", [-0.082, 0, 0]),
        ("P3", "P", [0, 0.146, 0.042]),
        ("P4", "P", [0, 0.146, -0.042]),
    ]
    lattice = checks.Lattice.cubic(10)
    checks._omissions(lattice, sites, {}, [0, 1, 3])
    with pytest.raises(checks.Difference, match="omission of H"):
        checks._omissions(lattice, sites, {}, [0, 3])


def test_two_waters_cannot_share_a_dioxygen_bond(gate):
    """O–O length alone permits a bond, two intact waters exclude it."""
    import crystal_checks as checks

    for gap, count in ((2.7, 3), (1.23, 2), (1.23, 3)):
        sites = []
        for x in (0, gap):
            for symbol, y, z in (
                ("O", 0, 0),
                ("H", 0.7, 0.5),
                ("H", -0.7, 0.5),
            )[:count]:
                sites.append(
                    (f"{symbol}{len(sites)}", symbol, np.array([x, y, z]) / 10)
                )
        if gap > 2 or count == 2:
            with pytest.raises(checks.Difference, match="omission"):
                checks._omissions(
                    checks.Lattice.cubic(10), sites, {}, range(count)
                )
        else:
            lattice = checks.Lattice.cubic(10)
            sites.append(("Na6", "Na", np.full(3, 0.5)))
            for kept in ([0, 1, 2, 6], [3, 4, 5, 6]):
                checks._omissions(lattice, sites, {}, kept)
            # Neither dropping both waters nor leaving orphan hydrogens
            # is explained by an overlap of two complete water molecules.
            for kept in ([6], [0, 1, 2, 4, 5, 6], [1, 2, 3, 4, 5, 6]):
                with pytest.raises(checks.Difference, match="omission"):
                    checks._omissions(lattice, sites, {}, kept)
            # Neither water can account for a missing coordinated metal.
            sites[-1] = ("Ca6", "Ca", [0.36, 0, 0])
            with pytest.raises(checks.Difference, match="omission of Ca6"):
                checks._omissions(lattice, sites, {}, [0, 1, 2])
            # A third water crowds the center but still needs its hydrogens.
            sites.pop()
            for symbol, y, z in (
                ("O", 0, 0),
                ("H", 0.7, 0.5),
                ("H", -0.7, 0.5),
            ):
                sites.append(
                    (
                        f"{symbol}{len(sites)}",
                        symbol,
                        np.array([-gap, y, z]) / 10,
                    )
                )
            with pytest.raises(checks.Difference, match="omission"):
                checks._omissions(lattice, sites, {}, [0, 1, 2, 4, 5, 7, 8])
            with pytest.raises(checks.Difference, match="omission of H1"):
                checks._omissions(lattice, sites, {}, [0, 2, 3, 4, 5, 6, 7, 8])


def test_a_metal_beside_a_tetravalent_carbon_needs_the_shared_donor(gate):
    """A short metal–carbon distance through F does not imply a fifth bond."""
    import crystal_checks as checks

    built = example(
        "FeCF3S",
        [
            [2.1, 0, 0],
            [0, 0, 0],
            [0.8, 1, 0],
            [0.25, -1.3, 0],
            [-0.7, 0, 1.1],
            [-1.2, 0, -1.3],
        ],
        [[0, 2], [1, 2], [1, 3], [1, 4], [1, 5]],
    )
    atoms = built.atoms
    structure = checks.Structure(
        atoms.cell.array, list(atoms.symbols), atoms.get_scaled_positions()
    )
    checks.distances(structure, built)
    # Moving F just to the side of the Fe–C line makes Fe–F–C acute.
    structure.translate_sites([2], [0, 0.1, 0], frac_coords=False)
    with pytest.raises(
        checks.Difference, match=r"missing bond (Fe0-C1|C1-Fe0)"
    ):
        checks.distances(structure, built)
    structure.translate_sites([2], [0, -0.1, 0], frac_coords=False)
    # Without a fourth substituent the same short Fe–C must still be checked.
    structure.remove_sites([5])
    built.bonds = built.bonds[:-1]
    with pytest.raises(
        checks.Difference, match=r"missing bond (Fe0-C1|C1-Fe0)"
    ):
        checks.distances(structure, built)


def test_a_five_membered_chelate_needs_both_metal_oxygen_bonds(gate):
    """The two short metal–carbon distances are diagonals of M–O–C–C–O."""
    import crystal_checks as checks

    built = example(
        "VOOCCCC",
        [
            [0, 0, 0],
            [-1.2, 1, 0],
            [1.2, 1, 0],
            [-0.7, 2.1, 0],
            [0.7, 2.1, 0],
            [-1.6, 3.3, 0],
            [1.6, 3.3, 0],
        ],
        [[0, 1], [0, 2], [1, 3], [2, 4], [3, 4], [3, 5], [4, 6]],
    )
    atoms = built.atoms
    structure = checks.Structure(
        atoms.cell.array, list(atoms.symbols), atoms.get_scaled_positions()
    )
    checks.distances(structure, built)
    # Turn one oxygen away. The C–O bond stays short but the chelate opens.
    structure.translate_sites([1], [-0.65, 0.7, 0], frac_coords=False)
    built.bonds = built.bonds[1:]
    with pytest.raises(
        checks.Difference, match=r"missing bond (V0-C|C[34]-V0)"
    ):
        checks.distances(structure, built)


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize(
    "fault", [None, "long", "bent", "open", "image", "extra"]
)
def test_an_axial_oxygen_can_close_a_germanium_chelate(gate, output, fault):
    """Only the fifth, opposing donor in an intact Ge–C–C–C–O ring qualifies."""
    import crystal_checks as checks

    symbols = "GeO4C3"
    positions = [
        [0, 0, 0],
        [0, 0, 2.4 if fault == "long" else 2.32],
        [-0.6, 0, -1.7] if fault == "bent" else [0, 0, -1.8],
        [-0.9, 1.55, 0],
        [-0.9, -1.55, 0],
        [1.9, 0, 0.3],
        [2.55, 0, 1.67],
        [1.25, 0, 2.52],
    ]
    bonds = [[1, 0], [0, 2], [0, 3], [0, 4], [0, 5], [5, 6], [6, 7]]
    if fault == "extra":
        symbols += "O"
        positions.append([0, 1.4, 1.2])
        bonds.append([0, 8])
    if fault != "open":
        bonds.append([7, 1])
    built = example(symbols, positions, bonds)
    atoms = built.atoms
    atoms.positions[1, 0] += 16
    if fault == "image":
        images = built.bond_images
        images[-1, 0] = 0
        built.bond_images = images

    def compare():
        """Check the same images before and after a build."""
        if output:
            edges = [
                checks.bond(i, j, step) for (i, j), step in checks.pairs(built)
            ]
            checks._lengths(atoms, edges, [])
        else:
            structure = checks.Structure(
                atoms.cell.array,
                list(atoms.symbols),
                atoms.get_scaled_positions(wrap=False),
            )
            checks.distances(structure, built)

    if fault:
        with pytest.raises(checks.Difference, match=r"bond.*2\.3|bond.*2\.4"):
            compare()
    else:
        compare()


@pytest.mark.parametrize("origin", [0.0, 1.73])
@pytest.mark.parametrize("periods", [1, 2])
def test_a_carbon_can_return_in_another_cell(gate, origin, periods):
    """A ring at the upper length limit closes in either description."""
    import crystal_checks as checks

    first = np.array([1.87, 0, 0.5])
    last = np.array([0, 1.3, 2.34])
    repeat = last - first
    middle = (first + last) / 2 + [0.31, 0.38, 0.05]
    unit = np.array(
        [
            [0, 0, 0],
            [0, 0, 2.34],
            [0, 0, -1.8],
            [0, 1.8, 0],
            [-0.9, -1.55, 0],
            first,
            middle,
        ]
    )
    positions = np.vstack([unit + k * repeat for k in range(periods)])
    positions[:, 2] += origin
    atoms = Atoms(
        "GeO4C2" * periods,
        positions,
        cell=[[16, 0, 0], [0, 16, 0], periods * repeat],
        pbc=True,
    )
    edges = []
    for k in range(periods):
        for a, b, step in [
            (1, 0, 0),
            (0, 2, 0),
            (0, 3, 0),
            (0, 4, 0),
            (0, 5, 0),
            (5, 6, 0),
            (6, 5, 1),
            (1, 5, 1),
        ]:
            image, next_cell = divmod(k + step, periods)
            edges.append(
                checks.bond(7 * k + a, 7 * next_cell + b, [0, 0, image])
            )
    built = SimpleNamespace(
        bonds=np.array(edges)[:, :2], bond_images=np.array(edges)[:, 2:]
    )
    structure = checks.Structure(
        atoms.cell.array,
        list(atoms.symbols),
        atoms.get_scaled_positions(wrap=False),
    )
    checks._lengths(atoms, edges, [])
    checks.distances(structure, built)


@pytest.mark.parametrize("origin", [2.0, 2.1, 2.2])
@pytest.mark.parametrize("excess", [0.0, 0.000001])
def test_the_ordinary_length_limit_is_inclusive(gate, origin, excess):
    """The same bond at the ordinary limit can round differently in a CIF."""
    import crystal_checks as checks

    length = 2.31 + excess
    atoms = Atoms(
        "GeO",
        [[3, 3, origin], [3, 3, origin + length]],
        cell=[20] * 3,
        pbc=True,
    )
    structure = checks.Structure(
        atoms.cell.array, list(atoms.symbols), atoms.get_scaled_positions()
    )
    built = SimpleNamespace(
        bonds=np.array([[0, 1]]), bond_images=np.zeros((1, 3), int)
    )
    edges = [(0, 1, 0, 0, 0)]
    if excess:
        with pytest.raises(checks.Difference, match="surplus bond"):
            checks.distances(structure, built)
        with pytest.raises(checks.Difference, match="impossible bond"):
            checks._lengths(atoms, edges, [])
    else:
        checks.distances(structure, built)
        checks._lengths(atoms, edges, [])


@pytest.mark.parametrize("translated", [False, True])
def test_a_carboxylate_diagonal_requires_the_whole_bridge(gate, translated):
    """Both C–O and both O–metal bonds must reach the indicated images."""
    import crystal_checks as checks

    # COD 4121459 (MOF-801) local O4–C1(–C2)–O6 bridge. Only the first
    # Zr is moved to create a short diagonal, with Zr–O–C at 92 degrees.
    xyz = np.array(
        [
            [-0.1930, 1.1004, -2.2348],
            [-0.3282, 1.2253, -0.1427],
            [0, 0, 0],
            [1.1468, -0.5243, 0.1302],
            [3.1874, 0.3986, 0.1985],
            [-1.1789, -0.9506, -0.0018],
        ]
    )
    bonds = np.array([(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)])
    offset = np.zeros_like(xyz, dtype=int)
    if translated:
        offset[[1, 2, 4]] = np.eye(3, dtype=int)
        bonds = bonds[:, ::-1]
    built = SimpleNamespace(
        bonds=bonds, bond_images=offset[bonds[:, 0]] - offset[bonds[:, 1]]
    )
    s = checks.Structure(
        np.eye(3) * 16, ["Zr", "O", "C", "O", "Zr", "C"], xyz / 16 + offset
    )
    checks.distances(s, built)
    for k in range(len(bonds)):
        broken = SimpleNamespace(
            bonds=np.delete(built.bonds, k, axis=0),
            bond_images=np.delete(built.bond_images, k, axis=0),
        )
        with pytest.raises(checks.Difference, match="missing bond"):
            checks.distances(s, broken)
        built.bond_images[k, 1] += 1
        with pytest.raises(checks.Difference, match="surplus bond"):
            checks.distances(s, built)
        built.bond_images[k, 1] -= 1
    collapsed = s.copy()
    collapsed.translate_sites(
        [5], -0.5 * xyz[5], frac_coords=False, to_unit_cell=False
    )
    with pytest.raises(
        checks.Difference, match=r"missing bond (Zr0-C2|C2-Zr0)"
    ):
        checks.distances(collapsed, built)
    s.translate_sites([5], [0, 0, 0.35], frac_coords=False, to_unit_cell=False)
    with pytest.raises(
        checks.Difference, match=r"missing bond (Zr0-C2|C2-Zr0)"
    ):
        checks.distances(s, built)


def test_a_cyanide_still_needs_the_metal_carbon_bond(gate):
    """COD 4124709 has Cd1–C1–N1–Cd2 along the body diagonal."""
    import crystal_checks as checks

    a = 6.301
    s = checks.Structure(
        np.eye(3) * a,
        ["Cd", "C", "N", "Cd"],
        [[v] * 3 for v in (0, 0.1923, 0.2988, 0.5)],
    )
    answer = SimpleNamespace(
        bonds=np.array([(1, 2), (2, 3)]),
        bond_images=np.zeros((2, 3), dtype=int),
    )
    with pytest.raises(
        checks.Difference, match=r"missing bond (Cd0-C1|C1-Cd0)"
    ):
        checks.distances(s, answer)


@pytest.mark.parametrize(
    "cc,mo,allowed",
    [
        (1.58, 2.06, False),
        (1.57999, 2.06, True),
        (1.5, 2.49, False),
        (1.5, 2.48999, True),
        (1.5, 1.446, True),
        (1.5, 1.44599, False),
    ],
)
def test_bridge_evidence_at_distance_boundaries(gate, cc, mo, allowed):
    """An inclusive lower limit and strict upper limits hold across images."""
    import crystal_checks as checks

    theta = np.sqrt(0.75)
    xyz = np.array(
        [
            [1.35, 0, -np.sqrt(2.06**2 - 0.1**2)],
            [1.25, 0, 0],
            [0, 0, 0],
            [-0.625, 1.25 * theta, 0],
            [-0.675, 1.35 * theta, np.sqrt(mo**2 - 0.1**2)],
            [-0.5 * cc, -theta * cc, 0],
        ]
    )
    xyz = xyz @ np.array([[0.5, -theta, 0], [theta, 0.5, 0], [0, 0, 1]])
    xyz[5] = [-cc, 0, 0]
    edges = np.array([(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)])
    for k in [0, 1, -1, 2]:
        shifts = np.zeros_like(xyz, dtype=int)
        shifts[4, 2] = shifts[5, 0] = k
        s = checks.Structure(
            np.eye(3) * 16, ["Zr", "O", "C", "O", "Zr", "C"], xyz / 16 + shifts
        )
        result = SimpleNamespace(
            bonds=edges, bond_images=shifts[edges[:, 0]] - shifts[edges[:, 1]]
        )
        if allowed:
            checks.distances(s, result)
        else:
            with pytest.raises(checks.Difference, match="missing bond"):
                checks.distances(s, result)


def test_seventh_never_takes_an_arbitrary_subset(gate, seventh_inputs, capsys):
    """An incomplete sample cannot qualify."""
    data, _, args, calls = seventh_inputs
    args.remove("--final")
    for flags in ([], ["--final", "--limit", "5"]):
        with pytest.raises(SystemExit):
            gate.main(args + flags)
        assert "complete seventh" in capsys.readouterr().err
    assert not calls
    assert not (data / "seventh.opened").exists()


@pytest.fixture
def seventh_inputs(gate, tmp_path, monkeypatch):
    """Construct a tiny sealed sample and independent comparison records."""
    import hashlib

    limits = gate.limits
    record = gate.record

    data = tmp_path / "data"
    data.mkdir()
    out = tmp_path / "results"
    out.mkdir()

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    def manifest(group, contents):
        d = data / group
        d.mkdir()
        names = sorted(sha(b) for b in contents)
        for b in contents:
            (d / (sha(b) + ".cif")).write_bytes(b)
        raw = "".join(f"{s}  {group}/{s}.cif\n" for s in names).encode()
        (data / (group + ".sha256")).write_bytes(raw)
        return sha(raw)

    contents = [b"a", b"b", b"c", b"d", b"e"]
    strata = json.dumps(
        {sha(b): 2 if b == b"a" else 3 for b in contents}
    ).encode()
    (data / "strata.json").write_bytes(strata)
    sealed = limits.Sample(5, 4, manifest("mofs", contents), sha(strata))
    monkeypatch.setattr(limits, "SEVENTH", sealed)
    monkeypatch.setattr(
        record, "git", lambda *args: "fixed" if args[0] == "rev-parse" else ""
    )
    monkeypatch.setattr(record, "hash_sources", lambda: "current")
    monkeypatch.setattr(gate, "signature", lambda *_: "one")
    for n in range(3, 9):
        record.write_outcome(
            out, n, {k: r.bound for k, r in limits.LIMITS[n].items()}
        )
    calls = []

    def run(p):
        calls.append(p.read_bytes())
        return gate.Result(
            gate.PERIODIC if p.name == "1.cif" else gate.FINITE, True
        )

    monkeypatch.setattr(gate, "run", run)
    args = [
        "--sample",
        "seventh",
        "--final",
        "--sealed",
        str(data),
        "--out",
        str(out),
    ]
    return data, out, args, calls


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "digest",
        "contents",
        "extra",
        "strata",
        "earlier",
        "failed",
        "no-check",
    ],
)
def test_seventh_stops_before_a_build(gate, seventh_inputs, fault):
    data, out, args, calls = seventh_inputs
    source = next((data / "mofs").glob("*.cif"))
    if fault == "missing":
        source.unlink()
    elif fault == "digest":
        (data / "mofs.sha256").write_text("changed")
    elif fault == "contents":
        source.write_bytes(b"other")
    elif fault == "extra":
        (data / "mofs" / "extra.cif").write_bytes(b"extra")
    elif fault == "strata":
        (data / "strata.json").write_bytes(b"other")
    else:
        p = out / "limit-6.json"
        row = json.loads(p.read_text())
        if fault == "earlier":
            row["commit"] = "older"
        elif fault == "failed":
            row["values"]["jobs that passed"] = 0
        p.write_text(json.dumps(row))
        if fault == "no-check":
            p.unlink()
    with pytest.raises(SystemExit):
        gate.main(args)
    assert not calls
    assert not (out / "limit-1.json").exists()


def test_seventh_binds_both_digests_and_closes(
    gate, seventh_inputs, monkeypatch
):
    limits = gate.limits

    _, out, args, calls = seventh_inputs
    gate.main(args)
    assert len(calls) == 5
    a = json.loads((out / "limit-1.json").read_text())
    assert a["sample"] == limits.SEVENTH.identity
    assert a["values"] == {
        "new crystals": 5,
        "three-dimensional ones": 4,
        "serious defects in %": 0,
    }
    assert not (out / "limit-2.json").exists()
    assert "Exact one-sided 95%" in str(a["notes"])
    monkeypatch.setattr(
        gate.sealed_sample,
        "snapshot",
        lambda *_: pytest.fail("reopened sample"),
    )
    with pytest.raises(SystemExit):
        gate.main(args)
    assert len(calls) == 5


def test_a_new_output_folder_cannot_reopen_the_sample(
    gate, seventh_inputs, capsys
):
    import shutil

    _, out, args, calls = seventh_inputs
    other = out.with_name("other")
    shutil.copytree(out, other)
    gate.main(args)
    args[-1] = str(other)
    with pytest.raises(SystemExit):
        gate.main(args)
    assert "already measured" in capsys.readouterr().err
    assert len(calls) == 5
    assert not (other / "crystals.jsonl").exists()


def test_only_the_interrupted_seventh_assessment_resumes(
    gate, seventh_inputs, monkeypatch
):
    """Complete records stay counted once, even after interruption."""
    _, _, args, calls = seventh_inputs
    collect = gate.collect

    def interrupt(jobs, *options):
        collect(jobs[:2], *options)
        raise KeyboardInterrupt

    monkeypatch.setattr(gate, "collect", interrupt)
    with pytest.raises(KeyboardInterrupt):
        gate.main(args)
    assert len(calls) == 2
    monkeypatch.setattr(gate, "collect", collect)
    monkeypatch.setattr(gate, "signature", lambda *_: "different")
    with pytest.raises(SystemExit):
        gate.main(args)
    assert len(calls) == 2
    monkeypatch.setattr(gate, "signature", lambda *_: "one")
    gate.main(args)
    assert len(calls) == len(set(calls)) == 5


def test_a_later_checkpoint_cannot_erase_a_defect(gate, tmp_path):
    journal = tmp_path / "crystals.jsonl"
    journal.write_text(
        "".join(
            json.dumps({"key": "same", "result": {"defects": d}}) + "\n"
            for d in (["missing bond"], [])
        )
    )
    with pytest.raises(ValueError, match="duplicate checkpoint"):
        gate._resume(journal)


def test_interrupt_keeps_all_finished_answers(gate, tmp_path, monkeypatch):
    """Stop the collector after a worker has an answer but before it is read."""
    import threading

    done = threading.Event()
    calls = []

    def run(p):
        calls.append(p)
        done.set()
        return gate.Result(gate.FINITE, defects=["missing bond"])

    def stop(_):
        assert done.wait(timeout=5)
        raise KeyboardInterrupt

    source = tmp_path / "a.cif"
    source.write_text("sample")
    jobs = [(gate.MOF, source)]
    monkeypatch.setattr(gate, "run", run)
    monkeypatch.setattr(gate, "signature", lambda _: "same")
    with monkeypatch.context() as m:
        m.setattr(gate, "as_completed", stop)
        with pytest.raises(KeyboardInterrupt):
            gate.collect(jobs, tmp_path, "seventh", 1)
    answer = gate.collect(jobs, tmp_path, "seventh", 1)
    assert calls == [source]
    assert answer[gate.MOF, source.name].defects == ["missing bond"]


def test_process_exit_releases_seventh_lock(gate, tmp_path):
    """A killed assessment must allow the same journal to resume."""
    import subprocess

    script = """import os, sys, sealed_sample
from pathlib import Path
folder=Path(sys.argv[1])
with sealed_sample.opening(folder,folder,'same'):
    os._exit(7)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(gate.__file__).parent,
        check=False,
    )
    assert result.returncode == 7
    with (
        gate.sealed_sample.opening(tmp_path, tmp_path, "same"),
        pytest.raises(OSError),
        gate.sealed_sample.opening(tmp_path, tmp_path, "same"),
    ):
        pytest.fail("concurrent writer")


@pytest.mark.parametrize("field", ["key", "name", "group"])
def test_seventh_rejects_foreign_checkpoints_before_new_work(
    gate, seventh_inputs, monkeypatch, field
):
    _, out, args, calls = seventh_inputs
    collect = gate.collect

    def interrupt(jobs, *options):
        collect(jobs[:1], *options)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(gate, "collect", interrupt)
        with pytest.raises(KeyboardInterrupt):
            gate.main(args)
    journal = out / "crystals.jsonl"
    first = json.loads(journal.read_text())
    first[field] = "another assessment"
    journal.write_text(json.dumps(first) + "\n")
    with pytest.raises(SystemExit):
        gate.main(args)
    assert len(calls) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX group interrupt")
def test_a_worker_finishes_after_control_c(gate, tmp_path):
    """Only the parent should act on Ctrl+C during a real measurement."""
    import signal

    before = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    command = """import os, signal, sys
from pathlib import Path
os.kill(os.getpid(), signal.SIGINT)
Path(sys.argv[1]).write_text('{"accurate":true}')
"""
    result = gate.supervise(
        [sys.executable, "-c", command, str(tmp_path / "result.json")],
        tmp_path,
        seconds=5,
    )
    assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == before
    assert result.accurate and not result.defects


@pytest.mark.parametrize("extra", ["limit-old-8.json", "limit-9.json"])
def test_conflicting_prerequisites_leave_the_sample_closed(
    gate, seventh_inputs, extra
):
    data, out, args, calls = seventh_inputs
    row = json.loads((out / "limit-8.json").read_bytes())
    row["values"]["time compared with the record"] = 100
    (out / extra).write_text(json.dumps(row))
    with pytest.raises(SystemExit):
        gate.main(args)
    assert not calls
    assert not (data / "seventh.opened").exists()


@pytest.mark.parametrize("sample", ["fifth", "sixth"])
def test_a_used_sample_cannot_start_again_in_an_empty_directory(
    gate, tmp_path, capsys, sample
):
    """An empty directory cannot make previously measured crystals unseen."""
    with pytest.raises(SystemExit, match="2"):
        gate.main(
            [
                "--sample",
                sample,
                "--final",
                "--data",
                str(tmp_path),
                "--sealed",
                str(tmp_path),
                "--out",
                str(tmp_path),
            ]
        )
    assert "invalid choice" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_a_complete_last_answer_without_lf_is_still_counted(gate, tmp_path):
    journal = tmp_path / "journal"
    row = {
        "key": "key",
        "result": dataclasses.asdict(gate.Result(defects=["wrong bond"])),
    }
    journal.write_bytes(json.dumps(row).encode())
    assert gate._resume(journal)["key"].defects == ["wrong bond"]
    assert journal.read_bytes().endswith(b"\n")


@pytest.mark.parametrize("change", ["empty", "replace", "drop", "erase defect"])
def test_sealed_resume_preserves_completed_work(
    gate, seventh_inputs, monkeypatch, change
):
    _, out, args, calls = seventh_inputs
    collect = gate.collect

    def stop(jobs, *options):
        collect(jobs[:2], *options)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(gate, "collect", stop)
        with pytest.raises(KeyboardInterrupt):
            gate.main(args)
    journal = out / "crystals.jsonl"
    lines = journal.read_bytes().splitlines(keepends=True)
    assert len(lines) == len(calls) == 2
    if change == "replace":
        journal.rename(out / "other")
        journal.touch()
    elif change == "empty":
        journal.write_bytes(b"")
    elif change == "drop":
        journal.write_bytes(lines[0])
    else:
        row = json.loads(lines[0])
        row["result"] = {}
        journal.write_bytes(json.dumps(row).encode() + b"\n" + lines[1])
    with pytest.raises(SystemExit):
        gate.main(args)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "unknown"},
        {"crashed": True},
        {"accurate": 1},
        {"defects": "missing"},
    ],
)
def test_incomplete_or_invalid_checkpoint_cannot_change_the_result(gate, bad):
    data = dataclasses.asdict(gate.Result())
    with pytest.raises(ValueError):
        gate._checkpoint({})
    with pytest.raises(ValueError):
        gate._checkpoint({**data, **bad})


def test_seventh_checkpoint_includes_installed_libraries(gate, monkeypatch):
    monkeypatch.setattr(
        gate.record, "git", lambda *a: "fixed" if a[0] == "rev-parse" else ""
    )
    monkeypatch.setattr(gate.record, "hash_sources", lambda: "source")
    monkeypatch.setattr(gate.metadata, "version", lambda package: "old")
    signature = gate.signature("seventh")
    monkeypatch.setattr(
        gate.metadata,
        "version",
        lambda package: "new" if package == "ase" else "old",
    )
    assert gate.signature("seventh") != signature


def test_sealed_resume_keeps_an_answer_flushed_before_the_receipt(
    gate, seventh_inputs, monkeypatch
):
    """A signal can arrive between the data write and the receipt replacement."""
    _, out, args, calls = seventh_inputs
    cls = gate.sealed_sample.Journal
    save = cls.remember

    def stop(self, data):
        if data:
            raise KeyboardInterrupt
        save(self, data)

    with monkeypatch.context() as m:
        m.setattr(cls, "remember", stop)
        with pytest.raises(KeyboardInterrupt):
            gate.main([*args, "--processes", "1"])
    gate.main(args)
    assert len(calls) == len(set(calls)) == 5
    assert len((out / "crystals.jsonl").read_bytes().splitlines()) == 5


def test_prefix_must_survive_verification_of_the_inputs(
    gate, seventh_inputs, monkeypatch
):
    """An interruption cannot open a window to lose previously counted work."""
    _, out, args, calls = seventh_inputs
    collect = gate.collect

    def stop(jobs, *options):
        collect(jobs[:1], *options)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(gate, "collect", stop)
        with pytest.raises(KeyboardInterrupt):
            gate.main(args)
    snapshot = gate.sealed_sample.snapshot

    def lose_row(*args):
        (out / "crystals.jsonl").write_bytes(b"")
        return snapshot(*args)

    monkeypatch.setattr(gate.sealed_sample, "snapshot", lose_row)
    with pytest.raises(SystemExit):
        gate.main(args)
    assert len(calls) == 1


def test_a_second_worker_cannot_record_a_prefix_with_a_hole(
    gate, seventh_inputs, monkeypatch
):
    """Keep both completed results if the first sync fails after flush."""
    import threading

    _, out, args, calls = seventh_inputs
    start = threading.Barrier(2, timeout=10)
    run = gate.run

    def together(path):
        result = run(path)
        if len(calls) <= 2:
            start.wait()
        return result

    sync = gate.os.fsync
    fail = True

    def sync_once(fd):
        nonlocal fail
        if fail:
            fail = False
            raise OSError("sync failed")
        sync(fd)

    with monkeypatch.context() as m:
        m.setattr(gate, "run", together)
        m.setattr(gate.os, "fsync", sync_once)
        with pytest.raises(SystemExit):
            gate.main([*args, "--processes", "2"])
    assert len((out / "crystals.jsonl").read_bytes().splitlines()) >= 2
    gate.main(args)
    assert len(calls) == len(set(calls)) == 5


def test_known_run_checks_lists_resumes_and_keeps_trials_separate(
    gate, tmp_path, monkeypatch
):
    """Exercise both file layouts and all three references with invented inputs."""
    import hashlib

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    data = tmp_path / "data"
    out = tmp_path / "out"
    monkeypatch.setattr(gate, "SAMPLES", tmp_path)
    monkeypatch.setattr(gate, "signature", lambda _: "fixed")
    monkeypatch.setattr(gate.record, "git", lambda *_: "")
    monkeypatch.setattr(gate.record, "hash_sources", lambda: "present")
    lists = {}
    for name in gate.limits.LISTS:
        folder = data / (
            "curated-cofs"
            if name.startswith("cofs")
            else "core-mof-2019-asr/structure_11660"
        )
        folder.mkdir(parents=True, exist_ok=True)
        source = folder / f"{name}.cif"
        source.write_bytes(name.encode())
        (tmp_path / f"{name}.txt").write_text(source.name + "\n")
        lists[name] = digest(
            f"{digest(source.read_bytes())}  {source.name}\n".encode()
        )
    retired = {}
    for folder, kind in gate.limits.RETIRED:
        root = tmp_path / folder
        (root / kind).mkdir(parents=True)
        raw = f"{folder}/{kind}".encode()
        key = digest(raw)
        (root / kind / f"{key}.cif").write_bytes(raw)
        manifest = f"{key}  {kind}/{key}.cif\n".encode()
        (root / f"{kind}.sha256").write_bytes(manifest)
        retired[folder, kind] = digest(manifest)
    monkeypatch.setattr(gate.limits, "LISTS", lists)
    monkeypatch.setattr(gate.limits, "RETIRED", retired)
    monkeypatch.setattr(
        gate.limits,
        "REFERENCE",
        {"MOFs": (3, 4), "COFs": (2, 4), "development": (1, 1)},
    )
    calls = []

    def run(path):
        calls.append(path.read_bytes())
        return gate.Result(accurate=True)

    monkeypatch.setattr(gate, "run", run)
    args = [
        "--sample",
        "known",
        "--data",
        str(data),
        "--retired",
        str(tmp_path),
        "--out",
        str(out),
    ]
    gate.main([*args, "--limit", "2"])
    assert len(calls) == 2 and (out / "trial-2.json").exists()
    assert not (out / "limit-2.json").exists()
    gate.main([*args, "--processes", "8"])
    assert len(set(calls)) == len(calls) == 9
    result = json.loads((out / "limit-2.json").read_text())
    assert result["values"]["known crystals"] == 9
    assert result["values"]["largest loss of accuracy in points"] == 0
    assert result["sample"] == gate.limits.KNOWN
    assert not (out / "crystals.jsonl").exists()
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        gate.main(args)
    assert len(calls) == 9
