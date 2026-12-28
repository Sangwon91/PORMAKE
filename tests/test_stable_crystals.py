"""The crystal measurements must find an error even when the run continues."""

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pormake as pm

ROOT = Path(__file__).parents[1]
CIF = ROOT / "tests/data/crystals/MOF-5.cif"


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
        "crystal_checks",
        "crystal_accuracy",
        "limits",
        "record",
    ):
        sys.modules.pop(name, None)


def errors(gate, result):
    """Measure one unknown with two reference kinds and one COF."""
    rows = {
        (gate.MOF, "case"): result,
        (gate.COF, "cof"): gate.Result(gate.FINITE),
        (gate.DEVELOPMENT, "rod"): gate.Result(gate.PERIODIC),
        (gate.DEVELOPMENT, "finite"): gate.Result(gate.FINITE),
    }
    first, _ = gate.summarize(rows, True)
    return first[1]["serious defects"]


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
def test_one_bad_answer_counts_once(gate, fault):
    """Damage one answer from MOF-5 without changing the reference file."""
    import crystal_checks as checks

    parts = pm.decompose(CIF)
    c = parts.crystal
    structure = checks.source(CIF, parts)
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
    gate._attempt(result, "CIF", lambda: checks.source(CIF, parts))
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
        gate.summarize({}, True)
    with pytest.raises(ValueError, match="empty"):
        gate.gap([], [])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("sample", ["third", "fourth"])
def test_sealed_lists_stay_closed(gate, sample, tmp_path, monkeypatch):
    """Stop before even looking up the names."""
    monkeypatch.setattr(gate, "cases", lambda _: pytest.fail("opened a sample"))
    with pytest.raises(SystemExit, match="2"):
        gate.main(
            [
                "--sample",
                sample,
                "--out",
                str(tmp_path),
                "--data",
                str(tmp_path),
            ]
        )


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
    assert gate._decompose(CIF, result) is None
    assert calls == [{}, {"ambiguous": "accept"}]
    assert len(result.refused) == 2 and errors(gate, result) == 0
    gate._attempt(result, "build", lambda: int("broken"))
    assert errors(gate, result) == 1


def test_weights_and_refusals(gate):
    """The difference is in percentage points at the unknown proportions."""
    yes = gate.Result(gate.FINITE, True)
    no = gate.Result(gate.FINITE)
    rod = gate.Result(gate.PERIODIC, True)
    refused = gate.Result(refused=["default refused"])
    # Reference rates of 1/2 and 1. Unknown rates of 1/3 and 1.
    dev = [yes, no, rod, rod]
    unknown = [yes, no, no, rod]
    assert gate.gap(unknown, dev) == pytest.approx(12.5)
    assert gate.gap([yes, no, refused, rod], dev) == pytest.approx(25)
    assert gate.gap(unknown, [*dev, refused]) == pytest.approx(0)
    notes = []
    assert gate.gap([no] * 20, [yes] + [no] * 19 + [rod], notes) == 5
    assert "95% interval" in notes[0]


def test_a_wrong_claim_of_accuracy_counts(gate):
    """Use the actual geometry of a comparison, never its reported maximum."""
    import crystal_accuracy as accuracy

    parts = pm.decompose(CIF)
    check = SimpleNamespace(
        kind="own net",
        framework=parts.build(),
        max_heavy_displacement=0.0,
        reason="",
        is_mirrored=False,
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

    def check(kind, mirrored=False):
        """Describe a build exactly at the inclusive threshold."""
        return SimpleNamespace(
            kind=kind,
            reason="",
            is_mirrored=mirrored,
            max_heavy_displacement=0.5,
            framework=None,
        )

    checks = [[check("own net")], [check("ideal net"), check("own net", True)]]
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
    for limit in (1, 2):
        trial = json.loads((out / f"trial-{limit}.json").read_text())
        assert trial["limit"] == limit


def test_by_type_bonds_even_with_same_atom_counts(gate):
    """An unrelated overlap warning cannot excuse a changed bond."""
    import crystal_checks as checks

    parts = pm.decompose(CIF)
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
def test_wrong_written_crystal(gate, tmp_path, monkeypatch, fault):
    """Read the new CIF independently of the object that wrote it."""
    import crystal_checks as checks

    parts = pm.decompose(CIF)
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
