"""The speed record and the Handbook are independent of the candidate."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.fixture
def materials(monkeypatch):
    """Import the same scripts as the measurement command."""
    monkeypatch.syspath_prepend(str(ROOT / ".github/scripts/stable"))
    import materials

    return materials


def test_recipes_and_lengths_match_the_handbook(materials):
    """Read the crystal column, carrying over the two 'same blocks' entries."""
    page = (ROOT / "docs/handbook/verification.md").read_text("utf-8")
    table = (
        page.split("## Check a build by hand")[1]
        .split("| --- | --- | --- | --- |\n")[1]
        .split("\n\n")[0]
    )
    expected = {}
    for row in table.splitlines():
        _, name, recipe, _, lengths, _ = map(str.strip, row.split("|"))
        net, *given = re.findall(r"`([^`]+)`", recipe)
        if given:
            blocks = given
        else:
            assert "the same blocks" in recipe
        values = tuple(map(float, lengths.split(" (")[0].split(", ")))
        expected[name] = (
            net,
            tuple(b for b in blocks if b.startswith("N")),
            next((b for b in blocks if b.startswith("E")), None),
            values,
        )
    assert len(expected) == 10
    assert expected == materials.MATERIALS
    assert set(
        json.loads(materials.SPEED.read_text("utf-8"))["materials"]
    ) == set(expected)


@pytest.mark.parametrize(
    ("lengths", "cell", "error"),
    [
        ((10,), [10.2] * 3 + [90] * 3, 2),
        ((10,), [10, 10.01, 10, 90, 90, 90], 100),
        ((10, 12), [10, 10, 12, 90, 90, 90], 100),
        ((10, 12), [10, 10, 12.36, 90, 90, 120], 3),
    ],
)
def test_cell_errors(materials, lengths, cell, error):
    """Distinguish wrong lengths from a wrong crystal system."""
    assert materials.cell_error(lengths, cell) == pytest.approx(error)


@pytest.mark.parametrize("metric", ["time", "memory"])
def test_cost_increase_in_one_material(materials, metric):
    """One doubling matters even if all other builds are faster."""
    reference = {
        name: {"time": 2, "memory": 100, "import_time": 1}
        for name in materials.MATERIALS
    }
    current = {
        name: {"time": 1, "memory": 50, "import_time": 1} for name in reference
    }
    current["MOF-5"][metric] = 2 * reference["MOF-5"][metric]
    assert (
        materials.ratios(current, reference)[
            f"{metric} compared with the record"
        ]
        == 2
    )


def test_other_processor_is_refused(materials):
    """Even another model with the same instruction set cannot be used."""
    with pytest.raises(ValueError, match="record"):
        materials.reference("a different processor")


def test_failed_repeat_and_outlier(materials):
    """A crash reduces the count. One time outlier leaves the median alone."""
    row = {
        "time": 1,
        "memory": 100,
        "import_time": 99,
        "import_memory": 200,
        "cell": [25.82] * 3 + [90] * 3,
    }
    names = ["MOF-5", "HKUST-1"]
    rows = {
        f"{i} {name}": row for name in names for i in range(materials.REPEATS)
    }
    rows["1 MOF-5"] = {**row, "time": 80}
    rows["2 HKUST-1"] = {"error": "crash"}
    costs, errors, notes = materials.summarize(names, rows)
    assert list(costs) == list(errors) == ["MOF-5"]
    assert costs["MOF-5"]["time"] == 1
    assert materials.ratios(costs, costs)["slowest build in seconds"] == 1
    assert "crash" in notes[0]


def test_import_can_be_the_slowest_step(materials):
    """A regression in startup alone must raise the time ratio."""
    base = {"Quartz": {"time": 1, "import_time": 2, "memory": 100}}
    now = {"Quartz": {**base["Quartz"], "import_time": 4}}
    assert materials.ratios(now, base)["time compared with the record"] == 2


def test_import_peak_is_part_of_memory(materials, monkeypatch):
    """A prior spike must never be subtracted from the process peak."""
    from types import SimpleNamespace

    import ase

    import pormake as pm

    fake = SimpleNamespace(atoms=ase.Atoms(cell=[10] * 3))
    # This test shares its interpreter with tests of the library's messages.
    monkeypatch.setattr(pm.log, "disable_print", lambda: None)
    monkeypatch.setattr(materials, "build", lambda material: fake)
    monkeypatch.setitem(
        materials.sys.modules,
        "resource",
        SimpleNamespace(
            RUSAGE_SELF=0,
            getrusage=lambda _: SimpleNamespace(ru_maxrss=150 * 2**20),
        ),
    )
    monkeypatch.setattr(materials.sys, "platform", "darwin")
    assert materials.measure("Quartz")["memory"] == 150 * 2**20
