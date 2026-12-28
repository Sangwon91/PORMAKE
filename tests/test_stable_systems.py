"""The reproducibility check must retain atom indices and periodic bonds."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import ase
import numpy as np
import pytest

import pormake as pm

ROOT = Path(__file__).parents[1]
CHANGED = "structures with other atoms or bonds"
LENGTH = "largest difference of a cell length in Å"


@pytest.fixture
def systems(monkeypatch):
    """Load the scripts as the command does."""
    monkeypatch.syspath_prepend(str(ROOT / ".github/scripts/stable"))
    import systems

    return systems


def framework(image=1, shift=0, reverse=False):
    """Make a bond across the cell and optionally move its second atom."""
    atoms = ase.Atoms(
        "CO",
        cell=[10] * 3,
        pbc=True,
        scaled_positions=[[0.9, 0, 0], [0.04 + shift, 0, 0]],
    )
    bond = [1, 0] if reverse else [0, 1]
    dx = shift - image if reverse else image - shift
    return pm.Framework(
        atoms, np.array([bond]), ["S"], {}, wrap=False, bond_images=[[dx, 0, 0]]
    )


def run(snapshot):
    """Give one structure a system and a name."""
    return {"environment": {"os": "Linux"}, "structures": {"a": snapshot}}


def test_fixed_suite(systems):
    """Every indexed combination was known to work at selection time."""
    from pormake.blocks.periodic_index import periodic_block_index

    names = systems.cases()
    assert len(names) == len(set(names)) >= 135
    assert sum(n.endswith(".cif") for n in names) == 35
    index = periodic_block_index()
    for name in names:
        if name.endswith(" periodic"):
            net, node, edge, _ = name.split()
            assert (net, edge) in index[node].combinations


def test_rewrapping_and_reversing_bonds(systems):
    """The image follows an atom shifted by several cells."""
    a = systems.snapshot(framework())
    b = systems.snapshot(framework(shift=-3, reverse=True))
    assert a["bonds"] == b["bonds"] == [[0, 1, 1, 0, 0, "S"]]
    changes, length, distance = systems.differences(a, b)
    assert not changes and length == 0 and distance < 1e-12


@pytest.mark.parametrize(
    "fault", ["image", "lost bond", "order", "missing", "crash", "system"]
)
def test_one_structure_counts_once(systems, fault):
    """Two disagreeing pairs or a failed environment cost one structure."""
    a = systems.snapshot(framework())
    b = deepcopy(a)
    other = run(b)
    if fault == "image":
        other = run(systems.snapshot(framework(image=0)))
    elif fault == "lost bond":
        b["bonds"].clear()
    elif fault == "order":
        b["elements"].reverse()
    elif fault == "missing":
        other["structures"].clear()
    elif fault == "crash":
        other = run({"error": "crash"})
    else:
        other = {"error": "installation failed"}
    values, notes = systems.compare(
        {"one": run(a), "two": other, "three": run(a)}, ["a"]
    )
    assert values[CHANGED] == 1
    assert values["environments"] == 1
    assert any("two" in n and "a in" in n for n in notes)


def test_all_pairs_and_displacement(systems):
    """The largest difference can be between the last two files."""
    a = systems.snapshot(framework())
    b, c = deepcopy(a), deepcopy(a)
    b["cell"][1] += 0.0008
    c["cell"][1] -= 0.0008
    b["positions"][0][0] = 0.1
    values, notes = systems.compare(
        {"A": run(a), "B": run(b), "C": run(c)}, ["a"]
    )
    assert values[LENGTH] == pytest.approx(0.0016)
    assert values[CHANGED] == 0
    assert any("position difference 2 Å" in note for note in notes)


def test_trial_cannot_write_a_limit(systems, tmp_path, monkeypatch):
    """Propagate a trial marker from any input and reject stale inputs."""
    monkeypatch.setattr(systems, "suite", lambda: "identity")
    data = run(systems.snapshot(framework()))
    data["structures"]["MOF-5"] = data["structures"].pop("a")
    path = tmp_path / "small.json"
    path.write_text(
        json.dumps({**data, "suite": systems.suite(), "trial": True})
    )
    systems.main(["compare", "--out", str(tmp_path), str(path)])
    assert (tmp_path / "trial-5.json").exists()
    assert not (tmp_path / "limit-5.json").exists()
    with pytest.raises(ValueError, match="different"):
        systems.read(path, "changed")


def test_empty_input(systems):
    """An empty comparison is not a measurement."""
    with pytest.raises(ValueError):
        systems.compare({}, ["a"])
    with pytest.raises(ValueError):
        systems.compare({"system": run(None)}, [])


@pytest.mark.parametrize(
    ("code", "seconds", "mib", "reason"),
    [
        ("raise SystemExit(12)", 5, 1024, "exit 12"),
        ("import time; time.sleep(10)", 0.1, 1024, "seconds"),
        ("import time; time.sleep(10)", 5, 0, "MiB"),
        ("pass", 5, 1024, "no valid result"),
    ],
)
def test_bad_worker(systems, code, seconds, mib, reason):
    """An exit, timeout or memory limit gives a failed case."""
    result = systems.build_cases.run([sys.executable, "-c", code], seconds, mib)
    assert reason in result["error"]


def test_resume(systems, tmp_path, monkeypatch):
    """A partial last line must not invalidate completed builds."""
    helper = systems.build_cases
    calls = []

    def fake(command):
        """Keep track of builds performed by this worker."""
        calls.append(command[-1])
        return {"answer": 1}

    monkeypatch.setattr(helper, "run", fake)
    script = Path("test.py")
    helper.collect(tmp_path, script, ["a"], "one", 1)
    with (tmp_path / "test-one.jsonl").open("a") as stream:
        stream.write('["b",')
    helper.collect(tmp_path, script, ["a", "b"], "one", 1)
    helper.collect(tmp_path, script, ["a", "b"], "one", 1)
    helper.collect(tmp_path, script, ["a"], "two", 1)
    assert calls == ["a", "b", "a"]


def test_exchange_of_identical_elements(systems):
    """A swap of equivalent methyl hydrogens keeps both the symbols and bonds."""
    a = systems.snapshot(framework())
    a["elements"] = ["H", "H"]
    b = deepcopy(a)
    b["positions"].reverse()
    assert systems.differences(a, b)[0] == ["atom order"]


def test_same_input_order_on_windows(systems, monkeypatch):
    """Windows Path comparison folds case, unlike the other platforms."""
    from pathlib import PureWindowsPath

    class Folder:
        """Return paths whose ordering follows Windows rules."""

        def glob(self, pattern):
            """Include lowercase and uppercase names in one folder."""
            return map(PureWindowsPath, ["bio.cif", "Zn.cif"])

    def order(files, names):
        """Return the crystal inputs as they reach the fingerprint."""
        return [p.name for p in files if p.suffix == ".cif"]

    monkeypatch.setattr(systems, "CRYSTALS", Folder())
    monkeypatch.setattr(systems.build_cases, "fingerprint", order)
    assert systems.suite() == ["Zn.cif", "bio.cif"]
