"""Faults that the release measurement of all builds must catch."""

import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import pormake as pm

SCRIPTS = Path(__file__).parents[1] / ".github/scripts/stable"


@pytest.fixture(scope="module")
def gate():
    """Import the release program by its name in the scripts directory."""
    sys.path.insert(0, str(SCRIPTS))
    import builds

    yield builds
    sys.path.remove(str(SCRIPTS))
    for name in ("builds", "record", "limits"):
        sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def example(database):
    """Build one cell with three linkers to images of the same node."""
    net = database.get_topology("pcu")
    nodes = {0: database.get_bb("N16")}
    edge = database.get_bb("E14")
    framework = pm.Builder().build_by_type(
        net, nodes, {(0, 0): edge}, wrap=False
    )
    return (net, nodes, edge), framework


@pytest.mark.parametrize(
    "fault",
    [
        "image",
        "missing",
        "internal",
        "extra",
        "atom",
        "position",
        "cell",
        "exception",
        "overlap",
        "cif",
    ],
)
def test_fault_counts_as_a_failed_build(
    gate, example, monkeypatch, tmp_path, fault
):
    """One bad answer must stay in the denominator and stop the release."""
    given, original = example
    bad = copy.deepcopy(original)
    path = tmp_path / "test.cif"
    gate.check(*given, bad, path)
    if fault == "image":
        images = bad.bond_images
        images[-1, 0] += 1
        bad.bond_images = images
    elif fault in ("missing", "internal"):
        index = 0 if fault == "internal" else -1
        bad.bonds = np.delete(bad.bonds, index, axis=0)
        bad.bond_types.pop(index)
    elif fault == "extra":
        bad.bonds = np.vstack([bad.bonds, bad.bonds[-1]])
        bad.bond_types.append("S")
    elif fault == "atom":
        del bad.atoms[-1]
    elif fault == "position":
        bad.atoms.positions[0, 0] = np.nan
    elif fault == "cell":
        bad.atoms.cell[0, 0] = np.inf
    elif fault == "overlap":
        images = bad.bond_images
        bad.atoms.positions[-1] = bad.atoms.positions[0]
        bad.bond_images = images
        monkeypatch.setattr(pm, "find_doubts", lambda _: [])
    elif fault == "cif":

        def wrong_cell(path):
            """Write the same sites with a different unit cell."""
            other = copy.deepcopy(original)
            other.atoms.cell[0, 0] += 0.01
            other.write_cif(path)

        bad.write_cif = wrong_cell

    def return_bad(*args, **kwargs):
        """Return the damaged framework or simulate a builder exception."""
        if fault == "exception":
            raise ValueError("unknown failure")
        return bad

    monkeypatch.setattr(gate, "inputs", lambda case: given)
    monkeypatch.setattr(pm.Builder, "build_by_type", return_bad)
    result = gate.attempt(gate.Case("nets", "pcu"), path)
    assert result.state == ("crash" if fault == "exception" else "defect"), (
        result
    )
    if fault == "overlap":
        assert "unreported overlap" in result.reason
    if fault == "image":
        assert "image" in result.reason
    values, notes = gate.summary([result], [])
    assert values["serious defects"] == values["nets"] == 1
    assert values["nets that were built in %"] == 0
    assert "pcu" in notes[0]


def hang(case, path):
    """Outlive the short deadline of the test."""
    Path(case.name).touch()
    time.sleep(5)


def crash(case, path):
    """Die without returning a Python exception."""
    os._exit(7)


def test_worker_limits(gate, tmp_path):
    """A hung or dead worker still counts as a try."""
    marker = tmp_path / "started"
    case = gate.Case("building blocks", str(marker))
    worker = gate.Worker(tmp_path / "build.cif", hang)
    try:
        worker.start(case)
        # Allow imports to finish even on a slow machine.
        while not marker.exists():
            assert worker.poll(20, gate.GB) is None
            time.sleep(0.01)
        stopped = worker.poll(0.001, gate.GB)
    finally:
        worker.close()
    (dead,) = gate.run([case], 1, crash, seconds=10)
    (memory,) = gate.run([case], 1, hang, gb=0.0001)
    assert stopped.state == "stopped" and stopped.seconds > 0.001
    assert memory.state == "stopped" and memory.gb > 0.0001
    assert dead.state == "crash"
    values, _ = gate.summary([stopped, dead, memory], [case])
    assert values["building blocks"] == values["serious defects"] == 1
    assert values["building blocks that were built in %"] == 0
    assert values["largest memory in GB"] >= memory.gb
    assert values["longest build in minutes"] >= stopped.seconds / 60


def test_process_count_does_not_change_choices(gate):
    """Change both scheduling and process count in real builds."""
    cases = [gate.Case("nets", name) for name in ("pcu", "lcw_component_3")]

    def choices(processes, order):
        """Return the chosen blocks by net for a successful trial."""
        results = list(gate.run(order, processes))
        assert len(results) == 2 and all(r.state == "built" for r in results), (
            results
        )
        return {r.case.name: (r.nodes, r.linker) for r in results}

    assert choices(1, cases) == choices(2, reversed(cases))


def test_refusal_needs_a_reason(gate, monkeypatch, tmp_path):
    """Only a documented, explained mismatch of periodic partners is safe."""
    case = gate.Case("sheets", "Zn2-bdc2", "stack", "dabco")
    assert gate.attempt(case, tmp_path / "sheet.cif").state == "built"
    for message in ("choose another linker", ""):

        def refuse(*args, reason=message, **kwargs):
            """Give the documented refusal with or without its reason."""
            raise gate.PeriodicBuildError(reason)

        monkeypatch.setattr(pm.PeriodicBuilder, "build_by_type", refuse)
        result = gate.attempt(case, tmp_path / "sheet.cif")
        values, _ = gate.summary([result], [])
        assert values["sheets"] == 1
        assert values["serious defects"] == int(not message)


def test_empty_input_cannot_pass(gate):
    """Missing categories must stay visible in an empty measurement."""
    values, _ = gate.summary([], [])
    for kind in ("nets", "building blocks", "rods", "sheets"):
        assert values[kind] == 0
        assert not gate.LIMITS[4][kind].allows(values[kind])


def test_trial_resumes_only_matching_work(gate, monkeypatch, tmp_path):
    """Reuse successful node builds, and separate trials from release files."""
    net = gate.Case("nets", "pcu")
    block = gate.Case("building blocks", "N16")
    calls = []

    def run(cases, processes):
        """Record all cases the scheduler asks for."""
        for case in cases:
            calls.append(case)
            yield gate.Result(case, nodes={"0": "N16"}, state="built")

    monkeypatch.setattr(gate, "plan", lambda limit: ([net], [block]))
    monkeypatch.setattr(gate, "run", run)
    args = ["--out", str(tmp_path), "--limit", "1"]
    gate.main(args)
    gate.main(args)
    assert calls == [net]
    monkeypatch.setattr(gate.record, "hash_sources", lambda: "changed")
    gate.main(args)
    assert calls == [net, net]
    assert not (tmp_path / "limit-4.json").exists()
    values = json.loads((tmp_path / "trial-4.json").read_text())["values"]
    assert values["building blocks"] == 1
    assert values["building blocks that were built in %"] == 100


def test_every_name_gets_a_case(gate, database):
    """Every indexed pair survives, even for entries with an empty field."""
    first, blocks = gate.plan(None)
    assert {c.name for c in blocks} == set(database.bb_list)
    nets = [c.name for c in first if c.kind == "nets"]
    assert sorted(nets) == sorted(database.topology_list)
    recipes = {(c.name, c.net, c.linker) for c in first if c.kind != "nets"}
    index = pm.find_periodic_blocks()
    assert {name for name, _, _ in recipes} == {e.name for e in index}
    for entry in index:
        assert all(
            (entry.name, n, linker) in recipes
            for n in entry.nets
            for linker in entry.linkers
        )


def test_caps_and_missing_coordination(gate, database, tmp_path):
    """Water closes two ends and unrepresented directions get a new block."""
    case = gate.Case("building blocks", "C_water")
    result = gate.attempt(case, tmp_path / "caps.cif")
    assert result.state == "built" and "C_water" in result.linker
    topology = database.get_topology("ela")
    net, nodes, _ = gate.for_net("ela")
    assert net.name == topology.name
    assert nodes[0].n_connection_points == 11
    assert nodes[0].name.startswith("artificial-")


def test_one_good_pair_does_not_hide_another_failure(gate):
    """Count the same rod once, retaining all defects."""
    one = gate.Case("rods", "R1", "sql", "E14")
    two = gate.Case("rods", "R1", "sql", "E71")
    results = [
        gate.Result(one, state="built"),
        gate.Result(two, state="defect"),
    ]
    values, notes = gate.summary(results, [])
    assert values["rods"] == values["serious defects"] == 1
    assert any("1 of 1 rods" in line for line in notes)
    assert "E71" in notes[0]
