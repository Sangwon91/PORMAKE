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
        xyz = bad.atoms.positions
        xyz[bad.atom_slots == bad.atom_slots[-1]] += xyz[0] - xyz[-1]
        bad.bond_images = images
        monkeypatch.setattr(
            pm,
            "find_doubts",
            lambda _: [
                "2 bonds between building blocks are longer than 3.5 angstrom."
            ],
        )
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


def test_a_late_build_is_tried_again_alone(gate, monkeypatch):
    """A busy computer does not decide, but what is slow alone stays slow."""
    quick, busy, slow = (gate.Case("nets", name) for name in ("a", "b", "c"))
    asked = []

    def run(cases, processes):
        cases = [*cases]
        asked.append((cases, processes))
        for case in cases:
            is_late = case == slow or (case == busy and processes > 1)
            yield gate.Result(
                case,
                state="stopped" if is_late else "built",
                reason="time" if is_late else "",
            )

    monkeypatch.setattr(gate, "run", run)
    results = {r.case: r for r in gate.run_twice([quick, busy, slow], 5)}
    assert asked == [([quick, busy, slow], 5), ([busy, slow], 1)]
    assert results[busy].state == "built"
    assert results[slow].state == "stopped"
    assert results[slow].reason == "time, also alone"
    assert len([*gate.run_twice([slow], 1)]) == 1


def test_a_dead_worker_is_seen_before_reading(gate, tmp_path, monkeypatch):
    """On Windows, looking for a result already fails if nobody writes one."""
    worker = gate.Worker(tmp_path / "build.cif", hang)
    try:
        worker.start(gate.Case("nets", str(tmp_path / "started")))

        class Broken:
            """A pipe whose other end is gone."""

            def poll(self):
                """Fail as on Windows."""
                raise BrokenPipeError("The pipe has been ended")

            def close(self):
                """Leave nothing open."""

        pipe = worker.pipe
        monkeypatch.setattr(worker, "pipe", Broken())
        result = worker.poll(20, gate.GB)
        pipe.close()
    finally:
        worker.close()
    assert result.state == "crash" and "worker exited" in result.reason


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
    monkeypatch.setattr(gate.record, "git", lambda *_: "")
    monkeypatch.setattr(gate.record, "hash_sources", lambda: "present")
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


def test_trial_samples_each_kind_separately(gate):
    """A trial of three samples three distinct rods and three sheets."""
    first, blocks = gate.plan(3)
    for kind in ("nets", "building blocks", "rods", "sheets"):
        assert len({c.name for c in first + blocks if c.kind == kind}) == 3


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


@pytest.mark.parametrize("fault", ["loop", "image", "type", "distance"])
def test_cif_bonds(gate, example, tmp_path, fault):
    """Losing the bond table, a cell translation or a bond type matters."""
    given, original = example
    bad = copy.deepcopy(original)

    def damage(path):
        """Change only the CIF bond table after writing a sound structure."""
        original.write_cif(path)
        text = path.read_text()
        if fault == "loop":
            text = text.rsplit("loop_", 1)[0]
        elif fault == "image":
            text = text.replace(" 1_655 ", " . ", 1)
        elif fault == "distance":
            header, bonds = text.split("_ccdc_geom_bond_type\n")
            fields = bonds.splitlines()[0].split()
            text = (
                header
                + "_ccdc_geom_bond_type\n"
                + bonds.replace(fields[2], "99.000", 1)
            )
        else:
            text = text.replace(" A\n", " T\n", 1)
        assert text != path.read_text()
        path.write_text(text)

    bad.write_cif = damage
    with pytest.raises(gate.Defect, match="CIF bond"):
        gate.check(*given, bad, tmp_path / "bad.cif")


def test_point_used_six_times(gate, example, tmp_path):
    """A valid permutation is required even if all the bonds agree with it."""
    given, original = example
    bad = copy.deepcopy(original)
    block = given[1][0]
    size = np.count_nonzero(block.atoms.numbers)
    images = bad.bond_images
    ends = bad.bonds < size
    joint = np.count_nonzero(ends, axis=1) == 1
    assert joint.sum() == 6
    bad.bonds[ends & joint[:, None]] = block.anchors[0]
    bad.bond_images = images
    bad.info["permutations"][0] = [0] * 6
    with pytest.raises(gate.Defect, match="permutation"):
        gate.check(*given, bad, tmp_path / "bad.cif")


@pytest.mark.parametrize("fault", ["coincident", "scale", "one bond"])
def test_rigid_node(gate, example, tmp_path, fault):
    """A rigid node keeps separate sites and its own bond lengths."""
    given, original = example
    bad = copy.deepcopy(original)
    images = bad.bond_images
    if fault == "scale":
        bad.atoms.set_cell(10 * bad.atoms.cell.array, scale_atoms=True)
    elif fault == "coincident":
        size = np.count_nonzero(given[1][0].atoms.numbers)
        bad.atoms.positions[:size] = bad.atoms.positions[0]
    else:
        bad.atoms.positions[0, 0] += 0.1
    bad.bond_images = images
    assert not pm.find_doubts(bad)
    with pytest.raises(
        gate.Defect,
        match="coincident" if fault == "coincident" else "internal bond",
    ):
        gate.check(*given, bad, tmp_path / "bad.cif")


@pytest.fixture
def sheets(gate):
    """Return a sheet on a chain with one dabco per edge."""
    net, nodes, linker = gate.inputs(
        gate.Case("sheets", "Zn2-bdc2", "stack", "dabco")
    )
    fw = pm.PeriodicBuilder().build_by_type(
        net, nodes, {(0, 0): linker}, wrap=False
    )
    return (net, nodes, linker), fw


@pytest.mark.parametrize(
    "warning",
    [
        "Bonds between blocks have an unusual length: 17 angstrom.",
        "The unit cell is too small. The structure is not usable.",
    ],
)
def test_long_joints_need_a_warning(
    gate, sheets, tmp_path, monkeypatch, warning
):
    """A long joint without a matching warning is a defect."""
    given, fw = sheets
    fw.atoms.positions[fw.atom_slots == 1, 2] += 15
    fw.atoms.cell[2, 2] += 30
    assert not pm.find_doubts(fw)
    with pytest.raises(gate.Defect, match="long"):
        gate.check(*given, fw, tmp_path / "bad.cif")
    monkeypatch.setattr(pm, "find_doubts", lambda _: [warning])
    gate.check(*given, fw, tmp_path / "warned.cif")


def test_short_joint(gate, sheets, tmp_path):
    """The sheet and linker cannot share the same atom."""
    given, fw = sheets
    slots = fw.atom_slots
    a, b = next((i, j) for i, j in fw.bonds if slots[i] != slots[j])
    xyz = fw.atoms.positions
    xyz[slots == slots[b]] += xyz[a] - xyz[b]
    with pytest.raises(gate.Defect, match="short"):
        gate.check(*given, fw, tmp_path / "short.cif")


def test_translated_linker(gate, sheets, tmp_path):
    """The two ends describe the same edge after a whole-cell shift."""
    given, fw = sheets
    fw.atoms.positions[fw.atom_slots == 1] -= fw.atoms.cell[2]
    gate.check(*given, fw, tmp_path / "shift.cif")


def test_only_one_end_translated(gate, sheets, tmp_path):
    """Changing just one image must still break the edge."""
    given, fw = sheets
    slots = fw.atom_slots
    images = gate.bond_images_of(fw)
    i, j = fw.bonds.T
    joint = np.flatnonzero(slots[i] != slots[j])[0]
    images[joint, 2] += 3
    fw.bond_images = images
    with pytest.raises(gate.Defect, match="image"):
        gate.check(*given, fw, tmp_path / "one-end.cif")


def test_retire_large_worker(gate, tmp_path, monkeypatch):
    """A process that holds on to memory must not serve the next case."""
    worker = gate.Worker(tmp_path / "one.cif", gate.attempt)
    try:
        case = gate.Case("nets", "pcu")
        worker.start(case)
        original = worker.process
        monkeypatch.setattr(gate, "memory_of", lambda pid: 2**31)
        while worker.poll(20, gate.GB) is None:
            time.sleep(0.01)
        worker.start(case)
        assert not original.is_alive()
        assert worker.process is not original
    finally:
        worker.close()


@pytest.mark.parametrize("name", ["wku", "S123"])
def test_rigid_bonds_after_averaging_and_rounding(gate, name, tmp_path):
    """Allow averaged N-H lengths and rounded hexagonal lattice vectors."""
    case = (
        gate.Case("nets", name)
        if name == "wku"
        else gate.Case("sheets", name, "stack", "E14")
    )
    result = gate.attempt(case, tmp_path / "rounded.cif")
    assert result.state == "built", result


@pytest.mark.parametrize(
    ("name", "bond", "length", "others", "is_mean"),
    [
        ("N330", (4, 36), 0.95, [], True),
        ("N330", (4, 36), 1.15, [], False),
        ("N34", (18, 6), 0.9, ["N330"], True),
        ("N34", (18, 6), 0.9, [], False),
    ],
)
def test_methyl_hydrogen_stays_within_the_blocks(
    gate, database, name, bond, length, others, is_mean
):
    """The C-H bonds have 0.81 to 1.08 Å in N330 and 0.96 Å in N34."""
    block = database.get_bb(name)
    bounds = gate.averaged([block, *map(database.get_bb, others)])
    real = block.atoms.numbers != 0
    ids = np.cumsum(real) - 1
    images = np.zeros((len(block.bonds), 3), int)
    atoms = block.atoms[real]
    carbon, hydrogen = ids[list(bond)]
    arm = atoms.positions[hydrogen] - atoms.positions[carbon]
    arm *= length / np.linalg.norm(arm)
    atoms.positions[hydrogen] = atoms.positions[carbon] + arm
    if is_mean:
        gate.check_rigidity(atoms, block, ids, images, real, bounds)
    else:
        with pytest.raises(gate.Defect, match="internal bond changed"):
            gate.check_rigidity(atoms, block, ids, images, real, bounds)
