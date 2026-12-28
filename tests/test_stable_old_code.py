"""Old examples keep their meaning, down to slot numbers."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[1]
SCRIPTS = ROOT / ".github/scripts/stable"


@pytest.fixture(scope="module")
def old():
    """Use the same imports as the directory runner."""
    sys.path.insert(0, str(SCRIPTS))
    import old_code

    yield old_code
    sys.path.remove(str(SCRIPTS))
    sys.modules.pop("old_code", None)


def test_tagged_inventory(old):
    """The source of this test is absent from a shallow checkout."""
    if subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "refs/tags/v0.2.3"],
        cwd=ROOT,
        check=False,
    ).returncode:
        pytest.skip("requires the v0.2.3 tag, missing in shallow checkouts")
    readme, *files = old.examples()
    assert len(readme) == 33
    assert [p.name for p in readme if p.output] == [
        f"README {i}" for i in (3, 21, 22, 26, 27, 28, 30)
    ]
    assert len(files) == 5 and all(len(group) == 1 for group in files)
    assert len([g for g in files if g[0].name.endswith(".ipynb")]) == 2
    assert (
        sum(".write_cif(" in p.code for g in [readme, *files] for p in g) == 4
    )


@pytest.mark.parametrize(
    "now",
    [
        SimpleNamespace(),
        SimpleNamespace(build=lambda blocks, net, wrap=True: None),
        SimpleNamespace(build=lambda net, blocks, wrap=False: None),
    ],
    ids=["name removed", "arguments swapped", "different default"],
)
def test_old_calls_are_compared(old, now):
    """A new optional argument is harmless, a different old one is a loss."""
    source = "def build(net, blocks, wrap=True): pass"
    added = SimpleNamespace(build=lambda net, blocks, wrap=True, gap=3: None)
    assert not old.module_breaks(source, added)
    assert len(old.module_breaks(source, now)) == 1


def test_instance_methods_and_attributes(old):
    """Check both methods and values of objects handed to users."""
    source = """class Block:
    def __init__(self):
        self.number = 4
    def attach(self, a, b): pass
"""

    class Block:
        """A block with no number and a changed method."""

        def attach(self, b, a):
            """Take the arguments in the other order."""

    changes = old.module_breaks(source, SimpleNamespace(Block=Block))
    assert "Block.number is gone" in changes
    assert any("Block.attach" in change for change in changes)


@pytest.mark.parametrize("changed", ["2, 1", "1, 3", "1, 2, 2"])
def test_a_slot_change_is_found(old, changed):
    """Numbers and their order matter even when the type is the same."""
    assert old.printed_changes("slot indices: 1, 2", f"slot indices: {changed}")


def test_order_within_a_type(old, database):
    """Even identical lists in describe can hide exchanged positions."""
    topo = database.get_topo("tbo").copy()
    assert not old.check_slots(topo)
    topo.atoms.positions[[0, 1]] = topo.atoms.positions[[1, 0]]
    assert old.check_slots(topo)


def test_failure_in_the_middle(old):
    """Keep earlier values, count downstream failures and try later blocks."""
    results = old.run_group(
        [
            old.Piece("first", "x = 7"),
            old.Piece("middle", "y = x/0"),
            old.Piece("dependent", "z = y + 1"),
            old.Piece("last", "print(x)", "7"),
        ]
    )
    assert results["first"] == results["last"] == []
    assert "ZeroDivisionError" in results["middle"][0]
    assert "NameError" in results["dependent"][0]
    values, _ = old.evaluate(results, {"interface": []}, "", trial=True)
    assert values["broken and not in the changelog"] == 2


def test_crashed_worker(old):
    """A process that exits without an answer counts as a failure."""
    results = old.run_group([old.Piece("bad", "import os; os._exit(1)")])
    assert "crashed" in results["bad"][0]


def test_view_still_requires_atoms(old):
    """A missing argument cannot count as a successful view."""
    with pytest.raises(ValueError):
        old.no_window(None)


def test_every_change_has_an_explanation(old):
    """Paragraphs can move but the promised explanation must stay."""
    text = (ROOT / "CHANGELOG.md").read_text("utf-8")
    assert old.CHANGES
    missing = {reason for reason in old.CHANGES.values() if reason not in text}
    assert not missing


def test_an_outdated_exception_is_an_error(old):
    """Reverting a change should force removal of its exception."""
    with pytest.raises(ValueError, match="outdated"):
        old.evaluate(
            {"README 11": []}, {"interface": []}, old.CORRECTED, trial=True
        )


def test_a_documented_change_is_specific(old):
    """An accepted cell change cannot mask a missing atom or missing text."""
    for actual, reason in [
        ([old.CELL], ""),
        ([old.CELL, "missing Cu"], old.CORRECTED),
    ]:
        values, _ = old.evaluate(
            {"README 11": actual}, {"interface": []}, reason, trial=True
        )
        assert values["broken and not in the changelog"] == 1


def test_no_empty_run(old):
    """No examples cannot establish compatibility."""
    with pytest.raises(ValueError):
        old.evaluate({}, {"interface": []}, "", trial=True)


def test_hung_worker(old):
    """Even a piece that never returns has a result."""
    results = old.run_group(
        [old.Piece("hang", "while True: pass")], seconds=0.3
    )
    assert "stopped after" in results["hang"][0]


def test_new_coordination_number(old, database):
    """A change in the object counts independently of the printed output."""
    topo = database.get_topo("pcu").copy()
    topo.cn[0] += 1
    assert old.check_slots(topo)


def test_old_script_needs_a_real_cif(old, tmp_path, monkeypatch):
    """A silent writer failure cannot hide behind a documented cell change."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        old.cif_changes("README 11", 'HKUST1.write_cif("HKUST-1.cif")')


def test_missing_tag_stops_measurement(old, tmp_path, monkeypatch):
    """Only the inventory test may skip a shallow checkout."""
    monkeypatch.setattr(old, "TAG", "missing-por-test-tag")
    with pytest.raises(subprocess.CalledProcessError):
        old.main(["--out", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_empty_sequences_as_defaults(old):
    """A change of container for the same empty sequence loses no call."""
    source = "def build(a=[], *, b=()): pass"
    equivalent = SimpleNamespace(build=lambda a=(), *, b=[]: None)
    assert not old.module_breaks(source, equivalent)
    different = SimpleNamespace(build=lambda a=None, *, b=(): None)
    assert old.module_breaks(source, different)


def test_only_documented_stdout_change_is_allowed(old):
    """The exception covers only the specified Topology.describe signature."""
    change = (
        "Topology.describe was (symmetry_edge_type=False, slot_info=False, "
        "file=sys.stdout), is (symmetry_edge_type=False, slot_info=False, "
        "file=None)"
    )
    reason = (
        "`Topology.describe` prints to the present `sys.stdout`, so that "
        "`contextlib.redirect_stdout`\n  catches its text."
    )
    api = {
        "pormake.topology": [
            change,
            "other was (file=sys.stdout), is (file=None)",
        ]
    }
    values, _ = old.evaluate({"block": []}, api, reason, trial=True)
    assert values["losses in the interface"] == 1


def test_old_neighbor_methods_need_their_own_explanation(old):
    """Naming the constructor alone cannot excuse missing methods."""
    methods = ["distance_based_build", "nearest_two_based_build"]
    for method in methods:
        key = ("pormake.neighbor_list", f"NeighborList.{method} is gone")
        assert old.CHANGES[key] == (
            "Its methods\n  `distance_based_build` and "
            "`nearest_two_based_build` are gone."
        )


@pytest.mark.parametrize("name", ["atoms", "a", "b", "c", "d", "count"])
def test_assignment_forms_and_method_replacement(old, name):
    """Preserve data attributes however the original code assigned them."""
    source = """class Block:
    count = 1
    def __init__(self):
        self.atoms = []
        self.a, self.b = 1, 2
        self.c = self.d = 3
        self.kept = 4
"""

    class Block:
        """Switch one field to a method, keep one as a property."""

        def atoms(self):
            """The name still exists but callers must now call it."""
            return []

        @property
        def kept(self):
            """Still usable as before."""
            return 4

    changes = old.missing_attributes(source, SimpleNamespace(Block=Block))
    assert any(f"Block.{name} " in change for change in changes)
    assert not any("Block.kept" in change for change in changes)
