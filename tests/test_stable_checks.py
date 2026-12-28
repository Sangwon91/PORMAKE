"""Limit six must distinguish test failures, bad inputs and undetected errors."""

import json
import sys
from pathlib import Path
from queue import Queue

import pytest

SCRIPTS = Path(__file__).parents[1] / ".github/scripts/stable"
MODULE = "src/pormake/__init__.py"
CODE = """import os
DEFAULT = 4

def count(n):
    while n > 0:
        n -= 1
    if n != 0:
        os._exit(17)
    return n + 3

def unused():
    return 7
"""
TEST = """from pormake import count

def test_count():
    assert count(1) == 3

def test_other():
    assert 2 + 2 == 4
"""


@pytest.fixture
def checks(monkeypatch):
    """Load the program the same way as the stable command."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import checks

    yield checks
    for name in ("checks", "_changes", "limits", "record"):
        sys.modules.pop(name, None)


def package(folder):
    """Make a standalone source tree with two tests."""
    (folder / MODULE).parent.mkdir(parents=True)
    (folder / MODULE).write_text(CODE)
    (folder / "test_tiny.py").write_text(TEST)


def test_changes_on_a_copy(tmp_path, checks, monkeypatch):
    """Exercise real coverage, collection, timeouts, crashes and resumption."""
    original = tmp_path / "original"
    worker = tmp_path / "copy"
    for folder in (original, worker):
        package(folder)
    monkeypatch.setattr(checks.record, "ROOT", original)
    edits = checks.Source(original, MODULE).changes()
    chosen = {
        c.line: c
        for c in edits
        if c.replacement in ("5", "pass", "==", "4", "8")
    }
    assert set(chosen) == {2, 6, 7, 9, 12}
    part = tmp_path / "part.json"
    checks.collect(worker, (part, ["test_tiny.py"], {}))
    tests = checks.contexts(
        {part: checks.read_part(part, {})}, [MODULE], chosen.values()
    )
    assert 0 < tests.percent < 100
    assert len(tests.selection(chosen[2])) == 2
    assert list(tests.selection(chosen[9])) == ["test_tiny.py::test_count"]
    pool = Queue()
    pool.put(worker)
    results = checks.measure(pool, tmp_path, chosen.values(), tests)
    assert results[chosen[9]].startswith("exit 1 ")
    assert results[chosen[12]] == "unreached"
    assert results[chosen[6]].startswith("timeout")
    assert results[chosen[7]].startswith("exit 17 ")
    assert results[chosen[2]] == ""
    assert (worker / MODULE).read_text() == CODE
    misses = checks.survivors(results, tests, original)
    assert {m["line"] for m in misses} == {2, 12}
    assert "-DEFAULT = 4" in misses[0]["diff"]
    assert len(misses[0]["tests"]) == 2
    assert not misses[1]["tests"]
    assert checks.scores(results, misses, {})[:2] == (5, 60)
    review = tmp_path / "review.json"
    misses[0]["reason"] = "DEFAULT is never read."
    checks.save(review, {"origin": {}, "survivors": misses})
    reasons = checks.reviewed(review, {})
    assert checks.scores(results, misses, reasons)[:2] == (4, 75)
    with (tmp_path / "results.jsonl").open("a") as interrupted:
        interrupted.write('{"change":')
    monkeypatch.setattr(checks, "execute", pytest.fail)
    assert checks.measure(pool, tmp_path, chosen.values(), tests) == results


def test_broken_baseline(tmp_path, checks):
    """A red test suite cannot detect any deliberate error."""
    package(tmp_path)
    (tmp_path / "test_tiny.py").write_text(TEST.replace("== 3", "== 9"))
    with pytest.raises(RuntimeError, match="Unchanged copy failed"):
        checks.baseline(tmp_path, ["test_tiny.py"])


def test_wrong_commit(tmp_path, checks):
    """Even a coverage file of the same package can have different tests."""
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps({"commit": "old", "folders": []}))
    with pytest.raises(ValueError, match="another commit"):
        checks.context_files(
            None, tmp_path, {"commit": "new", "folders": []}, path
        )


def test_missing_jobs(checks, monkeypatch):
    """A skipped, cancelled, queued or entirely absent job has not passed."""
    runs = [
        {
            "head_sha": "a",
            "event": "workflow_dispatch",
            "id": 1,
            "run_number": 1,
        }
    ]
    jobs = [
        {"name": str(i), "conclusion": state, "status": "queued"}
        for i, state in enumerate(
            ["success"] * 18 + ["cancelled", "skipped", None]
        )
    ]
    replies = iter([[{"workflow_runs": runs}], [{"jobs": jobs}]])
    monkeypatch.setattr(checks, "github", lambda _: next(replies))
    assert checks.jobs("a")[:2] == (18, 4)


def test_no_run_writes_nothing(tmp_path, checks, monkeypatch):
    """A pull request lacks the macOS jobs even on the requested commit."""
    monkeypatch.setattr(checks, "identity", lambda _: {"commit": "a"})
    runs = [{"head_sha": "a", "event": "pull_request"}]
    monkeypatch.setattr(checks, "github", lambda _: [{"workflow_runs": runs}])
    with pytest.raises(SystemExit, match="make ci"):
        checks.main(["--out", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_exclusions_and_edits(tmp_path, checks):
    """UTF-8 offsets, chained operators and populated type hints."""
    code = '''"""Label 1"""
if TYPE_CHECKING:
    alias = A[2]
def use(x: T[3], flag=True) -> int:
    logger.info(x[4])
    if not flag or 0 < x[1] <= 2:
        raise ValueError(f"bad {x[8]}")
    for i in x:
        if i and x:
            break
        continue
    x[i] += 1
    return max(x[i:]) + min(x)
'''
    (tmp_path / "code.py").write_text(code)
    changes = checks.Source(tmp_path, "code.py").changes()
    assert {c.line for c in changes}.isdisjoint({1, 2, 3, 5, 7})
    assert {c.replacement for c in changes if c.line == 4} == {"False"}
    assert {
        "and",
        "or",
        "(flag)",
        ">=",
        ">",
        "min",
        "max",
        "-",
        "pass",
        "break",
        "continue",
        "None",
        "((i) + 1)",
    } <= {c.replacement for c in changes}
    for change in changes:
        compile(change.apply(code.encode()), "code.py", "exec")


def test_empty_sample(tmp_path, checks):
    """Leave no record behind for an empty run."""
    with pytest.raises(SystemExit):
        checks.main(["--out", str(tmp_path), "--errors", "0"])
    assert not list(tmp_path.iterdir())


def test_missing_review_reason(tmp_path, checks):
    """An unexplained exemption cannot raise the score."""
    path = tmp_path / "review.json"
    checks.save(path, {"origin": {}, "survivors": [{"reason": "  "}]})
    with pytest.raises(ValueError, match="reason"):
        checks.reviewed(path, {})


def test_timeout_and_memory_are_distinct(tmp_path, checks, monkeypatch):
    """A failed allocation or a hung child must never look like a pass."""

    class Child:
        pid = 1

        def poll(self):
            """Pretend the worker is still running."""
            return None

    path = tmp_path / "progress"
    path.touch()
    monkeypatch.setattr(checks, "memory_of", lambda _: 3 * 2**30)
    assert "memory" in checks.watch(Child(), path, {})


def test_default_sample_compiles(checks):
    """Verify that the fixed sample consists of distinct, legal changes."""
    files, changes = checks.sample([], checks.SEED, 200)
    assert len(set(changes)) == 200
    assert all("/tests/" not in name for name in files)
