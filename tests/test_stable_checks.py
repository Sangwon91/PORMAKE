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
    for name in ("checks", "_changes", "limits", "record", "structures"):
        sys.modules.pop(name, None)


def package(folder):
    """Make a standalone source tree with two tests."""
    (folder / MODULE).parent.mkdir(parents=True)
    (folder / MODULE).write_text(CODE)
    (folder / "test_tiny.py").write_text(TEST)


def test_changes_on_a_copy(tmp_path, checks, monkeypatch):
    """Exercise real coverage, collection, timeouts, crashes and resumption."""
    monkeypatch.setattr(checks, "COLD_START", 1)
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
    misses[0]["reviewer"] = "Reader"
    misses[0]["reason"] = "DEFAULT is never read."
    checks.save(review, {"origin": {}, "survivors": misses})
    reasons, _, _ = checks.reviewed(review, {})
    count, percent, changed, notes = checks.scores(results, misses, reasons)
    assert (count, percent) == (4, 75)
    assert changed == 25
    assert any(
        "Reader" in note and "DEFAULT is never read." in note for note in notes
    )
    assert any("JavaScript" in note and "number" in note for note in notes)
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
def use(x: T[3], i: int, flag=True) -> int:
    logger.info(x[4])
    if not flag or 0 < x[1] <= 2:
        raise ValueError(f"bad {x[8]}")
    for item in x:
        if item and x:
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
        "((i) + 1)",
    } <= {c.replacement for c in changes}
    written = (tmp_path / "code.py").read_bytes()
    for change in changes:
        compile(change.apply(written), "code.py", "exec")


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


def test_progress_can_arrive_in_pieces(tmp_path, checks, monkeypatch):
    """Only a complete test name resets the deadline, even on the last poll."""
    from types import SimpleNamespace

    path = tmp_path / "progress"
    path.write_bytes(b'"first"\n"sec')
    parts = iter([b'ond"', b'\n"third"\n"four'])
    seen = []

    def advance(_):
        assert seen == ["first"]
        with path.open("ab") as stream:
            stream.write(next(parts))

    class Times(dict):
        def get(self, name, default):
            seen.append(name)
            return default

    polls = iter((None, None, 1))
    child = SimpleNamespace(pid=1, poll=lambda: next(polls), returncode=1)
    monkeypatch.setattr(checks, "memory_of", lambda _: 0)
    monkeypatch.setattr(checks.time, "sleep", advance)
    assert checks.watch(child, path, Times()) == "exit 1 third"
    assert seen == ["first", "second", "third"]


@pytest.mark.parametrize(
    ("data", "code"), [(b'"broken\n', 1), (b'"unfinished', 0)]
)
def test_bad_progress_record_is_an_error(tmp_path, checks, data, code):
    """Only an interrupted worker can leave an unfinished test name."""
    from types import SimpleNamespace

    path = tmp_path / "progress"
    path.write_bytes(data)
    child = SimpleNamespace(poll=lambda: code, returncode=code)
    with pytest.raises(ValueError):
        checks.watch(child, path, {})


def test_default_sample_compiles(checks):
    """Verify that the fixed sample consists of distinct, legal changes."""
    files, changes = checks.sample([], checks.SEED, 200)
    assert len(set(changes)) == 200
    assert all("/tests/" not in name for name in files)


@pytest.mark.parametrize(
    ("arguments", "offset"), [((), 0), (("--draw", "3"), 2)]
)
def test_the_next_draw_takes_other_errors(
    checks, monkeypatch, tmp_path, arguments, offset
):
    """Tests written for one sample say nothing about it any more."""

    def sample(folders, seed, count, reviewed_ids):
        """Stop before any work and tell the seed."""
        raise LookupError(seed)

    monkeypatch.setattr(checks, "identity", lambda _: {"commit": "a"})
    monkeypatch.setattr(checks, "jobs", lambda _: (22, 0, []))
    monkeypatch.setattr(checks, "sample", sample)
    with pytest.raises(LookupError, match=str(checks.SEED + offset)):
        checks.main(["--out", str(tmp_path), *arguments])


def test_runtime_values_and_integer_indices(tmp_path, checks):
    """Keep boolean and log operands, while respecting noninteger indices."""
    code = """def choose(x, mask, key: str, i: int) -> float:
    logger.warning(False)
    a = x[np.newaxis]
    b = x[mask]
    c = x[key]
    d = x[i]
    e = x[1:4]
    f = np.log(3)
    g = math.log(4)
    if True:
        return a if False else b
    return 0.0
"""
    (tmp_path / "code.py").write_text(code)
    edits = checks.Source(tmp_path, "code.py").changes()
    assert {c.line for c in edits} == {6, 7, 8, 9, 10, 11, 12}
    assert all(c.replacement != "None" for c in edits)


def test_mix_of_changes(checks):
    """The largest group cannot crowd out other kinds of errors."""
    from collections import Counter

    _, changes = checks.sample([], checks.SEED, 200)
    counts = Counter(c.kind for c in changes)
    assert max(counts.values()) <= 50
    assert {"boolean", "index", "comparison"} <= counts.keys()


def test_shared_code_has_later_witnesses(tmp_path, checks, monkeypatch):
    """The first use alone does not check an import, cache or session fixture."""
    package(tmp_path)
    monkeypatch.setattr(checks.record, "ROOT", tmp_path)
    (tmp_path / MODULE).write_text("""from functools import cache

@cache
def cached():
    return 1

def create():
    return 2
""")
    lazy = "src/pormake/lazy.py"
    (tmp_path / lazy).write_text("value = 3\n")
    (tmp_path / "test_tiny.py").write_text("""import pytest
from pormake import cached, create

@pytest.fixture(scope="session")
def shared():
    return create()

def test_first(shared):
    from pormake import lazy
    cached()

def test_later(shared):
    from pormake import lazy
    assert shared == 2 and cached() == 1 and lazy.value == 3
""")
    part = tmp_path / "part.json"
    checks.collect(tmp_path, (part, ["test_tiny.py"], {}))
    files = [MODULE, lazy]
    changes = [
        c
        for f in files
        for c in checks.Source(tmp_path, f).changes()
        if c.replacement in ("2", "3", "4")
    ]
    tests = checks.contexts({part: checks.read_part(part, {})}, files, changes)
    assert len(changes) == 3
    for c in changes:
        assert set(tests.selection(c)) == set(tests.times)
        assert checks.try_change(tmp_path, (c, tests.selection(c))).startswith(
            "exit 1"
        )


@pytest.mark.parametrize("vanishes", [True, False])
def test_vanishing_or_skipped_test(tmp_path, checks, vanishes):
    """A missing parameter is detectable. An explicit skip proves nothing."""
    package(tmp_path)
    code = """import pytest
from pormake import DEFAULT
"""
    if vanishes:
        code += """@pytest.mark.parametrize("n", range(DEFAULT, 5))
def test_one(n):
    assert n >= 4
"""
    else:
        code += """def test_one():
    if DEFAULT == 5:
        pytest.skip("new skip")
"""
    (tmp_path / "test_tiny.py").write_text(code)
    times = checks.baseline(tmp_path, ["test_tiny.py"])
    change = next(
        c for c in checks.Source(tmp_path, MODULE).changes() if c.line == 2
    )
    result = checks.try_change(tmp_path, (change, times))
    assert bool(result) is vanishes


def test_named_review_and_unreached_line(tmp_path, checks):
    """Even a reviewer cannot excuse an untested line."""
    path = tmp_path / "review.json"
    row = {"id": "a", "reason": "unchanged", "tests": ["test_one"]}
    checks.save(path, {"origin": {}, "survivors": [row]})
    with pytest.raises(ValueError, match="reviewer"):
        checks.reviewed(path, {})
    row["reviewer"] = "Reader"
    checks.save(path, {"origin": {}, "survivors": [row]})
    reasons, _, _ = checks.reviewed(path, {})
    package(tmp_path)
    changes = list(checks.Source(tmp_path, MODULE).changes())
    row.update(file=MODULE, line=12, tests=[])
    results = {changes[0]: "unreached", changes[1]: "exit 1"}
    with pytest.raises(ValueError, match="unreached"):
        checks.scores(results, [row], reasons)


def test_divide_by_time(checks):
    """A long test gets a worker while two shorter ones share the other."""
    times = {"a": 3, "b": 9, "c": 6}
    tests = checks.Tests(times, {}, 100)
    changes = [
        checks.Change("code.py", i, i, i + 1, "0", "number", False)
        for i in range(3)
    ]
    tests.reached = {("code.py", i): {name} for i, name in enumerate(times)}
    a, b, c = changes
    assert checks.divide(changes, tests, 2) == [[b], [c, a]]


def test_join_matches_one_local_run(checks, tmp_path, monkeypatch):
    """Use separate directories as on GitHub and refuse an incomplete set."""
    import shutil

    package(tmp_path)
    (tmp_path / "test_tiny.py").write_text(
        TEST.replace("2 + 2", "count(0) + 1")
    )
    monkeypatch.setattr(checks.record, "ROOT", tmp_path)
    monkeypatch.setattr(checks.record, "git", lambda *_: "")
    monkeypatch.setattr(checks, "PARTS", 2)
    monkeypatch.setattr(
        checks, "identity", lambda _: {"commit": "a", "folders": []}
    )
    monkeypatch.setattr(checks, "copies", lambda *_: workers)
    workers = Queue()
    workers.put(tmp_path)
    outcomes = []

    def store(out, limit, values, notes, *, is_trial):
        """Compare everything except the invocation and the date."""
        assert is_trial and limit == 6
        outcomes.append((values, notes, (out / "survivors.json").read_bytes()))

    def run_part(folder, paths):
        """Stand in for pytest's part selector in the tiny package."""
        assert paths[0] == "--part"
        return baseline(
            folder,
            [
                "test_tiny.py::"
                + {"1/2": "test_count", "2/2": "test_other"}[paths[1]]
            ],
        )

    baseline = checks.baseline
    monkeypatch.setattr(checks, "baseline", run_part)
    monkeypatch.setattr(checks.record, "write_outcome", store)
    monkeypatch.setattr(
        checks, "try_change", lambda _, task: "" if task[1] else "unreached"
    )
    inputs = ["--seed", "317", "--errors", "4"]
    parts, result = tmp_path / "parts", tmp_path / "result"
    for i in (1, 2):
        checks.main([*inputs, "--out", str(parts), "--part", str(i)])
    assert not outcomes
    inputs.extend(["--coverage", str(parts / "coverage.json")])
    checks.main([*inputs, "--out", str(tmp_path / "local")])
    result.mkdir()
    join = [*inputs, "--out", str(result), "--join", "2"]
    for i in (1, 2):
        worker = tmp_path / str(i)
        checks.main([*inputs, "--out", str(worker), "--share", f"{i}/2"])
        assert not (worker / "trial-6.json").exists()
        shutil.copy(worker / f"share-{i}.json", result)
        if i == 1:
            with pytest.raises(ValueError, match="Missing share"):
                checks.main(join)
            assert not (result / "survivors.json").exists()
    checks.main(join)
    assert len(outcomes) == 2 and outcomes[0] == outcomes[1]
    path = result / "share-1.json"
    data = json.loads(path.read_text())
    data["results"].popitem()
    checks.save(path, data)
    with pytest.raises(ValueError, match="Incomplete"):
        checks.main(join)
    with pytest.raises(ValueError, match="another run"):
        checks.main([*join, "--seed", "319"])
    assert len(outcomes) == 2


def test_workers_can_look_up_the_measured_commit(checks, tmp_path, monkeypatch):
    """Installation and release tests read HEAD in their own working tree."""
    import subprocess
    from contextlib import ExitStack

    package(tmp_path)
    monkeypatch.setattr(checks.record, "ROOT", tmp_path)
    checks.record.git("init", "-q")
    checks.record.git("add", "-f", MODULE)
    checks.record.git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "-qm",
        "fixture",
        "--no-gpg-sign",
    )
    with ExitStack() as stack:
        copy = checks.copies(stack, 1).get()
        assert subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=copy, text=True
        ).strip() == checks.record.git("rev-parse", "HEAD")
        (copy / MODULE).write_text("changed")
        assert (tmp_path / MODULE).read_text() == CODE


def test_shared_setup_follows_the_test_that_runs_first(
    tmp_path, checks, monkeypatch
):
    """Any case can open the browser. Keep its users together and allow setup."""
    package(tmp_path)
    monkeypatch.setattr(checks.record, "ROOT", tmp_path)
    (tmp_path / "test_tiny.py").write_text("""import pytest
import time
from pormake import count

@pytest.fixture(scope="module")
def shared():
    time.sleep(0.15)
    return count(0)

def test_first(shared):
    assert shared == 3

def test_last(shared):
    assert shared == 3
""")
    part = tmp_path / "part.json"
    checks.collect(tmp_path, (part, ["test_tiny.py"], {}))
    change = next(
        c for c in checks.Source(tmp_path, MODULE).changes() if c.line == 9
    )
    tests = checks.contexts(
        {part: checks.read_part(part, {})}, [MODULE], [change]
    )
    first, last = "test_tiny.py::test_first", "test_tiny.py::test_last"
    tests.times["other.py::test"] = 0.05
    tests.reached[MODULE, 9].update([last, "other.py::test"])
    selection = tests.selection(change)
    assert list(selection) == ["other.py::test", last, first]
    assert tests.budgets(selection)[last] >= 0.15


def test_a_cached_case_can_run_first(checks, monkeypatch, tmp_path):
    """The first lookup of a crystal can take seconds after a cached timing."""
    from types import SimpleNamespace

    progress = tmp_path / "progress"
    progress.write_text('"lookup"\n')
    polls = iter((None, 0))
    clock = iter((0, 0, 8))
    child = SimpleNamespace(pid=1, poll=lambda: next(polls), returncode=0)
    monkeypatch.setattr(checks, "memory_of", lambda _: 0)
    monkeypatch.setattr(
        checks,
        "time",
        SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None),
    )
    assert checks.watch(child, progress, {"lookup": 0.001}) == ""


def test_structure_cases(checks, tmp_path, monkeypatch):
    """Test names and alternate spellings must never enter either sample."""
    import results
    import structures

    data = tmp_path / "data"
    data.mkdir()
    samples = data / "samples"
    samples.mkdir()
    (data / "known").mkdir()
    (data / "known/ABCDEF.cif").touch()
    known = ["in_results.cif", "in_systems.cif"]
    expected = []
    for kind, size in (("mofs", 120), ("cofs", 30)):
        names = [f"{kind}{i}.cif" for i in range(2 * size)]
        expected.extend((kind, name) for name in names[1::2])
        listed = ["ABCDEF01_clean.cif", *known, *names]
        (samples / f"{kind}-development.txt").write_text("\n".join(listed))
    assert list(structures.development(data, known)) == expected
    monkeypatch.setattr(structures, "TESTS", tmp_path)
    monkeypatch.setattr(results, "CASES", dict.fromkeys(known))
    for _, name in expected:
        (tmp_path / name).touch()
    chosen = structures.cases([tmp_path])
    assert len(chosen) == 210
    assert all(name in chosen for _, name in expected)
    recipes = structures.package()
    assert len(set(recipes)) == 60
    assert sum(c.kind == "nets" for c in recipes) == 40
    assert sum(c.kind in ("rods", "sheets") for c in recipes) == 20
    assert structures.package() == recipes


def test_structure_origin(checks, monkeypatch, tmp_path):
    """Reject stale evidence before opening any crystal."""
    path = tmp_path / "old.json"
    checks.save(path, {"origin": {"commit": "old"}, "survivors": []})
    monkeypatch.setattr(checks, "identity", lambda _: {"commit": "new"})
    with pytest.raises(ValueError, match="another commit"):
        checks.main(
            ["--try", str(path), "--out", str(tmp_path), "--crystals", "."]
        )


def test_structure_scores(checks, tmp_path, monkeypatch):
    """The replacement for an excused error can itself escape the tests."""
    package(tmp_path)
    monkeypatch.setattr(checks.record, "ROOT", tmp_path)
    edits = list(checks.Source(tmp_path, MODULE).changes())[:6]
    results = dict.fromkeys(edits, "")
    results[edits[-1]] = "exit 1"
    names = {(MODULE, c.line): {"a"} for c in edits}
    tests = checks.Tests({"a": 1}, names, 100)
    rows = checks.survivors(results, tests, tmp_path)
    rows[0].update(reviewer="A", reason="unused")
    rows[0]["structure"] = {"result": "same"}
    rows[1]["structure"] = {"result": "same"}
    rows[2]["structure"] = {"result": "unreached"}
    rows[3]["structure"] = {
        "result": "changed",
        "case": "example",
        "why": "cell",
    }
    review = tmp_path / "review.json"
    scope = {"commit": "a", "folders": [], "seed": checks.SEED, "errors": 200}
    checks.save(review, {"origin": scope, "survivors": rows[:4]})
    monkeypatch.setattr(
        checks, "identity", lambda _: {"commit": "a", "folders": []}
    )
    monkeypatch.setattr(checks, "sample", lambda *_: ([], edits))
    monkeypatch.setattr(checks, "jobs", lambda _: (22, 0, []))
    monkeypatch.setattr(checks, "run_cases", lambda *_: (tests, results))
    monkeypatch.setattr(checks.record, "git", lambda *_: "")
    monkeypatch.setattr(checks.record, "hash_sources", lambda: "")
    args = ["--out", str(tmp_path), "--reviewed", str(review)]
    checks.main(args)
    outcome = json.loads((tmp_path / "limit-6.json").read_text())
    values = outcome["values"]
    assert values == {
        "jobs that passed": 22,
        "jobs that did not": 0,
        "coverage in %": 100,
    }
    assert "Errors found: 20 % of 5" in str(outcome["notes"])
    assert "change a structure: 40 % of 5" in str(outcome["notes"])
    notes = "\n".join(outcome["notes"])
    assert "changed a structure: 1" in notes and "Changed nothing: 1" in notes
    assert "On lines no structure ran: 1" in notes
    assert "example cell" in notes and "Untried, counted as changed: 1" in notes
    saved = json.loads((tmp_path / "survivors.json").read_text())
    assert saved["survivors"] == rows
    rows[-1]["structure"] = {"result": "same"}
    checks.save(review, {"origin": scope, "survivors": rows})
    checks.main(args)
    final = json.loads((tmp_path / "limit-6.json").read_text())
    assert "change a structure: 20 % of 5" in str(final["notes"])
    rows[3].update(reviewer="A", reason="unused")
    checks.save(review, {"origin": scope, "survivors": rows})
    with pytest.raises(ValueError, match=rows[3]["id"]):
        checks.main(args)


def test_structure_baseline(checks, tmp_path, monkeypatch):
    """At exactly a tenth we can continue, but a second loss must stop us."""
    import structures

    pool = Queue()
    pool.put(tmp_path)
    cases = {str(i): i for i in range(10)}
    seen = set()

    def run(folder, tasks, clean):
        """The first case differs within tolerance, the second is slow."""
        case = tasks[0]["case"]
        value = 0.00001 if case in seen else 0
        seen.add(case)
        return {"seconds": 21 if case == 1 else 20, "answer": value}

    monkeypatch.setattr(structures, "run", run)
    kept, notes = structures.baseline(pool, tmp_path, cases)
    assert len(kept) == 9 and notes == ["Left out 1: over 20 seconds"]
    checks.save(tmp_path / "0-1.json", {"seconds": 1, "answer": 1})
    monkeypatch.setattr(structures, "run", pytest.fail)
    with pytest.raises(ValueError, match="different answers"):
        structures.baseline(pool, tmp_path, cases)


def test_survivors_on_structures(checks, tmp_path, monkeypatch):
    """Use real worker processes, including a crash and an infinite loop."""
    from contextlib import ExitStack

    import structures

    package(tmp_path)
    monkeypatch.setattr(structures.record, "ROOT", tmp_path)
    monkeypatch.setattr(structures, "TESTS", tmp_path)
    monkeypatch.setattr(structures, "SECONDS", 5)
    code = (
        CODE
        + """
from types import SimpleNamespace
log = SimpleNamespace(disable_print=lambda: None)
def decompose(path):
    return SimpleNamespace(frameworks=[], build=lambda: count(1))
"""
    )
    (tmp_path / MODULE).write_text(code)
    rods = tmp_path / "src/pormake/rods_sheets"
    rods.mkdir()
    (rods / "periodic_builder.py").write_text("PeriodicBuildError = ValueError")
    (tmp_path / "results.py").write_text("""
def describe(value): return value
def as_written(value): return value
def find_change(a, b): return "different build" if a != b else ""
""")
    changes = {
        c.line: c
        for c in checks.Source(tmp_path, MODULE).changes()
        if c.replacement in ("5", "pass", "==", "4", "8")
    }
    rows = checks.survivors(
        dict.fromkeys(changes.values(), ""), checks.Tests({}, {}, 0), tmp_path
    )
    rows[0].update(reviewer="Reader", reason="unused")
    review = {"origin": {"commit": "a"}, "survivors": rows}
    path = tmp_path / "survivors.json"
    with ExitStack() as stack:
        pool = structures.copies(stack, 1)
        kept, notes = structures.baseline(pool, tmp_path, {"tiny": "tiny.cif"})
        assert not notes
        assert kept[0]["runs"][0]["answer"]["build"] == 3
        selected = structures.edits(rows)
        structures.compare(pool, review, path, "suite", selected, kept)
        saved = json.loads(path.read_text())
        answers = {r["line"]: r["structure"] for r in saved["survivors"]}
        assert answers[2]["result"] == "same"
        assert answers[6]["why"] == "timeout"
        assert answers[7]["why"] == "exit 17"
        assert answers[9].pop("seconds") > 0
        assert answers[9] == {
            "suite": "suite",
            "result": "changed",
            "case": "tiny",
            "why": "different build",
        }
        assert answers[12]["result"] == "unreached"
        assert (tmp_path / MODULE).read_text() == code
        for row in rows:
            del row["structure"]
        assert not list(
            structures.remaining(review, path, "suite", selected, kept)
        )
        assert (
            len(list(structures.remaining(review, path, "new", selected, kept)))
            == 5
        )


def test_limit_six_needs_no_deliberate_errors(checks, tmp_path, monkeypatch):
    package(tmp_path)
    monkeypatch.setattr(checks.record, "ROOT", tmp_path)
    monkeypatch.setattr(
        checks, "identity", lambda _: {"commit": "a", "folders": []}
    )
    monkeypatch.setattr(checks, "jobs", lambda _: (22, 0, []))
    monkeypatch.setattr(checks.record, "git", lambda *_: "")
    monkeypatch.setattr(checks.record, "hash_sources", lambda: "")
    monkeypatch.setattr(checks, "copies", lambda *_: None)
    monkeypatch.setattr(checks, "context_files", lambda *_: {})
    monkeypatch.setattr(
        checks, "contexts", lambda *_: checks.Tests({"a": 1}, {}, 95)
    )
    monkeypatch.setattr(
        checks, "sample", lambda *_: pytest.fail("drew changes")
    )
    checks.main(["--out", str(tmp_path), "--coverage-only"])
    outcome = json.loads((tmp_path / "limit-6.json").read_text())
    assert outcome["values"] == {
        "jobs that passed": 22,
        "jobs that did not": 0,
        "coverage in %": 95,
    }
    assert not (tmp_path / "survivors.json").exists()
