"""Rounds of testers count only for what their scripts show when they run again."""

import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
FOLDER = ROOT / ".github" / "scripts" / "stable"
SOURCES = "present"

GOOD = "assert 'pormake' != {!r}"
FAILS = "raise AssertionError('three bonds are missing')"


@pytest.fixture(scope="module", autouse=True)
def scripts():
    """Let the tests import the scripts by name, as they import each other."""
    sys.path.insert(0, str(FOLDER))
    yield
    sys.path.remove(str(FOLDER))
    for name in ("limits", "record", "testers"):
        sys.modules.pop(name, None)


@pytest.fixture
def program(monkeypatch):
    """Return the program, for a package whose files have the hash ``SOURCES``."""
    import testers

    monkeypatch.setattr(testers.record, "hash_sources", lambda: SOURCES)
    return testers


def write_tester(folder, tasks, findings=()):
    """Write a report with the scripts of tasks and findings, and return its folder.

    ``tasks`` are (question, text, script) and ``findings`` (kind, text, script).
    """
    report = {"tasks": [], "findings": []}
    for part, key, rows in (
        ("tasks", "question", tasks),
        ("findings", "kind", findings),
    ):
        (folder / part).mkdir(parents=True)
        for number, (value, text, script) in enumerate(rows, 1):
            name = f"{part}/{number}.py"
            (folder / name).write_text(script, "utf-8")
            report[part].append({key: value, "text": text, "script": name})
    (folder / "report.json").write_text(json.dumps(report), "utf-8")
    return folder


def write_round(rounds, number, findings=(), sources=SOURCES):
    """Write a round of two testers with one good task each, and return its folder."""
    folder = rounds / f"round-{number}"
    for tester in (1, 2):
        text = f"task of tester {tester} in round {number}"
        write_tester(
            folder / f"tester-{tester}",
            [(tester, text, GOOD.format(text))],
            findings if tester == 2 else (),
        )
    made = {"commit": "0", "sources": sources}
    (folder / "round.json").write_text(json.dumps(made), "utf-8")
    return folder


def values(program, rounds):
    """Return both values of the limit for a folder with rounds."""
    return tuple(program.measure(rounds, 4)[0].values())


def test_rounds_without_findings_are_counted(program, tmp_path):
    """The names are those of the limit, so that they can be written down."""
    from limits import LIMITS

    write_round(tmp_path, 1)
    write_round(tmp_path, 2)
    assert values(program, tmp_path) == (2, 2)
    assert set(program.measure(tmp_path, 4)[0]) == set(LIMITS[10])


def test_nothing_is_measured_without_rounds(program, tmp_path):
    assert values(program, tmp_path) == (0, 0)


@pytest.mark.parametrize("kind", [0, 1, 4])
def test_a_finding_that_still_shows_ends_the_succession(
    program, tmp_path, kind
):
    """Whatever kind its tester chose, it counts until somebody else has read it."""
    write_round(tmp_path, 1)
    write_round(tmp_path, 2, [(kind, "bonds", FAILS)])
    write_round(tmp_path, 3)
    assert values(program, tmp_path) == (1, 2)
    (note,) = [n for n in program.measure(tmp_path, 4)[1] if "findings" in n]
    assert "bonds" in note
    assert "three bonds are missing" in note


def test_a_finding_whose_script_no_longer_fails_does_not_count(
    program, tmp_path
):
    """It stays visible for the readers of the report."""
    write_round(tmp_path, 1, [(1, "bonds", GOOD.format("a finding"))])
    assert values(program, tmp_path) == (1, 2)
    assert "no longer fails" in "".join(program.measure(tmp_path, 4)[1])


@pytest.mark.parametrize(
    ("script", "serious", "rounds"),
    [(FAILS, False, 1), (FAILS, True, 0), (GOOD.format("x"), True, 0)],
)
def test_a_second_reader_decides(program, tmp_path, script, serious, rounds):
    """This holds in both directions, also for a text that no script can show."""
    folder = write_round(tmp_path, 1, [(3, "a finding", script)])
    verdict = {"serious": serious, "reader": "somebody", "reason": "because"}
    (folder / "judged.json").write_text(
        json.dumps({"tester-2/findings/1.py": verdict}), "utf-8"
    )
    assert values(program, tmp_path)[0] == rounds


@pytest.mark.parametrize(
    ("script", "change", "message"),
    [
        ("tester-2/findings/1.py", {"reason": ""}, "needs a reader"),
        ("tester-2/findings/1.py", {"reader": ""}, "needs a reader"),
        ("tester-2/findings/1.py", {"serious": "no"}, "neither serious"),
        ("tester-1/findings/1.py", {}, "no finding"),
    ],
)
def test_a_verdict_that_says_too_little_is_refused(
    program, tmp_path, script, change, message
):
    folder = write_round(tmp_path, 1, [(1, "a finding", FAILS)])
    verdict = {"serious": False, "reader": "a", "reason": "b", **change}
    (folder / "judged.json").write_text(json.dumps({script: verdict}), "utf-8")
    with pytest.raises(ValueError, match=message):
        program.measure(tmp_path, 4)


def test_other_files_of_the_package_start_the_count_again(program, tmp_path):
    """A clean round says nothing about other code, and does not count across it."""
    write_round(tmp_path, 1)
    write_round(tmp_path, 2, sources="other")
    write_round(tmp_path, 3)
    assert values(program, tmp_path) == (1, 2)


def test_a_task_of_an_earlier_round_does_not_count_again(program, tmp_path):
    """Neither the same words with other marks nor the same script are a new task."""
    folder = tmp_path / "round-1"
    write_round(tmp_path, 1, sources="earlier")
    write_round(tmp_path, 2)
    first, second = tmp_path / "round-2/tester-1", tmp_path / "round-2/tester-2"
    report = json.loads((first / "report.json").read_text("utf-8"))
    report["tasks"][0]["text"] = "Task of tester 1, in round 1!"
    (first / "report.json").write_text(json.dumps(report), "utf-8")
    old = (folder / "tester-2/tasks/1.py").read_text("utf-8")
    (second / "tasks/1.py").write_text(old + "\n", "utf-8")
    assert values(program, tmp_path) == (1, 0)


def test_the_same_task_of_both_testers_counts_once(program, tmp_path):
    """They cannot see each other, but the limit is about different tasks."""
    folder = write_round(tmp_path, 1)
    for name in ("report.json", "tasks/1.py"):
        text = (folder / "tester-1" / name).read_text("utf-8")
        (folder / "tester-2" / name).write_text(text, "utf-8")
    assert values(program, tmp_path) == (1, 1)


def test_the_smallest_round_is_reported(program, tmp_path):
    """A full round does not make up for one in which little was tried."""
    write_round(tmp_path, 1)
    write_round(tmp_path, 2)
    write_round(tmp_path, 3)
    (tmp_path / "round-2/tester-1/tasks/1.py").write_text(FAILS, "utf-8")
    assert values(program, tmp_path) == (3, 1)


def test_a_round_that_is_gone_is_noticed(program, tmp_path):
    """Nobody can drop the round that found something."""
    write_round(tmp_path, 1)
    write_round(tmp_path, 3)
    with pytest.raises(ValueError, match="missing"):
        program.measure(tmp_path, 4)


def test_only_five_tasks_of_each_question_count(program):
    """Many easy tasks do not make up for a question that nobody tried."""
    tasks = [
        (
            program.Task(question, f"{question} {number}", ""),
            f"{question}{number}x",
        )
        for question, times in ((1, 28), (2, 2))
        for number in range(times)
    ]
    assert program.count_tasks(tasks, set()) == 7


@pytest.mark.parametrize(
    "script",
    [
        "import pormake",
        "assert True",
        "assert 'pormake' == 'a structure'",
        "assert 'pormake' is (",
    ],
)
def test_a_script_that_shows_nothing_is_no_task(program, tmp_path, script):
    """It checks nothing, does not use PORMAKE, fails, or cannot be read."""
    folder = write_round(tmp_path, 1)
    (folder / "tester-1/tasks/1.py").write_text(script, "utf-8")
    assert values(program, tmp_path) == (1, 1)
    assert any(
        "tester-1/tasks/1.py" in n for n in program.measure(tmp_path, 4)[1]
    )


@pytest.mark.parametrize(
    "change",
    [
        {"tasks": [{"question": 7, "text": "a", "script": "tasks/1.py"}]},
        {"tasks": [{"question": 1, "text": " ", "script": "tasks/1.py"}]},
        {"tasks": [{"question": 1, "text": "a", "script": "tasks/9.py"}]},
        {"tasks": [{"question": 1, "text": "a", "script": "../round.json"}]},
        {"findings": [{"kind": 5, "text": "a", "script": "tasks/1.py"}]},
        {"findings": None},
    ],
)
def test_a_report_with_a_mistake_is_refused(program, tmp_path, change):
    """Nothing is left out in silence."""
    folder = write_round(tmp_path, 1) / "tester-1"
    report = json.loads((folder / "report.json").read_text("utf-8"))
    (folder / "report.json").write_text(json.dumps(report | change), "utf-8")
    with pytest.raises(ValueError, match="tester-1"):
        program.measure(tmp_path, 4)


def test_a_tester_without_a_report_is_noticed(program, tmp_path):
    folder = write_round(tmp_path, 1)
    (folder / "tester-2/report.json").unlink()
    with pytest.raises(ValueError, match="tester-2"):
        program.measure(tmp_path, 4)


POSIX = pytest.mark.skipif(
    os.name == "nt", reason="the maintainers measure this on macOS or Linux"
)


@POSIX
def test_a_script_that_hangs_ends_with_all_that_it_started(program, tmp_path):
    """A web server that a script forgot would hold its port for the next one."""
    child = tmp_path / "alive"
    code = (
        "import subprocess, sys, time\n"
        "beat = 'import pathlib, sys, time\\n'\n"
        "beat += 'while True: pathlib.Path(sys.argv[1]).touch(); time.sleep(.05)'\n"
        f"subprocess.Popen([sys.executable, '-c', beat, {str(child)!r}])\n"
        "time.sleep(60)\n"
    )
    folder = write_tester(tmp_path / "tester", [(1, "a", code)])
    assert "did not end" in program.run_again(folder, "tasks/1.py", 1.5)
    assert child.exists()
    last = child.stat().st_mtime_ns
    time.sleep(0.3)
    assert child.stat().st_mtime_ns == last


@POSIX
def test_a_script_finds_its_files_and_the_measured_package(program, tmp_path):
    """It calls the command by the name that the brief gives, and leaves nothing behind."""
    code = (
        "import pathlib, subprocess, sys\n"
        "assert pathlib.Path('crystals/a.cif').read_text() == 'data_a'\n"
        "ask = 'import sys; print(sys.prefix)'\n"
        "for name in ('env/bin/python', 'python'):\n"
        "    out = subprocess.check_output([name, '-c', ask], text=True)\n"
        "    assert pathlib.Path(out.strip()).samefile(sys.prefix), out\n"
        "pathlib.Path('left.txt').touch()\n"
    )
    folder = write_tester(tmp_path / "tester", [(1, "a", code)])
    (folder / "crystals").mkdir()
    (folder / "crystals/a.cif").write_text("data_a", "utf-8")
    (folder / "env").mkdir()
    assert not program.run_again(folder, "tasks/1.py")
    assert not (folder / "left.txt").exists()


def test_no_tester_gets_a_crystal_of_a_sample(program, tmp_path):
    """Their names are all that anybody may know of them before the measurement."""
    names = (ROOT / "tests/data/samples/mofs-fourth.txt").read_text("utf-8")
    for name in ("one.cif", "two.cif"):
        (tmp_path / name).touch()
    assert len(program.choose_crystals(tmp_path, "round-1 tester-1")) == 2
    (tmp_path / names.splitlines()[0]).touch()
    with pytest.raises(ValueError, match="1 crystals are in a sample"):
        program.choose_crystals(tmp_path, "round-1 tester-1")


def test_the_brief_asks_for_what_the_program_reads(program, tmp_path):
    """The example in it is a report, and its numbers are those of the program."""
    brief = (FOLDER / "testers.md").read_text("utf-8")
    example = brief.split("```json\n")[1].split("```")[0]
    folder = write_tester(tmp_path / "tester", [])
    (folder / "report.json").write_text(example, "utf-8")
    for name in ("tasks/01.py", "findings/1.py"):
        (folder / name).touch()
    tasks, findings = program.read_report(folder)
    assert (tasks[0].question, findings[0].kind) == (1, 1)
    assert "five for each of the six questions" in brief
    assert program.TASKS_PER_QUESTION * len(program.QUESTIONS) == 30
    assert "to `tasks/30.py`" in brief
