"""Rounds of testers count only for what their scripts show when they run again."""

import json
import os
import sys
import tarfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
FOLDER = ROOT / ".github" / "scripts" / "stable"
PRESENT = "present"
THOSE = "those"

GOOD = "assert 'pormake' != {!r}"
FAILS = "raise AssertionError('three bonds are missing')"
# Fails unless the package of the round has the correction.
CORRECTED = "import pathlib\nassert pathlib.Path('env/corrected').exists()"
SERIOUS = {"serious": True, "reason": "a bond is wrong"}
HARMLESS = {"serious": False, "reason": "a known limit"}

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="the maintainers measure this on macOS or Linux"
)


@pytest.fixture(scope="module", autouse=True)
def scripts():
    """Let the tests import the scripts by name, as they import each other."""
    sys.path.insert(0, str(FOLDER))
    yield
    sys.path.remove(str(FOLDER))
    for name in ("limits", "record", "testers"):
        sys.modules.pop(name, None)


@pytest.fixture
def scripts_for_tests(monkeypatch):
    """Return the program for rounds of two tasks.

    ``PRESENT`` is the hash of the package and ``THOSE`` that of the documents.
    """
    import testers

    monkeypatch.setattr(testers.record, "hash_sources", lambda: PRESENT)
    monkeypatch.setattr(testers, "hash_documents", lambda: THOSE)
    return testers


def write_tester(folder, tasks, findings=()):
    """Write a report with the scripts of tasks and findings, and return its folder.

    ``tasks`` are (question, text, script) and ``findings`` (kind, text, script), where a
    finding without a script has an empty one.
    """
    report = {"tasks": [], "findings": []}
    for part in report:
        (folder / part).mkdir(parents=True)
    for number, (question, text, script) in enumerate(tasks, 1):
        name = f"tasks/{number}.py"
        (folder / name).write_text(script, "utf-8")
        row = {"question": question, "text": text, "check": "counted by hand"}
        report["tasks"].append(row | {"script": name})
    for number, (kind, text, script) in enumerate(findings, 1):
        row = {"kind": kind, "text": text}
        if script:
            row["script"] = f"findings/{number}.py"
            (folder / row["script"]).write_text(script, "utf-8")
        report["findings"].append(row)
    (folder / "report.json").write_text(json.dumps(report), "utf-8")
    return folder


def write_round(
    rounds,
    number,
    findings=(),
    *,
    sources=PRESENT,
    documents=THOSE,
    verdicts=None,
    refused=None,
    reader="somebody else",
):
    """Write a round of two testers with one good task each, and return its folder.

    The second one has the ``findings``. The scripts run with the interpreter of the tests, and
    those with ``CORRECTED`` pass only with the present wheel.
    """
    folder = rounds / f"round-{number}"
    for tester in (1, 2):
        text = f"task of tester {tester} in round {number}"
        write_tester(
            folder / f"tester-{tester}",
            [(tester, text, GOOD.format(text))],
            findings if tester == 2 else (),
        )
        (folder / f"given/tester-{tester}").mkdir(parents=True)
    (folder / "env").mkdir()
    (folder / "env/bin").symlink_to(Path(sys.prefix) / "bin")
    made = {"commit": "0", "sources": sources, "documents": documents}
    (folder / "round.json").write_text(json.dumps(made), "utf-8")
    if reader is not None:
        judged = {
            "reader": reader,
            "findings": verdicts or {},
            "tasks": refused or {},
        }
        (folder / "judged.json").write_text(json.dumps(judged), "utf-8")
    return folder


@pytest.fixture
def program(monkeypatch, scripts_for_tests):
    """Use a separate, corrected package for replays without installing dependencies."""
    testers = scripts_for_tests

    def build(folder):
        return folder / "present.whl"

    def install(wheel, env):
        assert wheel.name == "present.whl"
        env.mkdir()
        (env / "bin").symlink_to(Path(sys.prefix) / "bin")
        (env / "corrected").touch()

    monkeypatch.setattr(testers, "build_wheel", build)
    monkeypatch.setattr(testers, "install", install)
    return testers


def repeat(program, rounds):
    """Return the three counts and all notes."""
    repeated = program.Repeated(rounds, 2).repeat()
    notes = "\n".join(note for each in repeated for note in each.notes)
    return tuple(program.count_rounds(repeated).values()), notes


def test_rounds_without_findings_are_counted(program, tmp_path):
    write_round(tmp_path, 1)
    assert repeat(program, tmp_path)[0] == (2, 0, 0)


def test_the_values_are_those_of_the_limit(program):
    """A round has as many tasks as the limit asks for."""
    from limits import LIMITS

    assert set(program.count_rounds([])) == set(LIMITS[10])
    tasks = len(program.TESTERS) * len(program.QUESTIONS)
    assert tasks * program.TASKS_PER_QUESTION == 60


def test_nothing_is_measured_without_rounds(program, tmp_path):
    assert repeat(program, tmp_path)[0] == (0, 0, 0)


@pytest.mark.parametrize("kind", [0, 1, 4])
def test_a_finding_that_nobody_judged_is_serious(program, tmp_path, kind):
    """Whatever kind its tester chose, somebody else has to read it."""
    write_round(tmp_path, 1, [(kind, "bonds", FAILS)])
    write_round(tmp_path, 2)
    values, notes = repeat(program, tmp_path)
    assert values == (2, 0, 1)
    assert "Nobody has read it" in notes
    assert "three bonds are missing" in notes


def test_a_finding_that_is_not_serious_ends_nothing(program, tmp_path):
    """The reason and the name of the reader stay in the report."""
    verdicts = {"tester-2/1": HARMLESS}
    write_round(
        tmp_path, 1, [(1, "bonds", GOOD.format("ok"))], verdicts=verdicts
    )
    values, notes = repeat(program, tmp_path)
    assert values == (2, 0, 0)
    assert "somebody else: a known limit" in notes


def test_a_defect_that_is_still_there_counts_across_rounds(program, tmp_path):
    """Later testers did not come across it, which does not solve it."""
    verdicts = {"tester-2/1": SERIOUS}
    write_round(
        tmp_path,
        1,
        [(1, "bonds", FAILS)],
        verdicts=verdicts,
        sources="earlier",
    )
    write_round(tmp_path, 2)
    write_round(tmp_path, 3)
    assert repeat(program, tmp_path)[0] == (2, 0, 1)


def test_a_corrected_defect_in_the_last_round_counts(program, tmp_path):
    """Even the last round uses a freshly built wheel for the second run."""
    verdicts = {"tester-2/1": SERIOUS}
    write_round(
        tmp_path,
        1,
        [(1, "bonds", CORRECTED)],
        verdicts=verdicts,
        sources="earlier",
    )
    values, notes = repeat(program, tmp_path)
    assert values == (2, 1, 0)
    assert "serious, solved" in notes


@pytest.mark.parametrize("is_last", [True, False])
def test_a_script_that_never_failed_shows_no_correction(
    program, tmp_path, is_last
):
    """Its tester printed the wrong answer, or took it for the right one."""
    verdicts = {"tester-2/1": SERIOUS}
    write_round(
        tmp_path, 1, [(1, "bonds", GOOD.format("x"))], verdicts=verdicts
    )
    if not is_last:
        write_round(tmp_path, 2)
    values, notes = repeat(program, tmp_path)
    assert values == (2, int(is_last), 1)
    assert "still there" in notes


@pytest.mark.parametrize("solved", ["", "the passage is gone"])
def test_a_reader_can_verify_a_documentation_fix(program, tmp_path, solved):
    verdicts = {"tester-2/1": SERIOUS | {"solved": solved}}
    write_round(tmp_path, 1, [(3, "a text", "")], verdicts=verdicts)
    assert repeat(program, tmp_path)[0] == (2, 1, int(not solved))


def test_a_wrong_finding_that_still_fails_blocks_nothing(program, tmp_path):
    """A tester who was wrong must not stop a release forever."""
    write_round(
        tmp_path, 1, [(3, "a text", FAILS)], verdicts={"tester-2/1": HARMLESS}
    )
    assert repeat(program, tmp_path)[0] == (2, 0, 0)


def test_a_serious_finding_that_still_fails_is_left(program, tmp_path):
    write_round(
        tmp_path, 1, [(3, "a text", FAILS)], verdicts={"tester-2/1": SERIOUS}
    )
    assert repeat(program, tmp_path)[0] == (2, 1, 1)


def test_four_findings_require_another_round(program, tmp_path):
    findings = [(1, str(i), CORRECTED) for i in range(4)]
    verdicts = {f"tester-2/{i}": SERIOUS for i in range(1, 5)}
    write_round(tmp_path, 1, findings, verdicts=verdicts)
    assert repeat(program, tmp_path)[0] == (2, 4, 0)
    write_round(tmp_path, 2)
    assert repeat(program, tmp_path)[0] == (2, 0, 0)


def test_a_round_that_nobody_read_does_not_count(program, tmp_path):
    write_round(tmp_path, 1, reader=None)
    values, notes = repeat(program, tmp_path)
    assert values == (0, 0, 0)
    assert "read by nobody" in notes


def test_a_task_that_was_turned_down_does_not_count(program, tmp_path):
    refused = {"tester-1/tasks/1.py": "compares PORMAKE with itself"}
    write_round(tmp_path, 1, refused=refused)
    values, notes = repeat(program, tmp_path)
    assert values == (1, 0, 0)
    assert "turned down, compares PORMAKE with itself" in notes


@pytest.mark.parametrize(
    "change",
    [
        {"reader": " "},
        {"reader": "tester-1"},
        {"verdicts": {"tester-2/1": {"serious": False, "reason": ""}}},
        {"verdicts": {"tester-2/1": {"serious": "no", "reason": "a"}}},
        {"verdicts": {"tester-2/1": SERIOUS | {"solved": " "}}},
        {"verdicts": {"tester-2/1": SERIOUS | {"solved": True}}},
        {"verdicts": {"tester-2/2": HARMLESS}},
        {"verdicts": {"tester-1/tasks/1.py": HARMLESS}},
        {"verdicts": {"tester-1/1": HARMLESS}},
        {"refused": {"tester-1/tasks/1.py": ""}},
        {"refused": {"tester-1/tasks/2.py": "a"}},
        {"refused": {"tester-2/1": "a"}},
        {"refused": ["tester-1/tasks/1.py"]},
    ],
)
def test_a_verdict_that_says_too_little_is_refused(program, tmp_path, change):
    """It has no reason or no reader, or is on something that is not there."""
    write_round(tmp_path, 1, [(1, "a finding", FAILS)], **change)
    with pytest.raises(ValueError, match=r"judged\.json"):
        repeat(program, tmp_path)


def test_earlier_tasks_must_pass_with_the_present_package(program, tmp_path):
    folder = write_round(tmp_path, 1, sources="old", documents="old")
    script = folder / "tester-1/tasks/1.py"
    script.write_text(CORRECTED + "  # pormake")
    assert repeat(program, tmp_path)[0] == (2, 0, 0)
    script.write_text(FAILS)
    assert repeat(program, tmp_path)[0] == (0, 0, 0)


def test_a_task_of_an_earlier_round_does_not_count_again(program, tmp_path):
    """Neither the same words with other marks nor the same script are a new task."""
    write_round(tmp_path, 1, sources="earlier")
    write_round(tmp_path, 2)
    first, second = tmp_path / "round-2/tester-1", tmp_path / "round-2/tester-2"
    report = json.loads((first / "report.json").read_text("utf-8"))
    report["tasks"][0]["text"] = "Task of tester 1, in round 1!"
    (first / "report.json").write_text(json.dumps(report), "utf-8")
    old = (tmp_path / "round-1/tester-2/tasks/1.py").read_text("utf-8")
    (second / "tasks/1.py").write_text(old + "\n", "utf-8")
    values, notes = repeat(program, tmp_path)
    assert values == (0, 0, 0)
    assert "round-2 — 0 tasks" in notes
    assert "round-2/tester-2/tasks/1.py — the same as round-1" in notes


def test_the_same_task_of_both_testers_counts_once(program, tmp_path):
    """They cannot see each other, but the limit is about different tasks."""
    folder = write_round(tmp_path, 1)
    for name in ("report.json", "tasks/1.py"):
        text = (folder / "tester-1" / name).read_text("utf-8")
        (folder / "tester-2" / name).write_text(text, "utf-8")
    assert "round-1 — 1 tasks" in repeat(program, tmp_path)[1]


def test_another_sign_makes_another_task(program):
    """Spaces and marks do not, but a shift to the other side is something else."""
    tasks = [
        (
            shift,
            program.Task(1, f"Shift a layer by {shift} Å", "a", ""),
            f"f({shift})",
        )
        for shift in ("+1", "-1")
    ]
    assert program.TaskCount().count(tasks) == (2, {})


def test_only_the_last_round_supplies_the_tasks(program, tmp_path):
    """It counts for nothing, but does not spoil the rounds after it either."""
    write_round(tmp_path, 1)
    write_round(tmp_path, 2)
    write_round(tmp_path, 3)
    (tmp_path / "round-2/tester-1/tasks/1.py").write_text(FAILS, "utf-8")
    assert repeat(program, tmp_path)[0] == (2, 0, 0)


def test_the_last_round_is_reported(program):
    """Earlier task counts do not affect the last round."""
    rounds = [
        program.Round(number, tasks, serious=0, left=0)
        for number, tasks in ((1, 3), (2, 2), (3, 4))
    ]
    assert tuple(program.count_rounds(rounds).values()) == (4, 0, 0)


def test_a_round_that_is_gone_is_noticed(program, tmp_path):
    """Nobody can drop the round that found something."""
    write_round(tmp_path, 1)
    write_round(tmp_path, 3)
    with pytest.raises(ValueError, match="missing"):
        repeat(program, tmp_path)


def test_only_five_tasks_of_each_question_count(program):
    """Many easy tasks do not make up for a question that nobody tried."""
    tasks = [
        (
            f"{question} {number}",
            program.Task(question, f"{question} {number}", "a", ""),
            f"{question}{number}x",
        )
        for question, times in ((1, 28), (2, 2))
        for number in range(times)
    ]
    assert program.TaskCount().count(tasks) == (7, {})


@pytest.mark.parametrize(
    "script",
    [
        "import pormake",
        "assert True  # pormake",
        "assert 2 > 1",
        "assert 'pormake' == 'a structure'",
        "assert 'pormake' is (",
    ],
)
def test_a_script_that_shows_nothing_is_no_task(program, tmp_path, script):
    """It checks nothing, does not use PORMAKE, fails, or cannot be read."""
    folder = write_round(tmp_path, 1)
    (folder / "tester-1/tasks/1.py").write_text(script, "utf-8")
    notes = repeat(program, tmp_path)[1]
    assert "round-1 — " in notes
    assert "round-1/tester-1/tasks/1.py" in notes


@pytest.mark.parametrize(
    "script",
    [
        "import pormake as pm\nassert pm",
        "import pormake\nnp.testing.assert_allclose(1, 1)",
        "subprocess.run(['example/script/1.py'])\nassert made",
        "import pormake\nif not made:\n    raise SystemExit(1)",
    ],
)
def test_every_way_to_check_something_counts(program, script):
    assert program.checks_something(script)


TASK = {"question": 1, "text": "a", "check": "b", "script": "tasks/1.py"}


@pytest.mark.parametrize(
    "change",
    [
        {"tasks": [TASK | {"question": 7}]},
        {"tasks": [TASK | {"text": " "}]},
        {"tasks": [TASK | {"check": ""}]},
        {"tasks": [TASK | {"script": "tasks/9.py"}]},
        {"tasks": [TASK, TASK | {"script": "../round.json"}]},
        {"tasks": [TASK, TASK]},
        {"tasks": []},
        {"findings": [{"kind": 5, "text": "a"}]},
        {"findings": [{"kind": 1, "text": "a", "script": "tasks/1.py"}]},
        {"findings": None},
    ],
)
def test_a_report_with_a_mistake_is_refused(program, tmp_path, change):
    """Nothing is left out in silence, not even a script that is in no report."""
    folder = write_round(tmp_path, 1) / "tester-1"
    report = json.loads((folder / "report.json").read_text("utf-8"))
    (folder / "report.json").write_text(json.dumps(report | change), "utf-8")
    with pytest.raises(ValueError, match="tester-1"):
        repeat(program, tmp_path)


def test_a_tester_without_a_report_is_noticed(program, tmp_path):
    folder = write_round(tmp_path, 1)
    (folder / "tester-2/report.json").unlink()
    with pytest.raises(ValueError, match="tester-2"):
        repeat(program, tmp_path)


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
    (tmp_path / "given").mkdir()
    env = Path(sys.prefix)
    answer = program.run_again(
        tmp_path / "given", folder, "tasks/1.py", env, 1.5
    )
    assert "did not end" in answer
    assert child.exists()
    last = child.stat().st_mtime_ns
    time.sleep(0.3)
    assert child.stat().st_mtime_ns == last


def test_a_script_gets_what_its_tester_got(program, tmp_path, monkeypatch):
    """It finds no file of its tester and no setting of the shell that measures."""
    monkeypatch.setenv("PYTHONPATH", "somewhere")
    code = (
        "import os, pathlib, subprocess, sys\n"
        "assert pathlib.Path('crystals/a.cif').read_text() == 'data_a'\n"
        "assert not pathlib.Path('result.cif').exists()\n"
        "assert 'PYTHONPATH' not in os.environ\n"
        "ask = 'import sys; print(sys.prefix)'\n"
        "for name in ('env/bin/python', 'python'):\n"
        "    out = subprocess.check_output([name, '-c', ask], text=True)\n"
        "    assert pathlib.Path(out.strip()).samefile(sys.prefix), out\n"
        "pathlib.Path('left.txt').touch()\n"
    )
    folder = write_tester(tmp_path / "tester", [(1, "a", code)])
    (folder / "result.cif").touch()
    given = tmp_path / "given"
    (given / "crystals").mkdir(parents=True)
    (given / "crystals/a.cif").write_text("data_a", "utf-8")
    env = Path(sys.prefix)
    assert not program.run_again(given, folder, "tasks/1.py", env)
    assert not [*tmp_path.rglob("left.txt")]


def test_no_tester_gets_a_crystal_of_a_sample(program, tmp_path):
    """Their names are all that anybody may know of them before the measurement."""
    names, known = (
        (ROOT / f"tests/data/samples/mofs-{name}.txt").read_text("utf-8")
        for name in ("fourth", "development")
    )
    with pytest.raises(ValueError, match=r"no \.cif files"):
        program.choose_crystals(tmp_path, "round-1 tester-1")
    for name in ("one.cif", known.splitlines()[0]):
        (tmp_path / name).touch()
    assert len(program.choose_crystals(tmp_path, "round-1 tester-1")) == 2
    (tmp_path / names.splitlines()[0]).touch()
    with pytest.raises(ValueError, match="1 crystals are in a sample"):
        program.choose_crystals(tmp_path, "round-1 tester-1")


def test_every_public_document_is_there(program):
    """The folder of a round cannot be made without one of them."""
    assert [name for name in program.PUBLIC if not (ROOT / name).exists()] == []


@pytest.fixture
def quick(scripts_for_tests, monkeypatch, tmp_path):
    """Return the program with commands that need no network, and a folder with a crystal."""
    program = scripts_for_tests
    monkeypatch.setattr(program.record, "git", lambda *_: "")
    crystals = tmp_path / "crystals"
    crystals.mkdir()
    (crystals / "a.cif").write_text("data_a", "utf-8")

    def run(*command):
        if command[:2] == ("uv", "build"):
            (Path(command[-1]) / "pormake.whl").touch()
        elif command[0] == "git":
            text = tmp_path / "README.md"
            text.write_text("Read this.", "utf-8")
            with tarfile.open(command[2].removeprefix("--output="), "w") as tar:
                tar.add(text, text.name)
        elif command[:2] == ("uv", "venv"):
            Path(command[-1]).mkdir()

    monkeypatch.setattr(program, "run", run)
    return program, crystals


def test_a_tester_starts_with_what_the_scripts_get_again(quick, tmp_path):
    """Both have the documents, the crystals and the brief, and no script yet."""
    program, crystals = quick
    folder = program.prepare(tmp_path / "rounds", crystals)
    names = {"README.md", "TASK.md", "used.md", "crystals/a.cif"}
    for tester in program.TESTERS:
        given = folder / "given" / tester
        files = {
            path.relative_to(given).as_posix()
            for path in given.rglob("*")
            if path.is_file()
        }
        assert files == names
        assert all((folder / tester / name).is_file() for name in names)
        assert (folder / tester / "tasks").is_dir()


def test_a_round_that_could_not_be_made_leaves_nothing(
    quick, tmp_path, monkeypatch
):
    """The next attempt would take it for a round without reports."""
    program, crystals = quick
    works = program.install

    def fail(*_):
        raise RuntimeError("no network")

    monkeypatch.setattr(program, "install", fail)
    rounds = tmp_path / "rounds"
    with pytest.raises(RuntimeError, match="no network"):
        program.prepare(rounds, crystals)
    assert not [*rounds.iterdir()]
    monkeypatch.setattr(program, "install", works)
    assert program.prepare(rounds, crystals).name == "round-1"


def test_the_briefs_ask_for_what_the_program_reads(program, tmp_path):
    """Both examples can be read, and the numbers are those of the program."""
    examples = [
        part.split("```")[0]
        for name in ("testers.md", "readers.md")
        for part in (FOLDER / name).read_text("utf-8").split("```json\n")[1:]
    ]
    report = json.loads(examples[0])
    report["findings"].append({"kind": 0, "text": "no script shows it"})
    for tester in program.TESTERS:
        write_tester(tmp_path / tester, [])
        (tmp_path / tester / "report.json").write_text(json.dumps(report))
        for name in ("tasks/01.py", "findings/1.py"):
            (tmp_path / tester / name).touch()
    reports = {
        tester: program.read_report(tmp_path / tester)
        for tester in program.TESTERS
    }
    judged = json.loads(examples[1])
    judged["tasks"] = {
        name.replace("07", "01"): why for name, why in judged["tasks"].items()
    }
    (tmp_path / "judged.json").write_text(json.dumps(judged), "utf-8")
    assert program.read_judged(tmp_path, reports).findings["tester-2/1"].serious
    program.Verdict(**json.loads(examples[2]))
    brief = (FOLDER / "testers.md").read_text("utf-8")
    assert program.TASKS_PER_QUESTION == 5
    assert "Five for each question count" in brief
