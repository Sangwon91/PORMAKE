"""Repeat what testers did, and count the rounds that found no serious defect.

    make stable ARGS="testers --rounds ROUNDS --prepare --crystals CRYSTALS"
    make stable ARGS="testers --rounds ROUNDS --out FOLDER"

The first command makes the folder of the next round. In it, each of two testers gets a folder
with the public documents, the installed package, some crystals and ``testers.md``, which says
what to do and what to write into ``report.json``.

The second one believes no report. It runs every script again, with the package of the present
commit. A task counts if its script checks something and runs to its end. A finding counts as a
serious defect if its script still fails, whatever its tester thought of it. Only ``judged.json``
in the folder of the round says otherwise, with the reason that a second reader gives:

    {"tester-1/findings/1.py": {"serious": false, "reader": "...", "reason": "..."}}
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import record

TESTERS = ("tester-1", "tester-2")
QUESTIONS = range(1, 7)
TASKS_PER_QUESTION = 5
CRYSTALS = 40
SECONDS = 600
PUBLIC = ("README.md", "CHANGELOG.md", "LICENSE", "docs", "example", "skills")
SAMPLES = record.ROOT / "tests" / "data" / "samples"
# What a tester may need to check an answer without PORMAKE.
LIBRARIES = ("networkx", "pymatgen", "spglib")


@dataclass(frozen=True)
class Task:
    """Something that a tester wanted to do, and the script that did it."""

    question: int
    text: str
    script: str

    def __post_init__(self) -> None:
        """Refuse a question that is none of the six, and an empty text."""
        if self.question not in QUESTIONS or not self.text.strip():
            raise ValueError(f"no question or no text: {self}")


@dataclass(frozen=True)
class Finding:
    """Something that went wrong, and the script that fails while it does.

    ``kind`` is the number of the serious defect in ``docs/handbook/stable.md``, or 0 if the
    tester takes it for an ordinary issue.
    """

    kind: int
    text: str
    script: str

    def __post_init__(self) -> None:
        """Refuse a kind that is not in the Handbook, and an empty text."""
        if self.kind not in range(5) or not self.text.strip():
            raise ValueError(f"no kind or no text: {self}")


@dataclass(frozen=True)
class Round:
    """What is left of a round after its scripts ran again."""

    number: int
    tasks: int
    serious: int
    notes: tuple[str, ...]


def read_report(folder: Path) -> tuple[list[Task], list[Finding]]:
    """Return what a tester wrote. Raises ``ValueError`` if a part is wrong or missing."""
    try:
        report = json.loads((folder / "report.json").read_text("utf-8"))
        tasks = [Task(**each) for each in report["tasks"]]
        findings = [Finding(**each) for each in report["findings"]]
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{folder}: report.json, {error!r}") from error
    for script in [each.script for each in (*tasks, *findings)]:
        path = (folder / script).resolve()
        if not path.is_file() or not path.is_relative_to(folder.resolve()):
            raise ValueError(f"{folder}: there is no script {script}")
    return tasks, findings


def read_judged(folder: Path, scripts: Iterable[str]) -> dict[str, bool]:
    """Return for each finding that was read a second time whether it is serious.

    Raises ``ValueError`` for a verdict without a reader or a reason, or on no finding.
    """
    path = folder / "judged.json"
    if not path.exists():
        return {}
    judged = json.loads(path.read_text("utf-8"))
    if lost := sorted(set(judged) - set(scripts)):
        raise ValueError(f"{path}: no finding has the script {lost}")
    for script, verdict in judged.items():
        if not verdict.get("reader") or not verdict.get("reason"):
            raise ValueError(f"{path}: {script} needs a reader and a reason")
        if not isinstance(verdict.get("serious"), bool):
            raise ValueError(f"{path}: {script} is neither serious nor not")
    return {script: verdict["serious"] for script, verdict in judged.items()}


def checks_something(script: str) -> bool:
    """Return whether a script uses PORMAKE and can fail when the answer is wrong."""
    try:
        parts = ast.walk(ast.parse(script))
    except SyntaxError:
        return False
    return "pormake" in script and any(
        isinstance(part, (ast.Assert, ast.Raise)) for part in parts
    )


def run_again(folder: Path, script: str, seconds: float = SECONDS) -> str:
    """Return why a script stopped, or an empty text if it ran to its end.

    It runs in a copy of the folder of its tester, so that no script needs what another one
    left there, and with the package of this repository. Whatever it started ends with it.
    """
    kept = shutil.ignore_patterns("env", "__pycache__")
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("PYTHON")
    }
    commands = Path(sys.executable).parent
    environment["PATH"] = f"{commands}{os.pathsep}{environment['PATH']}"
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as place,
        tempfile.TemporaryFile() as output,
    ):
        copy = shutil.copytree(folder, Path(place) / "tester", ignore=kept)
        # Scripts call ``env/bin/pormake``, which has to be the package that is measured.
        (copy / "env").symlink_to(sys.prefix)
        process = subprocess.Popen(
            [sys.executable, script],
            cwd=copy,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(seconds)
        except subprocess.TimeoutExpired:
            return f"did not end within {seconds:g} seconds"
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        if not code:
            return ""
        output.seek(0)
        lines = output.read().decode(errors="replace").split("\n")
        last = next((line for line in reversed(lines) if line.strip()), "")
        return f"exit {code}: {last.strip()}"


def simplify(text: str) -> str:
    """Return a text without what makes no other task of it: case, spaces and marks."""
    return "".join(letter for letter in text.lower() if letter.isalnum())


def count_tasks(tasks: Iterable[tuple[Task, str]], known: set[str]) -> int:
    """Return how many tasks of one tester count, and add all of them to ``known``.

    Each comes with the text of its script. More than five on one question do not make up for
    another question, and a task or script that was there before does not count again.
    """
    counted = Counter()
    for task, script in tasks:
        names = {simplify(task.text), simplify(script)}
        counted[task.question] += not names & known
        known |= names
    return sum(min(number, TASKS_PER_QUESTION) for number in counted.values())


def repeat_round(
    folder: Path, known: set[str], pool: ThreadPoolExecutor
) -> Round:
    """Run all scripts of a round again and return what counts, as a `Round`."""
    reports = {name: read_report(folder / name) for name in TESTERS}
    scripts = [
        (name, each.script)
        for name, parts in reports.items()
        for each in (*parts[0], *parts[1])
    ]
    reasons = pool.map(
        lambda pair: run_again(folder / pair[0], pair[1]), scripts
    )
    stopped = dict(zip(scripts, reasons, strict=True))
    judged = read_judged(
        folder,
        [
            f"{name}/{each.script}"
            for name in TESTERS
            for each in reports[name][1]
        ],
    )
    total, serious, notes = 0, 0, []
    for name, (tasks, findings) in reports.items():
        solved = []
        for task in tasks:
            text = (folder / name / task.script).read_text("utf-8")
            reason = stopped[name, task.script]
            if not checks_something(text):
                reason = "checks nothing"
            if reason:
                notes.append(f"{folder.name}/{name}/{task.script} — {reason}")
            else:
                solved.append((task, text))
        total += count_tasks(solved, known)
        for finding in findings:
            script = f"{name}/{finding.script}"
            shown = stopped[name, finding.script]
            counts = judged.get(script, bool(shown))
            serious += counts
            verdict = "serious" if counts else "not serious"
            if script not in judged:
                verdict += ", read by nobody else"
            notes.append(
                f"{folder.name}/{script} — {finding.text} (kind {finding.kind}, "
                f"{verdict}; {shown or 'the script no longer fails'})"
            )
    return Round(number_of(folder), total, serious, tuple(notes))


def number_of(folder: Path) -> int:
    """Return the number of a round from the name of its folder."""
    return int(folder.name.removeprefix("round-"))


def list_rounds(rounds: Path) -> list[Path]:
    """Return the folders of all rounds in their order.

    Raises ``ValueError`` if one is missing, since a round that found something must stay.
    """
    folders = sorted(rounds.glob("round-*"), key=number_of)
    if [number_of(each) for each in folders] != list(
        range(1, len(folders) + 1)
    ):
        raise ValueError(f"a round is missing in {rounds}")
    return folders


def count_rounds(rounds: Sequence[Round]) -> dict[str, float]:
    """Return the values of the limit: the rounds at the end that found nothing serious."""
    clean = []
    for each in reversed(rounds):
        if each.serious:
            break
        clean.append(each.tasks)
    return {
        "rounds in succession without a serious defect": len(clean),
        "tasks in the smallest of them": min(clean, default=0),
    }


def measure(rounds: Path, processes: int) -> tuple[dict[str, float], list[str]]:
    """Return the values and the notes for all rounds in a folder.

    Rounds with other files of the package count for nothing but the tasks that they used up.
    """
    present = record.hash_sources()
    known, repeated, notes = set(), [], []
    with ThreadPoolExecutor(processes) as pool:
        for folder in list_rounds(rounds):
            made = json.loads((folder / "round.json").read_text("utf-8"))
            if made["sources"] == present:
                repeated.append(repeat_round(folder, known, pool))
                notes += [
                    f"{folder.name} — {repeated[-1].tasks} tasks, "
                    f"{repeated[-1].serious} serious defects",
                    *repeated[-1].notes,
                ]
                continue
            notes.append(f"{folder.name} — other files of the package")
            repeated.clear()
            for name in TESTERS:
                for task in read_report(folder / name)[0]:
                    script = (folder / name / task.script).read_text("utf-8")
                    known |= {simplify(task.text), simplify(script)}
    return count_rounds(repeated), notes


def choose_crystals(crystals: Path, seed: str) -> list[Path]:
    """Return some crystals for a tester, the same ones for the same ``seed``.

    Raises ``ValueError`` if the folder has one of the samples, which nobody may open.
    """
    kept = {
        line.strip()
        for sample in SAMPLES.glob("*.txt")
        for line in sample.read_text("utf-8").splitlines()
    }
    files = sorted(crystals.glob("*.cif"))
    if secret := [each.name for each in files if each.name in kept]:
        raise ValueError(
            f"{len(secret)} crystals are in a sample: {secret[:3]}"
        )
    return random.Random(seed).sample(files, min(CRYSTALS, len(files)))


def prepare(rounds: Path, crystals: Path) -> Path:
    """Make the folder of the next round from the present commit and return it."""
    if record.git(
        "status", "--porcelain", "--", "src/pormake", "pyproject.toml", *PUBLIC
    ):
        raise RuntimeError(
            "commit the changes of the package and documents first"
        )
    earlier = list_rounds(rounds)
    used = [
        f"- {task.text}"
        for folder in earlier
        for name in TESTERS
        for task in read_report(folder / name)[0]
    ]
    folder = rounds / f"round-{len(earlier) + 1}"
    folder.mkdir(parents=True)

    def run(*command: str) -> None:
        """Run a command in this repository and stop if it fails."""
        subprocess.run(command, check=True, cwd=record.ROOT)

    run("uv", "build", "--wheel", "--out-dir", str(folder))
    (wheel,) = folder.glob("*.whl")
    for name in TESTERS:
        place = folder / name
        place.mkdir()
        run(
            "git",
            "archive",
            f"--output={folder / 'public.tar'}",
            "HEAD",
            *PUBLIC,
        )
        shutil.unpack_archive(folder / "public.tar", place, filter="data")
        shutil.copy(Path(__file__).with_suffix(".md"), place / "TASK.md")
        (place / "used.md").write_text("\n".join(used) + "\n", "utf-8")
        (place / "crystals").mkdir()
        for crystal in choose_crystals(crystals, f"{folder.name} {name}"):
            shutil.copy(crystal, place / "crystals")
        run("uv", "venv", "--python", "3.12", str(place / "env"))
        python = place / "env" / "bin" / "python"
        run(
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            str(wheel),
            *LIBRARIES,
        )
    made = {
        "commit": record.git("rev-parse", "HEAD"),
        "sources": record.hash_sources(),
    }
    (folder / "round.json").write_text(
        json.dumps(made, indent=2) + "\n", "utf-8"
    )
    return folder


def main(arguments: Sequence[str]) -> None:
    """Prepare the next round, or measure limit 10 with all that are there."""
    parser = argparse.ArgumentParser(prog="testers", description=__doc__)
    parser.add_argument("--rounds", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--prepare", action="store_true")
    parser.add_argument("--crystals", type=Path)
    parser.add_argument("--processes", type=int, default=2)
    given = parser.parse_args(arguments)
    if given.prepare:
        if given.crystals is None:
            parser.error("--prepare needs --crystals")
        print(prepare(given.rounds, given.crystals))
        return
    values, notes = measure(given.rounds, given.processes)
    record.write_outcome(given.out, 10, values, notes)
    print(json.dumps(values, indent=2))
