"""Repeat what testers did, and count the rounds that found no serious defect.

    make stable ARGS="testers --rounds ROUNDS --prepare --crystals CRYSTALS"
    make stable ARGS="testers --rounds ROUNDS --out FOLDER"

The first command makes the folder of the next round. In it, each of two testers gets a folder
with the public documents, the installed package, some crystals and ``testers.md``, which says
what to do and what to write into ``report.json``. When both are done, a reader who wrote
neither the code nor a report follows ``readers.md`` and writes ``judged.json``.

The second command believes no report. It runs every script again in a clean copy, with the
package that was made for the last round. A round counts if

- it was made with the present files of the package, and with the documents of the last round,
- a reader has read it, and 60 tasks are left whose script checks something, runs to its end
  and was not turned down,
- every finding was judged, and none is a serious defect.

A serious defect that is not corrected in the end, or found in the fifth round or later, leaves
no round that counts, whatever came after it.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import record

TESTERS = ("tester-1", "tester-2")
QUESTIONS = range(1, 7)
TASKS_PER_QUESTION = 5
TASKS = len(TESTERS) * len(QUESTIONS) * TASKS_PER_QUESTION
LAST_ROUND = 5
CRYSTALS = 40
SECONDS = 600
# Decision records and plans are public as well, but tell how the code was tested.
PUBLIC = (
    "README.md",
    "CHANGELOG.md",
    "LICENSE.md",
    "docs/examples.md",
    "docs/features.md",
    "docs/handbook",
    "example",
    "skills",
)
SAMPLES = record.ROOT / "tests" / "data" / "samples"
# What a tester may need to check an answer without PORMAKE.
LIBRARIES = ("networkx", "pymatgen", "spglib")
# All that a script gets of the environment in which this program runs.
VARIABLES = ("HOME", "LANG", "LC_ALL", "PATH", "TMPDIR")


def is_text(value: object) -> bool:
    """Return whether something was written there."""
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class Task:
    """Something that a tester wanted to do, how it was checked, and the script that did it."""

    question: int
    text: str
    check: str
    script: str

    def __post_init__(self) -> None:
        """Refuse a question that is none of the six, and an empty text."""
        if self.question not in QUESTIONS:
            raise ValueError(f"no question: {self}")
        if not is_text(self.text) or not is_text(self.check):
            raise ValueError(f"no text or no check: {self}")


@dataclass(frozen=True)
class Finding:
    """Something that went wrong, and the script that fails while it does.

    ``kind`` is the number of the serious defect in ``docs/handbook/stable.md``, or 0 if the
    tester takes it for an ordinary issue. ``script`` is empty if none can show it.
    """

    kind: int
    text: str
    script: str = ""

    def __post_init__(self) -> None:
        """Refuse a kind that is not in the Handbook, and an empty text."""
        if self.kind not in range(5) or not is_text(self.text):
            raise ValueError(f"no kind or no text: {self}")


@dataclass(frozen=True)
class Verdict:
    """What a reader says of a finding.

    ``solved`` tells how a serious defect was corrected if its script cannot show it, for
    example because it followed a text that says something else now.
    """

    serious: bool
    reason: str
    solved: str = ""

    def __post_init__(self) -> None:
        """Refuse a verdict without a reason."""
        if not isinstance(self.serious, bool) or not is_text(self.reason):
            raise ValueError(f"no verdict or no reason: {self}")


@dataclass(frozen=True)
class Judged:
    """What a reader wrote about a round. Nobody has read it without a ``reader``.

    ``findings`` has a verdict for the name of a finding, such as ``tester-1/2`` for the
    second one of the first tester, and ``tasks`` the reason for each script that was turned
    down, such as ``tester-1/tasks/07.py``.
    """

    reader: str = ""
    findings: dict[str, Verdict] = field(default_factory=dict)
    tasks: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Round:
    """What is left of a round after its scripts ran again.

    ``serious`` counts the serious defects that were found, and ``left`` those of them that
    are still there.
    """

    number: int
    tasks: int
    serious: int
    left: int
    is_valid: bool = True
    notes: tuple[str, ...] = ()


def read_report(folder: Path) -> tuple[list[Task], list[Finding]]:
    """Return what a tester wrote. Raises ``ValueError`` if a part is wrong or missing."""
    try:
        report = json.loads((folder / "report.json").read_text("utf-8"))
        tasks = [Task(**each) for each in report["tasks"]]
        findings = [Finding(**each) for each in report["findings"]]
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{folder}: report.json, {error!r}") from error
    listed = [task.script for task in tasks]
    listed += [finding.script for finding in findings if finding.script]
    there = {
        path.relative_to(folder).as_posix()
        for part in ("tasks", "findings")
        for path in (folder / part).glob("*.py")
    }
    if strange := set(listed) ^ there:
        raise ValueError(
            f"{folder}: listed but not there, or the other way round: "
            f"{sorted(strange)}"
        )
    if len(set(listed)) != len(listed):
        raise ValueError(f"{folder}: a script is listed twice")
    return tasks, findings


def read_judged(folder: Path, reports: dict) -> Judged:
    """Return what the reader of a round wrote, or an empty answer if nobody did.

    Raises ``ValueError`` for a reader who is one of the testers, a verdict without a reason,
    or one on something that is not in the reports.
    """
    path = folder / "judged.json"
    if not path.exists():
        return Judged()
    try:
        given = json.loads(path.read_text("utf-8"))
        judged = Judged(
            given["reader"],
            {name: Verdict(**each) for name, each in given["findings"].items()},
            given["tasks"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error!r}") from error
    if not is_text(judged.reader) or judged.reader in TESTERS:
        raise ValueError(f"{path}: it needs a reader who is no tester")
    if not all(map(is_text, judged.tasks.values())):
        raise ValueError(f"{path}: a task was turned down without a reason")
    known = {
        f"{name}/{part}"
        for name, (tasks, findings) in reports.items()
        for part in (
            *(task.script for task in tasks),
            *range(1, len(findings) + 1),
        )
    }
    if lost := sorted({*judged.findings, *judged.tasks} - known):
        raise ValueError(f"{path}: the reports do not have {lost}")
    return judged


def checks_something(script: str) -> bool:
    """Return whether a script uses PORMAKE and can fail when the answer is wrong."""
    try:
        parts = ast.walk(ast.parse(script))
    except SyntaxError:
        return False
    return "pormake" in script and any(
        isinstance(part, (ast.Assert, ast.Raise)) for part in parts
    )


def run_again(
    given: Path, folder: Path, script: str, env: Path, seconds: float = SECONDS
) -> str:
    """Return why a script stopped, or an empty text if it ran to its end.

    It runs in a copy of what its tester was ``given``, with the scripts of the tester but
    nothing that they left behind, and with the package in ``env``. Whatever it started ends
    with it.
    """
    commands = env / "bin"
    environment = {
        name: os.environ[name] for name in VARIABLES if name in os.environ
    }
    environment["PATH"] = f"{commands}{os.pathsep}{environment['PATH']}"
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as place,
        tempfile.TemporaryFile() as output,
    ):
        copy = shutil.copytree(given, Path(place) / "tester")
        for part in ("tasks", "findings"):
            (copy / part).mkdir()
            for path in (folder / part).glob("*.py"):
                shutil.copy(path, copy / part)
        # Scripts call ``env/bin/pormake``, as they were told.
        (copy / "env").symlink_to(env.resolve())
        process = subprocess.Popen(
            [commands.resolve() / "python", script],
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


def names_of(task: Task, script: str) -> set[str]:
    """Return by what a task is known again: its text and script but for spaces and case."""
    return {
        re.sub(r"[^\w+-]", "", task.text.lower()),
        "".join(script.split()),
    }


def count_tasks(tasks: Iterable[tuple[Task, str]], known: set[str]) -> int:
    """Return how many tasks of one tester count, and add all of them to ``known``.

    Each comes with the text of its script. More than five on one question do not make up for
    another question, and a task or script that was there before does not count again.
    """
    counted = Counter()
    for task, script in tasks:
        names = names_of(task, script)
        counted[task.question] += not names & known
        known |= names
    return sum(min(number, TASKS_PER_QUESTION) for number in counted.values())


class Repeated:
    """All rounds in a folder, repeated with the package that was made for the last one."""

    def __init__(self, rounds: Path, processes: int) -> None:
        """Keep the tasks that were there before, over all rounds."""
        self.folders = list_rounds(rounds)
        self.processes = processes
        self.known: set[str] = set()
        self.made = [
            json.loads((folder / "round.json").read_text("utf-8"))
            for folder in self.folders
        ]

    def is_valid(self, made: dict[str, str]) -> bool:
        """Return whether a round is about the present package and the last documents."""
        return (
            made["sources"] == record.hash_sources()
            and made["documents"] == self.made[-1]["documents"]
        )

    def repeat(self) -> list[Round]:
        """Return what counts of each round.

        Nothing runs if the last round is about another package, since there is none to run
        the scripts with.
        """
        if not self.made or not self.is_valid(self.made[-1]):
            return []
        with ThreadPoolExecutor(self.processes) as pool:
            return [
                self._repeat_round(folder, self.is_valid(made), pool)
                for folder, made in zip(self.folders, self.made, strict=True)
            ]

    def _repeat_round(
        self, folder: Path, is_valid: bool, pool: ThreadPoolExecutor
    ) -> Round:
        """Run the scripts of a round. Of one that is not valid only the findings matter."""
        reports = {name: read_report(folder / name) for name in TESTERS}
        judged = read_judged(folder, reports)
        env = self.folders[-1] / "env"
        wanted = [
            (name, each.script)
            for name, (tasks, findings) in reports.items()
            for each in (*(tasks if is_valid else ()), *findings)
            if each.script
        ]
        answers = pool.map(
            lambda pair: run_again(
                folder / "given" / pair[0], folder / pair[0], pair[1], env
            ),
            wanted,
        )
        stopped = dict(zip(wanted, answers, strict=True))
        total, serious, left, notes = 0, 0, 0, []
        for name, (tasks, findings) in reports.items():
            solved, why = self._sort_tasks(folder, name, tasks, stopped, judged)
            total += count_tasks(solved, self.known)
            notes += why if is_valid else []
            for number, finding in enumerate(findings, 1):
                key = f"{name}/{number}"
                verdict = judged.findings.get(
                    key, Verdict(True, "Nobody has read it.")
                )
                shown = stopped.get((name, finding.script))
                is_left = not verdict.solved and (shown is None or bool(shown))
                serious += verdict.serious
                left += verdict.serious and is_left
                notes.append(
                    f"{folder.name}/{key} — kind {finding.kind}, "
                    f"{'serious' if verdict.serious else 'not serious'}"
                    f"{', solved' if verdict.serious and not is_left else ''}. "
                    f"{finding.text} — {judged.reader or 'No reader'}: "
                    f"{verdict.reason} {verdict.solved} "
                    f"({shown or 'no script fails'})"
                )
        head = f"{folder.name} — {total} tasks, {serious} serious defects"
        if not is_valid:
            head += ", with another package or other documents"
        elif not judged.reader:
            head += ", read by nobody"
        return Round(
            number_of(folder),
            total if judged.reader else 0,
            serious,
            left,
            is_valid,
            (head, *notes),
        )

    @staticmethod
    def _sort_tasks(folder, name, tasks, stopped, judged):
        """Return the tasks that were solved with their scripts, and notes on the others."""
        solved, notes = [], []
        for task in tasks:
            script = (folder / name / task.script).read_text("utf-8")
            reason = stopped.get((name, task.script), "")
            if not checks_something(script):
                reason = "checks nothing"
            if refused := judged.tasks.get(f"{name}/{task.script}"):
                reason = f"turned down, {refused}"
            if reason:
                notes.append(f"{folder.name}/{name}/{task.script} — {reason}")
            else:
                solved.append((task, script))
        return solved, notes


def number_of(folder: Path) -> int:
    """Return the number of a round from the name of its folder."""
    return int(folder.name.removeprefix("round-"))


def list_rounds(rounds: Path) -> list[Path]:
    """Return the folders of all rounds in their order.

    Raises ``ValueError`` if one is missing, since a round that found something must stay.
    """
    folders = sorted(rounds.glob("round-*"), key=number_of)
    numbers = [number_of(each) for each in folders]
    if numbers != list(range(1, len(folders) + 1)):
        raise ValueError(f"a round is missing in {rounds}")
    return folders


def count_rounds(rounds: Sequence[Round]) -> dict[str, float]:
    """Return the values of the limit: the rounds at the end that found nothing serious."""
    clean = []
    is_over = any(
        each.left or (each.serious and each.number >= LAST_ROUND)
        for each in rounds
    )
    for each in reversed(rounds):
        if is_over or each.serious or not each.is_valid or each.tasks < TASKS:
            break
        clean.append(each.tasks)
    return {
        "rounds in succession without a serious defect": len(clean),
        "tasks in the smallest of them": min(clean, default=0),
    }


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


def run(*command: str) -> None:
    """Run a command in this repository and stop if it fails."""
    subprocess.run(command, check=True, cwd=record.ROOT)


def prepare(rounds: Path, crystals: Path) -> Path:
    """Make the folder of the next round from the present commit and return it.

    It holds the environment ``env`` in which the scripts run again, for each tester a folder
    ``given`` that nobody writes to, and the folder in which the tester works. If anything
    fails, nothing is left of it.
    """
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
    chosen = {
        name: choose_crystals(crystals, f"{len(earlier) + 1} {name}")
        for name in TESTERS
    }
    folder = rounds.resolve() / f"round-{len(earlier) + 1}"
    folder.mkdir(parents=True)
    try:
        run("uv", "build", "--wheel", "--out-dir", str(folder))
        (wheel,) = folder.glob("*.whl")
        archive = folder / "public.tar"
        run("git", "archive", f"--output={archive}", "HEAD", *PUBLIC)
        install(wheel, folder / "env")
        for name in TESTERS:
            given = folder / "given" / name
            shutil.unpack_archive(archive, given, filter="data")
            brief = Path(__file__).with_suffix(".md")
            shutil.copy(brief, given / "TASK.md")
            (given / "used.md").write_text("\n".join(used) + "\n", "utf-8")
            (given / "crystals").mkdir()
            for crystal in chosen[name]:
                shutil.copy(crystal, given / "crystals")
            shutil.copytree(given, folder / name)
            for part in ("tasks", "findings"):
                (folder / name / part).mkdir()
            install(wheel, folder / name / "env")
        made = {
            "commit": record.git("rev-parse", "HEAD"),
            "sources": record.hash_sources(),
            "documents": hash_documents(),
        }
        text = json.dumps(made, indent=2)
        (folder / "round.json").write_text(text + "\n", "utf-8")
    except BaseException:
        shutil.rmtree(folder)
        raise
    return folder


def install(wheel: Path, env: Path) -> None:
    """Make an environment with the package and the libraries for checks."""
    run("uv", "venv", "--python", "3.12", str(env))
    python = str(env / "bin" / "python")
    run("uv", "pip", "install", "--python", python, str(wheel), *LIBRARIES)


def hash_documents() -> str:
    """Return a hash of the documents and briefs that testers get."""
    listed = record.git(
        "ls-tree", "-r", "HEAD", *PUBLIC, ".github/scripts/stable/testers.md"
    )
    return hashlib.sha256(listed.encode("utf-8")).hexdigest()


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
    rounds = Repeated(given.rounds.resolve(), given.processes).repeat()
    values = count_rounds(rounds)
    notes = [note for each in rounds for note in each.notes]
    record.write_outcome(given.out, 10, values, notes)
    print(json.dumps(values, indent=2))
