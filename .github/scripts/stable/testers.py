"""Repeat what testers did, and count the rounds that found no serious defect.

    make stable ARGS="testers --rounds ROUNDS --prepare --crystals CRYSTALS"
    make stable ARGS="testers --rounds ROUNDS --out FOLDER"

The first command makes the folder of the next round. In it, each of two testers gets a folder
with the public documents, the installed package, some crystals and ``testers.md``, which says
what to do and what to write into ``report.json``. When both are done, a reader who wrote
neither the code nor a report follows ``readers.md`` and writes ``judged.json``.

The second command believes no report. It runs every script again in a clean copy, with the
package that was made for the last round. A round counts if

- it was made with the present files of the package and the present documents,
- a reader has read it, and 60 tasks are left whose script checks something, runs to its end
  and was not turned down,
- every finding was judged, and none is a serious defect.

A serious defect that is not corrected in the end, or found in the fifth round or later, leaves
no round that counts, whatever came after it. It is corrected if its script fails with the
package of its own round and ends with that of the last one, or if a reader says how.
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
BRIEFS = tuple(
    f".github/scripts/stable/{name}.md" for name in ("testers", "readers")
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
        """Refuse a verdict without a reason, and an empty text on a correction."""
        if not isinstance(self.serious, bool) or not is_text(self.reason):
            raise ValueError(f"no verdict or no reason: {self}")
        if self.solved != "" and not is_text(self.solved):
            raise ValueError(f"solved needs a text: {self}")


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
            {
                name: Verdict(**each)
                for name, each in given.get("findings", {}).items()
            },
            dict(given.get("tasks", {}).items()),
        )
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error!r}") from error
    if not is_text(judged.reader) or judged.reader in TESTERS:
        raise ValueError(f"{path}: it needs a reader who is no tester")
    if not all(map(is_text, judged.tasks.values())):
        raise ValueError(f"{path}: a task was turned down without a reason")
    scripts = {
        f"{name}/{task.script}"
        for name, (tasks, _) in reports.items()
        for task in tasks
    }
    numbers = {
        f"{name}/{number}"
        for name, (_, findings) in reports.items()
        for number in range(1, len(findings) + 1)
    }
    lost = {*judged.tasks} - scripts | {*judged.findings} - numbers
    if lost:
        raise ValueError(f"{path}: the reports do not have {sorted(lost)}")
    return judged


def checks_something(script: str) -> bool:
    """Return whether a script uses PORMAKE and may fail when the answer is wrong.

    This finds only empty tasks. Whether a check is worth something, a reader has to say.
    """
    try:
        parts = [*ast.walk(ast.parse(script))]
    except SyntaxError:
        return False
    return ("pormake" in script or "example/" in script) and any(
        isinstance(part, ast.Raise)
        or (
            isinstance(part, ast.Assert)
            and not isinstance(part.test, ast.Constant)
        )
        or (
            isinstance(part, ast.Call)
            and ast.unparse(part.func).split(".")[-1].startswith("assert")
        )
        for part in parts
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


class TaskCount:
    """The tasks that count, over all rounds.

    More than five of one tester on one question do not make up for another question, and a
    task or script that was there before does not count again.
    """

    def __init__(self) -> None:
        """Start before the first round."""
        self.known: dict[str, str] = {}

    def count(self, tasks: Iterable[tuple[str, Task, str]]) -> tuple[int, dict]:
        """Return how many tasks of one tester count, and which were there before.

        Each comes with its place, such as ``round-1/tester-1/tasks/07.py``, and the text of
        its script. The answer names the place of the earlier one.
        """
        counted = dict.fromkeys(QUESTIONS, 0)
        repeated = {}
        for place, task, script in tasks:
            names = names_of(task, script)
            if earlier := sorted(names & self.known.keys()):
                repeated[place] = self.known[earlier[0]]
            else:
                counted[task.question] += 1
            self.known |= dict.fromkeys(names - self.known.keys(), place)
        total = sum(
            min(number, TASKS_PER_QUESTION) for number in counted.values()
        )
        return total, repeated


class Repeated:
    """All rounds in a folder, repeated with the package that was made for the last one."""

    def __init__(self, rounds: Path, processes: int) -> None:
        """Read what each round was made with."""
        self.folders = list_rounds(rounds)
        self.processes = processes
        self.counter = TaskCount()
        present = {
            "sources": record.hash_sources(),
            "documents": hash_documents(),
        }
        #: The rounds about the present package and documents.
        self.valid = {
            folder
            for folder in self.folders
            if present.items() <= read_json(folder / "round.json").items()
        }

    def repeat(self) -> list[Round]:
        """Return what counts of each round.

        Nothing runs if the last round is about something else, since the present package is
        in none of the environments then.
        """
        if not self.folders:
            return []
        last = self.folders[-1]
        if last not in self.valid:
            note = f"{last.name} — made with another package or other documents"
            return [Round(number_of(last), 0, 0, 0, False, (note,))]
        with ThreadPoolExecutor(self.processes) as pool:
            return [self._repeat_round(folder, pool) for folder in self.folders]

    def _repeat_round(self, folder: Path, pool: ThreadPoolExecutor) -> Round:
        """Run the scripts of a round. Of one that is not valid only the findings matter."""
        reports = {name: read_report(folder / name) for name in TESTERS}
        judged = read_judged(folder, reports)
        findings = {
            f"{name}/{number}": (name, finding)
            for name, (_, found) in reports.items()
            for number, finding in enumerate(found, 1)
        }
        total, notes = 0, []
        for name, (tasks, _) in reports.items():
            if folder in self.valid:
                counted, why = self._count(folder, name, tasks, judged, pool)
                total += counted
                notes += why
            else:
                # Nobody shall choose them again, whether they were right or not.
                self.counter.count(self._read(folder, name, tasks))
        serious, left, why = self._judge(folder, findings, judged, pool)
        head = f"{folder.name} — {total} tasks, {serious} serious defects"
        if folder not in self.valid:
            head += ", with another package or other documents"
        elif not judged.reader:
            head += ", read by nobody"
        return Round(
            number_of(folder),
            total if judged.reader else 0,
            serious,
            left,
            folder in self.valid,
            (head, *notes, *why),
        )

    def _run(self, folder, scripts, env, pool) -> dict[tuple[str, str], str]:
        """Return why each script of a round, given with its tester, stopped in ``env``."""
        return dict(
            zip(
                scripts,
                pool.map(
                    lambda pair: run_again(
                        folder / "given" / pair[0],
                        folder / pair[0],
                        pair[1],
                        env / "env",
                    ),
                    scripts,
                ),
                strict=True,
            )
        )

    @staticmethod
    def _read(folder, name, tasks) -> list[tuple[str, Task, str]]:
        """Return the tasks of a tester with their places and the text of their scripts."""
        return [
            (
                f"{folder.name}/{name}/{task.script}",
                task,
                (folder / name / task.script).read_text("utf-8"),
            )
            for task in tasks
        ]

    def _count(
        self, folder, name, tasks, judged, pool
    ) -> tuple[int, list[str]]:
        """Return how many tasks of a tester count, and notes on the others."""
        scripts = [(name, task.script) for task in tasks]
        stopped = self._run(folder, scripts, self.folders[-1], pool)
        solved, notes = [], []
        for place, task, script in self._read(folder, name, tasks):
            reason = stopped[name, task.script]
            if not checks_something(script):
                reason = "checks nothing"
            if refused := judged.tasks.get(f"{name}/{task.script}"):
                reason = f"turned down, {refused}"
            if reason:
                notes.append(f"{place} — {reason}")
            else:
                solved.append((place, task, script))
        total, repeated = self.counter.count(solved)
        notes += [
            f"{place} — the same as {repeated[place]}" for place in repeated
        ]
        return total, notes

    def _judge(
        self, folder, findings, judged, pool
    ) -> tuple[int, int, list[str]]:
        """Return how many findings are serious and are still there, with notes on all."""
        scripts = [
            (name, each.script)
            for name, each in findings.values()
            if each.script
        ]
        now = self._run(folder, scripts, self.folders[-1], pool)
        then = now
        if folder != self.folders[-1]:
            then = self._run(folder, scripts, folder, pool)
        serious, left, notes = 0, 0, []
        for key, (name, finding) in findings.items():
            verdict = judged.findings.get(
                key, Verdict(True, "Nobody has read it.")
            )
            before = then.get((name, finding.script), "")
            after = now.get((name, finding.script), "")
            is_solved = bool(verdict.solved or (before and not after))
            serious += verdict.serious
            left += verdict.serious and not is_solved
            state = "serious" if verdict.serious else "not serious"
            if verdict.serious:
                state += ", solved" if is_solved else ", still there"
            shown = after or (
                "its script ends now" if before else "no script fails"
            )
            notes.append(
                f"{folder.name}/{key} — kind {finding.kind}, {state}. {finding.text} — "
                f"{judged.reader or 'No reader'}: "
                f"{' '.join(filter(None, (verdict.reason, verdict.solved)))} ({shown})"
            )
        return serious, left, notes


def read_json(path: Path) -> dict:
    """Return the object in a file."""
    return json.loads(path.read_text("utf-8"))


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

    Raises ``ValueError`` if there are none, or if one is in a sample, which nobody may open.
    """
    kept = {
        line.strip()
        for sample in SAMPLES.glob("*.txt")
        for line in sample.read_text("utf-8").splitlines()
    }
    files = sorted(crystals.glob("*.cif"))
    if not files:
        raise ValueError(f"no .cif files in {crystals}")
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
    require_commit()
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
            brief = record.git("show", f"HEAD:{BRIEFS[0]}")
            (given / "TASK.md").write_text(brief + "\n", "utf-8")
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


def require_commit() -> None:
    """Refuse a package, document or brief with changes that are in no commit."""
    documents = record.git(
        "status", "--porcelain", "--untracked-files=no", "--", *PUBLIC, *BRIEFS
    )
    package = record.git(
        "status", "--porcelain", "--", "src/pormake", "pyproject.toml"
    )
    if documents or package:
        raise RuntimeError(
            f"commit these changes first:\n{package}\n{documents}"
        )


def install(wheel: Path, env: Path) -> None:
    """Make an environment with the package and the libraries for checks."""
    run("uv", "venv", "--python", "3.12", str(env))
    python = str(env / "bin" / "python")
    run("uv", "pip", "install", "--python", python, str(wheel), *LIBRARIES)


def hash_documents() -> str:
    """Return a hash of the documents and briefs that testers get."""
    listed = record.git("ls-tree", "-r", "HEAD", *PUBLIC, *BRIEFS)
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
    require_commit()
    rounds = Repeated(given.rounds.resolve(), given.processes).repeat()
    values = count_rounds(rounds)
    notes = [note for each in rounds for note in each.notes]
    record.write_outcome(given.out, 10, values, notes)
    print(json.dumps(values, indent=2))
