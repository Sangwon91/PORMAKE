"""Run one clean part or an ordered list of tests in a disposable copy."""

import json
import sys
import time
from pathlib import Path

import coverage
import pytest


class Cases:
    """Select by full node ID, including parameters, and time each phase."""

    def __init__(self, selected):
        """An empty selection means the whole part for coverage."""
        self.selected = selected
        self.times = {}
        self.setups = {}
        self.passed = set()
        self.progress = None
        self.context = ""
        self.missing = []

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, items):
        """Put the tests in the requested order, even across files."""
        if self.selected:
            tests = {item.nodeid: item for item in items}
            self.missing = [name for name in self.selected if name not in tests]
            items[:] = (
                [] if self.missing else [tests[name] for name in self.selected]
            )

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef):
        """A session fixture can serve tests that never execute its body."""
        if self.selected or fixturedef.scope == "function":
            return (yield)
        cov = coverage.Coverage.current()
        before = self.context
        scope = (
            "module" if fixturedef.scope in {"module", "class"} else "shared"
        )
        self.context = before.rpartition("|")[0] + "|" + scope
        cov.switch_context(self.context)
        start = time.monotonic()
        try:
            return (yield)
        finally:
            path = before.partition("::")[0]
            self.setups[path] = max(
                self.setups.get(path, 0), time.monotonic() - start
            )
            self.context = before
            cov.switch_context(before)

    def pytest_runtest_logstart(self, nodeid):
        """Give the parent a heartbeat even if the next test hangs."""
        self.progress.write(json.dumps(nodeid) + "\n")
        self.progress.flush()
        self.context = f"{nodeid}|setup"

    def pytest_runtest_logreport(self, report):
        """Include fixtures in the time, and exclude skipped tests."""
        name = report.nodeid
        self.times[name] = self.times.get(name, 0) + report.duration
        if report.when == "call" and report.passed:
            self.passed.add(name)

    def run(self, paths):
        """Stop at the first failure, and save timings only on success."""
        options = [
            "--dist=no",
            "-x",
            "-q",
            "--tb=short",
            "-p",
            "no:cacheprovider",
        ]
        if self.selected:
            paths = sorted({test.partition("::")[0] for test in self.selected})
        else:
            options += ["--cov=pormake", "--cov-context=test", "--cov-report="]
        with Path("progress").open("w", encoding="utf-8") as self.progress:
            code = pytest.main(options + paths, plugins=[self])
        if self.missing:
            Path("missing").write_text(self.missing[0], encoding="utf-8")
            sys.exit(5)
        if code:
            sys.exit(code)
        times = {k: v for k, v in self.times.items() if k in self.passed}
        Path("times.json").write_text(json.dumps(times), encoding="utf-8")
        if not self.selected:
            Path("setups.json").write_text(json.dumps(self.setups), "utf-8")


if __name__ == "__main__":
    Cases(json.loads(Path("selection").read_text("utf-8"))).run(sys.argv[1:])
