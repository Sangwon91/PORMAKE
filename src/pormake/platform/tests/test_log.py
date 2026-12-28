"""Logging behavior with isolated handlers.

Most cases run in a fresh process because pytest configures the root logger.
For a single handler we can also give the module an isolated logger.
"""

import logging
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from pormake.platform import log

PREAMBLE = """\
import logging
from pathlib import Path
import pormake
from pormake import log
"""


def run(code, cwd):
    """Run ``code`` after importing pormake; return what it prints."""
    result = subprocess.run(
        [sys.executable, "-c", PREAMBLE + textwrap.dedent(code)],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout + result.stderr


@pytest.fixture
def read_only_dir(tmp_path):
    """A directory in which nothing can be created."""
    path = tmp_path / "read_only"
    path.mkdir()
    path.chmod(0o500)
    yield path
    path.chmod(0o700)


def test_import_creates_no_file(tmp_path):
    """Importing the library leaves the working directory alone."""
    run("", tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_import_works_in_a_read_only_directory(read_only_dir):
    """A read-only working directory does not break the import."""
    run("", read_only_dir)


def test_info_messages_reach_the_console_by_default(tmp_path):
    """Scripts and notebooks without logging set up still see progress."""
    stderr = run("log.logger.info('working')", tmp_path)

    assert stderr == ">>> working\n"


def test_debug_messages_stay_off_the_console(tmp_path):
    """The default console level is INFO."""
    stderr = run("log.logger.debug('detail')", tmp_path)

    assert stderr == ""


def test_disable_print_silences_info_until_enabled_again(tmp_path):
    """The console switches keep working."""
    stderr = run(
        """
        log.disable_print()
        log.logger.info('hidden')
        log.enable_print()
        log.logger.info('shown')
        """,
        tmp_path,
    )

    assert "hidden" not in stderr
    assert ">>> shown\n" in stderr


def test_disable_print_keeps_warnings(tmp_path):
    """They say that a structure is not usable, as in earlier versions."""
    stderr = run(
        """
        log.disable_print()
        log.logger.warning("flat cell")
        """,
        tmp_path,
    )

    assert stderr == ">>> flat cell\n"


def test_disable_print_keeps_warnings_for_the_application(tmp_path):
    """The switch is about our console; an application sees what matters."""
    stderr = run(
        """
        logging.basicConfig(format="app %(message)s")
        log.disable_print()
        log.logger.warning("flat cell")
        """,
        tmp_path,
    )

    assert stderr == "app flat cell\n"


def test_less_can_be_said_for_a_while(tmp_path):
    """Other threads, and what comes afterwards, are not affected."""
    stderr = run(
        """
        import threading

        def report():
            log.logger.info("another thread")

        with log.only_messages_from(logging.ERROR):
            log.logger.info("progress")
            log.logger.warning("flat cell")
            log.logger.error("no cell")
            thread = threading.Thread(target=report)
            thread.start()
            thread.join()
            with log.only_warnings():
                log.logger.warning("still flat")
        log.logger.info("again")
        """,
        tmp_path,
    )

    assert stderr.split(">>> ")[1:] == [
        "no cell\n",
        "another thread\n",
        "again\n",
    ]


def test_scripts_may_close_the_file_handler_that_is_not_there(tmp_path):
    """Published packages do so on import, when every import made a log."""
    run(
        """
        log.file_log_handler.close()
        log.file_log_handler.setLevel(logging.WARNING)
        log.start_file_log("trace.txt")
        log.stop_file_log()
        log.file_log_handler.close()
        """,
        tmp_path,
    )


def test_the_missing_file_log_does_not_make_the_logger_verbose(tmp_path):
    """Its placeholder must not count as a handler that wants everything."""
    stderr = run(
        """
        logging.basicConfig(format="app %(message)s")
        log.logger.debug("detail")
        """,
        tmp_path,
    )

    assert stderr == ""


def test_an_application_with_logging_configured_gets_each_record_once(
    tmp_path,
):
    """Records go to the application's handlers and are not printed twice."""
    stderr = run(
        """
        logging.basicConfig(format="app %(name)s %(message)s")
        log.logger.info('working')
        """,
        tmp_path,
    )

    assert stderr == "app pormake working\n"


def test_an_application_that_only_logs_to_a_file_keeps_the_console(tmp_path):
    """A root file handler prints nothing, so it does not replace ours."""
    stderr = run(
        """
        logging.basicConfig(filename="app.log", level="INFO")
        log.logger.info('working')
        """,
        tmp_path,
    )

    assert stderr == ">>> working\n"
    assert "working" in (tmp_path / "app.log").read_text()


def test_disable_print_also_silences_the_application_handlers(tmp_path):
    """Where a notebook host owns the handlers, the switch still works."""
    stderr = run(
        """
        logging.basicConfig(format="app %(message)s")
        log.disable_print()
        log.logger.info('hidden')
        """,
        tmp_path,
    )

    assert "hidden" not in stderr


def test_start_file_log_writes_every_level_to_the_given_path(tmp_path):
    """The file trace is available on request."""
    run(
        """
        log.start_file_log('trace.txt')
        log.logger.debug('detail')
        log.stop_file_log()
        log.logger.info('after')
        """,
        tmp_path,
    )

    text = (tmp_path / "trace.txt").read_text()
    assert "detail" in text
    assert "after" not in text
    assert list(tmp_path.iterdir()) == [tmp_path / "trace.txt"]


def test_file_print_switches_change_what_the_file_records(tmp_path):
    """The file switches keep working on an active file log."""
    run(
        """
        log.start_file_log('trace.txt')
        log.disable_file_print()
        log.logger.info('skipped')
        log.logger.warning('kept')
        log.enable_file_print()
        log.logger.debug('restored')
        """,
        tmp_path,
    )

    text = (tmp_path / "trace.txt").read_text()
    assert "skipped" not in text
    assert "kept" in text
    assert "restored" in text


def test_enable_file_print_starts_runtime_log_when_none_is_active(tmp_path):
    """Callers of the old switch still get ``runtime.log``."""
    run("log.enable_file_print(); log.logger.debug('detail')", tmp_path)

    assert "detail" in (tmp_path / "runtime.log").read_text()


def test_disable_file_print_without_a_file_log_creates_nothing(tmp_path):
    """Turning file output off never turns it on."""
    run("log.disable_file_print()", tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_every_module_logs_through_the_logger_of_the_package():
    """A filter of ``only_messages_from`` does not reach any other."""
    package = Path(log.__file__).parents[1]
    others = [
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "tests" not in path.parts and "getLogger" in path.read_text("utf-8")
    ]
    assert others == ["platform/log.py"]


def test_a_new_file_log_is_independent_of_the_previous_one(
    monkeypatch, tmp_path
):
    """Warnings stay in the first log and the next one can take detail again."""
    monkeypatch.setattr(log, "logger", logging.Logger("isolated"))
    monkeypatch.setattr(log, "file_log_handler", logging.NullHandler())
    first, second = tmp_path / "first", tmp_path / "second"
    try:
        log.disable_file_print()
        log.start_file_log(first)
        log.disable_file_print()
        log.logger.info("routine")
        log.logger.warning("important")
        log.start_file_log(second)
        log.logger.debug("detail")
    finally:
        log.stop_file_log()
    assert "important" in first.read_text()
    assert "routine" not in first.read_text()
    assert "detail" not in first.read_text()
    assert "detail" in second.read_text()
