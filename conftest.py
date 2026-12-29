from pathlib import Path

import pytest
from parts import take_part

import pormake
from pormake.nets.rcsr import RcsrClient


def pytest_addoption(parser):
    """Add the option by which GitHub runs the tests on several machines."""
    parser.addoption(
        "--part", help="run one part of the tests only, such as 2/3"
    )


def pytest_configure(config):
    """Refuse a part that does not exist before any test is collected."""
    part = config.getoption("--part")
    if part is not None:
        try:
            take_part([], part)
        except ValueError as error:
            raise pytest.UsageError(f"--part: {error}") from None


def _group_of(test):
    """Name the group of a test, which pytest-xdist runs in one process."""
    mark = test.get_closest_marker("xdist_group")
    return mark and mark.args[0]


def pytest_collection_modifyitems(config, items):
    """Leave out the tests of the other parts."""
    part = config.getoption("--part")
    if part is not None:
        chosen = take_part(items, part, _group_of)
        kept = set(chosen)
        others = [test for test in items if test not in kept]
        config.hook.pytest_deselected(items=others)
        items[:] = chosen


@pytest.fixture(scope="session")
def database(isolated_rcsr):
    """Share one database, to which RCSR has nothing.

    A database chooses the cache of RCSR when it needs it first, and keeps it. If a
    test did this while it has nets in the cache, all later ones would find them.
    """
    database = pormake.Database()
    database._rcsr_client = RcsrClient(isolated_rcsr, offline=True)
    return database


@pytest.fixture(scope="session")
def builder():
    return pormake.Builder()


@pytest.fixture(scope="session")
def locator():
    return pormake.Locator()


@pytest.fixture(scope="session")
def skewed_block():
    """Load a block whose connection points stand off the axis of their bonds.

    These are blocks of the database as they were up to 0.2.3. They pose problems
    that the corrected ones no longer have. ``N409`` is the paddle wheel as it was
    cut from a crystal, which is no exact square.
    """
    folder = Path(__file__).parent / "tests" / "data" / "skewed_blocks"
    return lambda name: pormake.BuildingBlock(folder / f"{name}.xyz")


@pytest.fixture(scope="session", autouse=True)
def isolated_rcsr(tmp_path_factory):
    """Keep every test off the network and the user's RCSR cache."""
    cache = tmp_path_factory.mktemp("rcsr")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PORMAKE_CACHE_DIR", str(cache))
        patch.setenv("PORMAKE_OFFLINE", "1")
        yield cache


@pytest.fixture(autouse=True)
def messages_are_restored():
    """Undo what a test changes in the log, or a later one lacks its messages.

    The command line prints only warnings, which suits a process of its own. The
    tests do not always run in the same order.
    """
    logger, console = pormake.log.logger, pormake.log.console_log_handler
    levels = logger.level, console.level
    yield
    logger.setLevel(levels[0])
    console.setLevel(levels[1])


def _layer(name, groups, cell, nodes):
    """Write a layer net in the format of RCSR."""
    lines = ["start", "1", name, "0", "0", "0", "0", *groups, cell]
    lines.append(str(len(nodes)))
    for k, (n, position) in enumerate(nodes, 1):
        # Then the numbers of first, second and third neighbors, and the sum.
        sequence = f"{n} {2 * n} {3 * n} {6 * n + 1}"
        lines += [f"V{k} {n}", position, "x, y, z", sequence, "symbol"]
    return "\n".join([*lines, ""])


@pytest.fixture(scope="session")
def layer_cache(tmp_path_factory):
    """Make an RCSR cache with hcb, sql, and hcb with nodes of two types."""
    hexagonal = "1.732051 1.732051 10 90 90 120"
    one, other = "0.333333 0.666667 0", "0.666667 0.333333 0"
    layers = [
        _layer("hcb", ["p6mm", "P6/mmm"], hexagonal, [(3, one)]),
        _layer("sql", ["p4mm", "P4/mmm"], "1 1 10 90 90 90", [(4, "0 0 0")]),
        _layer("two", ["p3m1", "P-6m2"], hexagonal, [(3, one), (3, other)]),
    ]
    cache = tmp_path_factory.mktemp("layers")
    for name in ("3dall.txt", "1dall.txt"):
        (cache / name).write_text("start\n-1\n")
    (cache / "2dall.txt").write_text("".join(layers) + "start\n-1\n")
    return cache


@pytest.fixture
def layers(layer_cache, monkeypatch):
    """Let RCSR consist of the layers in :func:`layer_cache`."""
    monkeypatch.setenv("PORMAKE_CACHE_DIR", str(layer_cache))
