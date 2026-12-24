from pathlib import Path

import pytest

import pormake

# The tests of these files share the results of one browser.
IN_BROWSER = ("test_web_page.py", "test_web_render.py")


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    """With ``-n``, let one worker run all tests in a browser.

    Every other worker with one of them would start the same browser again, and
    several at the same time are too slow for small computers. The groups of
    pytest-xdist 3.8 (``--dist=loadgroup``) do not work with pytest 9.2.
    """
    if config.option.dist != "load":
        return None
    from xdist.scheduler import LoadScopeScheduling

    class OneBrowser(LoadScopeScheduling):
        def _split_scope(self, nodeid):
            file = nodeid.split("::")[0]
            return "browser" if file.endswith(IN_BROWSER) else nodeid

    return OneBrowser(config, log)


@pytest.fixture(scope="session")
def database():
    return pormake.Database()


@pytest.fixture(scope="session")
def builder():
    return pormake.Builder()


@pytest.fixture(scope="session")
def locator():
    return pormake.Locator()


@pytest.fixture(scope="session")
def skewed_block():
    """Load a block whose connection points stand off the axis of their bonds.

    These are three blocks of the database as they were up to 0.2.3. They pose
    problems that the corrected ones no longer have.
    """
    folder = Path(__file__).parent / "data" / "skewed_blocks"
    return lambda name: pormake.BuildingBlock(folder / f"{name}.xyz")


@pytest.fixture(scope="session", autouse=True)
def isolated_rcsr(tmp_path_factory):
    """Keep every test off the network and the user's RCSR cache."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PORMAKE_CACHE_DIR", str(tmp_path_factory.mktemp("rcsr")))
        patch.setenv("PORMAKE_OFFLINE", "1")
        yield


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
