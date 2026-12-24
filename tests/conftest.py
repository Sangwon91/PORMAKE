from pathlib import Path

import pytest

import pormake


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
