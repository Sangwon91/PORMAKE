from importlib.metadata import version
from importlib.resources import files

import pormake


def test_top_level_import_succeeds():
    assert pormake is not None


def test_public_symbols_available():
    expected = {
        "Builder",
        "BuildingBlock",
        "Database",
        "Locator",
        "Scaler",
        "Topology",
    }
    missing = expected - set(dir(pormake))
    assert not missing, f"missing public symbols: {missing}"


def test_database_instantiates():
    db = pormake.Database()
    assert db is not None


def test_builder_instantiates():
    builder = pormake.Builder()
    assert builder is not None


def test_version_is_the_one_in_the_distribution_metadata():
    assert pormake.__version__ == version("pormake")


def test_package_is_marked_as_typed():
    assert (files("pormake") / "py.typed").is_file()


def test_star_import_brings_the_modules_that_scripts_use():
    """Scripts call ``log.disable_print()`` after ``from pormake import *``."""
    names = {}
    exec("from pormake import *", names)
    assert names["log"] is pormake.log
    assert names["utils"] is pormake.utils
