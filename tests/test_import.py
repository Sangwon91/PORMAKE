import subprocess
import sys
from importlib.metadata import metadata, version
from importlib.resources import files
from pathlib import Path

import pytest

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


def test_metadata_names_the_license():
    """What is not from PORMAKE itself comes with its license.

    The table of space groups is from pymatgen, whose MIT license has another
    copyright holder. Most rods and sheets are from CoRE MOF 2019.
    """
    package = metadata("pormake")
    assert package["License-Expression"] == "MIT AND CC-BY-4.0"
    assert package.get_all("License-File") == [
        "LICENSE.md",
        "LICENSES/CC-BY-4.0.txt",
        "LICENSES/core-mof-2019.txt",
        "LICENSES/pymatgen.txt",
    ]


def test_package_is_marked_as_typed():
    assert (files("pormake") / "py.typed").is_file()


@pytest.mark.parametrize("name", pormake.__all__)
def test_every_public_name_can_be_loaded(name):
    """They are imported on first use, so a wrong entry shows only then."""
    assert getattr(pormake, name) is not None


def test_importing_the_package_loads_nothing_large():
    """``pormake --help`` and ``import pormake`` stay quick."""
    code = "import pormake, sys; print(*sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    loaded = set(result.stdout.split())
    assert loaded.isdisjoint({"numpy", "scipy", "ase", "pormake.assembly"})


def test_star_import_brings_the_modules_that_scripts_use():
    """Scripts call ``log.disable_print()`` after ``from pormake import *``."""
    names = {}
    exec("from pormake import *", names)
    assert names["log"] is pormake.log
    assert names["utils"] is pormake.utils


def test_a_web_browser_can_take_crystals_apart():
    """Its Python has neither spglib nor pymatgen and cannot start processes."""
    crystals = Path(__file__).parent / "data" / "crystals"
    code = f"""
import sys
for missing in ("spglib", "pymatgen", "_multiprocessing"):
    sys.modules[missing] = None
import pormake as pm
parts = pm.decompose({str(crystals / "MOF-5.cif")!r})
print(parts.net.name, parts.verify().is_reproduced, len(parts.build().atoms))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-3:] == ["pcu", "True", "424"]


def test_a_web_browser_can_build():
    """Pyodide has no spglib and cannot start processes.

    pymatgen would work, but takes longer to load than everything else.

    Pages that run PORMAKE there use the parts of ``pormake web`` that turn a
    selection into a structure, into Python code and into lists of blocks, and
    those that lower the symmetry of a net.
    """
    code = """
import sys
for missing in ("spglib", "pymatgen", "_multiprocessing"):
    sys.modules[missing] = None
import pormake
from pormake.web import builds, catalog, decompositions, python_code, selection
database = pormake.Database()
node, linker = map(
    database.get_building_block, ("N_tetrahedral_Zn", "E_2-methylimidazolate")
)
zif8 = pormake.Builder().build_by_type(
    database.get_topology("sod"), {0: node}, {(0, 0): linker}
)
from pormake.web import nets
pcu = database.get_topology("pcu")
checkerboard = nets.Net("pcu", supercell=(2, 2, 2), symmetry=(0,))
print(nets.describe_subgroups(pcu * 2)[0]["space_group"])
print(nets.take_steps(pcu, checkerboard).topology.spacegroup)
print(zif8.info["settled_symmetry"])
print(zif8.atoms.cell.lengths()[0])
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    *names, length = result.stdout.split()[-4:]
    # The crystal of ZIF-8 is in I-43m as well.
    assert names == ["Fm-3m", "Fm-3m", "I-43m"]
    assert float(length) == pytest.approx(16.967, abs=1e-3)
