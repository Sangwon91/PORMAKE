"""Check an installed PORMAKE wheel: code, metadata and package data.

Run it with an interpreter that has only the wheel and its dependencies
installed, from an empty directory outside the repository, so that a file
missing from the wheel cannot be found in the source tree instead.
"""

import tempfile
from importlib.metadata import version
from pathlib import Path

import pormake

package = Path(pormake.__file__).parent
if "site-packages" not in package.parts:
    raise SystemExit(f"imported {package}, not the installed wheel")
if pormake.__version__ != version("pormake"):
    raise SystemExit(f"unexpected version {pormake.__version__}")
if list(Path.cwd().iterdir()):
    raise SystemExit("importing pormake created a file")

database = pormake.Database()
hkust1 = pormake.Builder().build_by_type(
    topology=database.get_topo("tbo"),
    node_bbs={0: database.get_bb("N10"), 1: database.get_bb("N409")},
)
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "HKUST-1.cif"
    hkust1.write_cif(path)
    if not path.stat().st_size:
        raise SystemExit("the CIF file is empty")

for name in ("web/static/index.html", "database/periodic_bbs"):
    if not (package / name).exists():
        raise SystemExit(f"{name} is missing from the wheel")
entries = pormake.find_periodic_blocks()
if len(entries) < 1000 or entries[0].load().periodicity == 0:
    raise SystemExit("the rods and sheets are missing from the wheel")
older = pormake.Database(repaired=False).get_bb("N419")
if older.n_atoms == database.get_bb("N419").n_atoms:
    raise SystemExit("the older building blocks are missing from the wheel")

print(
    f"pormake {pormake.__version__}: {len(database.topo_list)} nets, "
    f"{len(database.bb_list)} building blocks, "
    f"{len(entries)} rods and sheets, "
    f"HKUST-1 with {len(hkust1.atoms)} atoms"
)
