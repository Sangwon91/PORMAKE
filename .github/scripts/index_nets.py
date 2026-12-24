"""Write the index of the bundled nets that pormake.net_identity uses.

Run it after a change of the files in src/pormake/database/topologies:

    uv run python .github/scripts/index_nets.py

Each line has the name of a net, a hash of its file, the number of directions
in which it repeats, and a hash of its coordination sequences. A test compares
the index with the nets.
"""

from pathlib import Path

import pormake
from pormake.net_identity import file_key, fingerprint

directory = Path(pormake.__file__).parent / "database"
lines = []
for path in sorted((directory / "topologies").glob("*.cgd")):
    periodicity, sequences = fingerprint(pormake.Topology(path))
    lines.append(f"{path.stem} {file_key(path)} {periodicity} {sequences}\n")
(directory / "net_index.txt").write_text("".join(lines), newline="\n")
print(f"{len(lines)} nets")
