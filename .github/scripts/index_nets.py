"""Write the index of the bundled nets that pormake.database.net_identity uses.

Run it after a change of the files in src/pormake/database/topologies, or of
how nets are compared:

    uv run python .github/scripts/index_nets.py

Each line has the name of a net, a hash of its file, the number of directions
in which it repeats, and a hash of its coordination sequences. Afterwards, every
net has to be recognized as itself, which takes longer than tests should.
"""

import sys
from pathlib import Path

import pormake
from pormake.database.net_identity import (
    components,
    file_key,
    fingerprint,
    graph_from_topology,
    identify,
)

directory = Path(pormake.__file__).parent / "database"
graphs = {}
lines = []
for path in sorted((directory / "topologies").glob("*.cgd")):
    topology = pormake.Topology(path)
    periodicity, sequences = fingerprint(topology)
    lines.append(f"{path.stem} {file_key(path)} {periodicity} {sequences}\n")
    graphs[path.stem] = graph_from_topology(topology)
(directory / "net_index.txt").write_text("".join(lines), newline="\n")
print(f"{len(lines)} nets")

bundled = pormake.Database(download=False)
failures = []
for name, graph in graphs.items():
    pieces = components(graph)
    whole = len(pieces) == 1 and pieces[0].copies == 1
    names = identify(pieces[0].graph, bundled).names
    if not names or (whole and name not in names):
        failures.append(name)
if failures:
    sys.exit(f"not recognized: {', '.join(failures)}")
print("all recognized")
