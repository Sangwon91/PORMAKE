# Data sources

> **At a glance**
>
> Every net, whatever its source, becomes a `NetDescription` first. A new source
> needs a reader that returns this object and nothing else. Everything behind it,
> including the proof of the edges, works without a change.

## What is bundled

| Data | Place | Amount | Format |
| --- | --- | --- | --- |
| Nets | `src/pormake/database/topologies/` | 2404 | Systre `.cgd`, one net per file, named by its symbol |
| Node blocks and linkers | `src/pormake/database/bbs/` | 648 and 219 | XYZ with `X` atoms and a bond list |
| Rods, sheets and their linkers | `src/pormake/database/periodic_bbs/` | 9 | The same, rods and sheets as extended XYZ with a lattice |

`Database` finds the first two by file name. `load_periodic_block` in
`src/pormake/periodic_block.py` finds the third. The archive and the two name
lists next to the nets are not read by the package and are not in the wheel.

## How a net is found

`Database.get_topology(name)` in `src/pormake/database.py` looks in this order:

1. `<name>.cgd` in `topo_dir`, which is the bundled directory unless the user
   gives another one.
2. The files of RCSR: nets, then layers, then rods, first in the cache and then on
   the network. `Database(download=False)` skips this step.

A bundled file wins over RCSR because its slot numbers are fixed. RCSR may list
the atoms of a net in another order tomorrow.

If no source has the name, `TopologyNotFoundError` suggests similar names. It is
a `KeyError`. If RCSR is needed but cannot be reached, the error is a
`RcsrError`, so that a script can tell "no such net" from "no network".

## RCSR

RCSR publishes its whole database as three text files. There is no address for a
single net. On the first use of a net that is not bundled, `RcsrClient` in
`src/pormake/rcsr.py` downloads the files it needs, in search order:

| File | Content | Size | Nets on 2026-12-24 |
| --- | --- | --- | --- |
| `3dall.txt` | Nets | 4.5 MB | 3754 |
| `2dall.txt` | Layers | 0.1 MB | 247 |
| `1dall.txt` | Rods | below 0.1 MB | 40 |

Of these 4041 nets, 1653 are not bundled. All but nine load; the nine contradict
themselves and are listed in [purpose.md](purpose.md#known-limits).

The files come from the GitHub mirror of RCSR and, if this fails, from
`http://rcsr.net/data/`. The second address has no HTTPS because the server
refuses it.

**Cache.** The files are kept in the first of these directories that is defined:

1. `PORMAKE_CACHE_DIR`
2. `$XDG_CACHE_HOME/pormake`
3. `~/Library/Caches/pormake` on macOS, `%LOCALAPPDATA%\pormake` on Windows,
   `~/.cache/pormake` elsewhere

A cached file is used for ever. Only `Database.update_topologies()` asks RCSR for
a newer one. Results therefore do not change while a study is running.

**Offline.** With `PORMAKE_OFFLINE` set to anything but an empty text or `0`, no
connection is opened. Cached nets still work; others raise `RcsrOfflineError`.

### Corrections

Some records of RCSR contain misprints. `_ERRATA` in `src/pormake/rcsr_format.py`
lists the wrong text and the right text by net symbol. A correction is applied
only while the record still contains *all* the misprints listed for it. When RCSR
repairs a record, the entry stops having an effect.

For a net or layer, a correction is accepted only if the corrected record
reproduces the published coordination sequences. RCSR gives no sequences for
rods. There, every edge centre must lie halfway between two nodes, and every node
must get its coordination number.

`tests/unit/test_rcsr_format.py::test_known_misprints_are_corrected` protects the
corrections.

### Edges that a source leaves out

RCSR lists the midpoints of edges, not their ends, and for layers it lists no
edges at all. `connectivity.expand` then searches for the shortest edges that
reproduce the coordination numbers and the coordination sequences. A listed
midpoint is trusted first. If it leads to no consistent net, the shortest edge
that the sequences prove replaces it, and the log says so. If a source has no
sequences, the shortest solution is accepted only when no different net fits
almost as well. The reasons are in
[ADR 0001](../adr/0001-connectivity-from-symmetry.md#decision).

## Building block files

The first line of an XYZ file is the number of atoms. The second is a comment, one
line per atom follows, and `X` marks a connection point. After the atoms, each line
`i j type` is a bond; indices start at 0 and the types are `S`, `D`, `T` and `A`.
Without a bond list, atoms closer than 1.2 times the sum of their covalent radii
are bonded with type `S`.

A partial charge can follow the coordinates as a fifth value in the line.

Rods and sheets add `Lattice` and `pbc` in the comment line: `pbc="F F T"` is a rod
along the third lattice vector and `pbc="T T F"` a sheet along the first two. The
docstring of `src/pormake/periodic_block.py` has the details. All bundled ones name
the published crystal they were cut from in `source=`.

## How to add a net source

Follow these steps for another file format or another database.

1. **Write a reader** in a new module of the group "Readers", next to
   `src/pormake/cgd.py`. It takes text and returns a list of `NetDescription`. It
   raises `NetFormatError` with the file and line for text it cannot read. It does
   not generate symmetry copies and does not look for neighbours.
2. **Fill in what the source knows** and leave out what it does not know. Give
   `endpoints` if the source has them. Give `coordination_sequence` and
   `multiplicity` if it has them, because they are the proof. Use
   `with_default_setting` from `src/pormake/net.py` for the space group symbol, since
   some groups have two settings.
3. **Test one net of each kind** against numbers that the reader did not produce,
   as `tests/unit/test_connectivity.py` does.
4. **Connect it.** `Topology.from_net` is enough for a file that the user opens. If
   the source should also answer to names, call it from `Database.get_topology`
   *after* `topo_dir`, and decide explicitly whether it comes before or after RCSR.
5. **If it needs the network,** put the client next to `src/pormake/rcsr.py`, honour
   `PORMAKE_OFFLINE`, and extend the invariant in
   [architecture.md](architecture.md#invariants).

This is all that a reader has to deliver:

```python
import pormake as pm
from pormake.connectivity import coordination_sequences, expand
from pormake.net import NetDescription, NetEdge, NetNode

net = NetDescription(
    name="my-pcu",
    space_group="Pm-3m",
    cell=(1.0, 1.0, 1.0, 90.0, 90.0, 90.0),
    nodes=(
        NetNode(
            label="V1",
            coordination_number=6,
            position=(0.0, 0.0, 0.0),
            coordination_sequence=(6, 18, 38, 66, 102),
        ),
    ),
    edges=(
        NetEdge(
            center=(0.0, 0.0, 0.5),
            endpoints=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ),
    ),
    source="written by hand",
)
print(pm.Topology.from_net(net))
print(coordination_sequences(expand(net), 5))
```

```text
Topology my-pcu, (6)-cn, num edge types: 1
[[  6  18  38  66 102]]
```

A wrong description does not get through. With 103 instead of 102 in the last
shell, `Topology.from_net` raises
`NetConnectivityError: net my-pcu (written by hand): the coordination sequences do not match`.

## How to add or correct a bundled net

Most nets need no file, because RCSR provides them. Add a file only if the net must
work offline or its slot numbers must be fixed.

1. Write `src/pormake/database/topologies/<symbol>.cgd`. List `EDGE` entries with
   both ends, so that nothing has to be inferred.
2. Add its TD10 to `tests/data/td10.txt`. Take the value from RCSR, never from
   PORMAKE.
3. Run `tests/smoke/test_topology_samples.py`.
4. If you change an existing file, compare the slots before and after. Changed slot
   numbers belong at the top of the changelog.

## How to add a building block

1. Put the `.xyz` file in `src/pormake/database/bbs/`, or in `periodic_bbs/` for a rod
   or sheet. Use `N<number>` for nodes and `E<number>` for linkers.
2. Write the bond list with the real bond types. Guessed bonds are all single.
3. For a rod or sheet, `cut_blocks` in `src/pormake/periodic_block.py` makes the
   block from a crystal structure. Name the crystal and its licence in `source=`.
4. Compare it with the nodes it should fit:
   `Locator().calculate_rmsd(topology.unique_local_structures[0], block)`.
