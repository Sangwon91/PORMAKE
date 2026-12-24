# PORMAKE Roadmap

This document tracks planned features and longer-term research directions for
PORMAKE. Items are ordered roughly by maturity: the earlier ones are closer to a
concrete implementation, the later ones are still exploratory.

Each entry is written as a short research note (motivation, current state,
proposed approach, open questions) so that a mature item can be promoted into a
full design spec when work on it begins. Shipped work is recorded in
[CHANGELOG.md](./CHANGELOG.md), not here.

**Status values:** In progress · Research · Exploratory · Planned

---

## 1. Distance between layers in the scaler

**Status:** Planned · **Difficulty:** low–medium

**Motivation / Problem.**
A layer net such as `hcb` says nothing about the distance to the next layer. The length
of the cell along `c` is therefore arbitrary, and the user has to set it after the build.

**Current state.**
The scaler fits lengths and angles of edges only. No edge crosses from one layer to the
next, so nothing fixes `c`. The README shows how to set it by hand. The same is true for
the two free directions of nets that repeat along one direction only.

**Proposed approach.**
Let the user give the distance and the shift between layers when building, and keep the
cell vector out of the optimization.

**Open questions.**
- Which default is useful: 3.4 Å for flat layers, or a value from the thickness of the
  blocks?
- Should common ways of stacking (AA, AB, shifted) have names?

---

## 2. Search nets by their properties

**Status:** Planned · **Difficulty:** low

**Motivation / Problem.**
More than 4000 nets are available by name. A user who has a node with four connection
points and one with three has no way to ask which nets take both.

**Current state.**
`Database.topology_list` and `Database.rcsr_topology_list` return names only. The
coordination numbers are in the files of both sources, but a net has to be loaded to see
them.

**Proposed approach.**
Provide a search by coordination numbers, number of node and edge types, and periodicity.
Then compare the shape of the blocks with the nodes of the nets that remain, as
`pormake topology` does for one net.

**Open questions.**
- Reading all bundled nets takes about 15 seconds. Is a small index file worth keeping up
  to date?
- How should nets be ranked when several blocks have to fit at the same time?

---

## 3. Better search for node orientations

**Status:** Research · **Difficulty:** medium

**Motivation / Problem.**
A node block often fits its slot in several ways that are equally good. PORMAKE
chooses one per node so that the flat groups along every linker lie in one plane.
The number of combinations grows quickly with the number of nodes, so the choice is
made by a heuristic, which can miss the best combination.

**Current state.**
The search in `src/pormake/orientation.py` starts from every option of one node, adds
the neighbors one by one, and then improves single nodes. It finds the arrangement of
MOF-5 on `pcu * 2`. When the cell is too small for the best arrangement, a warning
names a larger one, but only cells that are doubled along one or more directions are
tried, and the user has to build again.

**Proposed approach.**
- Compare the heuristic with an exact search on nets of medium size, to learn how
  often it misses the best choice and by how much.
- Turn groups of nodes at once where single turns do not help.

**Open questions.**
- Is a flat arrangement the right goal for linkers that are twisted in reality, such
  as biphenyl? A preferred angle per linker would need data for each block.
- Should the larger cell be used automatically? It changes the slot numbers.
- Which nets need a cell that is tripled instead of doubled?

---

## 4. Hosting the web page

**Status:** Exploratory · **Difficulty:** medium

**Motivation / Problem.**
The web page runs on the computer of the user, who has to install Python first. A public
address would let chemists try PORMAKE without any installation.

**Current state.**
`pormake web` serves one trusted user. It limits the number of builds and the size, memory
and time of each, but not per visitor. It has no login, and everybody who can reach it can use its computing time
([decision record 0005](./docs/adr/0005-python-api-first.md)).

**Open questions.**
- Who runs and pays for the server?
- Which limits per visitor are needed, and what happens to uploaded building blocks?
- Should the page offer rods and sheets first? Today they need Python.

---

## 5. Finite nodes together with rods or sheets

**Status:** Exploratory · **Difficulty:** high

**Motivation / Problem.**
Frameworks can contain infinite metal oxide chains and finite nodes, such as linkers
with three or four arms. Today a linker between rods has all its connection points on
two rods.

**Current state.**
Every node of a net for `PeriodicBuilder` has to be a rod, or every node a sheet.
Finite nodes are refused with an error.

**Open questions.**
- A finite node repeats along the rods as often as the rods need it. How does the user
  say how many copies one period holds?
- Can `Builder` and `PeriodicBuilder` share one search, or does each keep its own?

---

## 6. Rods that are not parallel

**Status:** Exploratory · **Difficulty:** high

**Motivation / Problem.**
Some MOFs contain rods that run in two or three directions and cross each other
without touching. PORMAKE cannot describe them.

**Current state.**
`PeriodicBuilder` treats a rod as a node of a layer net. This works because all rods
fill the same direction ([decision record 0004](./docs/adr/0004-periodic-blocks-as-nodes.md)).
With rods in several directions, no direction is left out by all of them, so there is
no such layer net.

**Open questions.**
- Which description covers crossed rods and stays simple for the user: rod packings,
  or points of extension with a rigid rod as an additional condition?
- Which published structures are suitable as a test?
