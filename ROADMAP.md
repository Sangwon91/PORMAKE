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

## 1. Rank nets for several blocks

**Status:** Planned · **Difficulty:** low

**Motivation / Problem.**
`Database.find_topologies` finds the nets whose nodes have as many neighbors as the blocks
have connection points. For blocks with three and four of them, these are more than 400
nets. Which of them suit the shapes of the blocks is left to the user.

**Current state.**
`Locator.calculate_rmsds` compares many blocks with a few nodes, and the web page ranks the
blocks for a net. Nothing ranks the nets for blocks.

**Investigation.**
A detailed investigation — precise code diagnosis (the 2-point Kabsch twist
degeneracy), prior-art analysis (the geonho42 fork and external tools such as
ToBaCCo, AuToGraFS, MOFBuilder), an adversarial comparison of three candidate
algorithms, and a recommended per-edge numerical approach (a
relaxation-surviving node-frame seed plus a 1-D axial optimization that extends
`Locator.locate`) — is written up in
[docs/research/edge-linker-twist-investigation.md](./docs/research/edge-linker-twist-investigation.md).

**Proposed approach.**
Load the nets that were found, compare each kind of node with each block, and give every
net the best assignment and its largest RMSD.

**Open questions.**
- Building one net takes some milliseconds, so 500 of them take seconds. Is it worth
  keeping the shapes of all nodes in a file?
- The RMSD does not tell how much the net has to be strained. Would the misfit of the
  scaled net be a better measure?

---

## 2. Better search for node orientations

**Status:** Research · **Difficulty:** medium

**Motivation / Problem.**
A node block often fits its slot in several ways that are equally good. PORMAKE
chooses one per node so that neighboring groups have the angle they prefer and the net
is strained least. How good a combination is, is only known after the structure has been
built, so the choice relies on two simple estimates.

**Current state.**
The search in `src/pormake/assembly/orientation.py` tries all combinations up to 5000. Above, it
grows a choice node by node and improves it, which can miss the best one. The best
choice of each estimate is built, and the structure with the least strain is kept. When a
larger cell promises to help, it is built as well, and kept if it is clearly better. Only
cells that are doubled along one or more directions are tried.

**Proposed approach.**
- Compare the heuristic with an exact search on nets of medium size, to learn how
  often it misses the best choice and by how much.
- Turn groups of nodes at once where single turns do not help.

**Open questions.**
- Which nets need a cell that is tripled instead of doubled?

---

## 3. Hosting the web page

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

## 4. Finite nodes together with rods or sheets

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

## 5. Rods that are not parallel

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
