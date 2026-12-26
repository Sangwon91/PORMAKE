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

## 1. Better search for node orientations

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

## 2. Hosting the web page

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
