# Put the Python API first and serve a local web page without dependencies

| | |
| --- | --- |
| Number | 0005 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-24 |
| Decider | The owner of the project |
| Source | [Design of 0.3](../superpowers/specs/2026-12-24-v0.3-design.md), decision 6; commits `6796c1a`, `a244334`, `95095b4` |

## Context

The roadmap asked for a simple web application. An earlier attempt used Streamlit. It
needed four packages, one of them fixed to an old release, and could handle only
three types of nodes and edges. Most users of PORMAKE write scripts that build many
structures.

## Decision

The Python API is the primary interface; the `pormake` command and a web page on the
computer of the user are thin clients of it and contain no chemistry.

The page is served by the Python standard library. It uses one JavaScript library,
3Dmol.js, of which a copy is in the package. The page shows the Python code of every
selection, so that a user can move on to a script.

## Trade-off

**For:** `pip install pormake` installs the page as well, and it works without
internet. A result of the page can be repeated with the code it shows. Nobody has to
run a server.

**Against:** PORMAKE has to maintain its own server, page and protection against
requests of other web sites. The page is made for one user. Hosting it for others
would need limits per user and probably a login.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Extend the Streamlit application | It brings four packages, one of them fixed to an old release that limits the versions of others |
| Offer a public web site | Somebody has to run it and pay for the computing time. It is left open in the [roadmap](../../ROADMAP.md) |

## Consequences

- The extra `pormake[web]` does not exist any more.
- A new function appears in the Python API first. `src/pormake/web/selection.py`
  holds what command and page share.
- The page must never do something that its code cannot do. A test builds both and
  compares them.
