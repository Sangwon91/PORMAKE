# PORMAKE

**Por**ous materials **Make**r: choose a net and a few building blocks, and get the crystal.

[![Zirconium, copper or zinc clusters and a linker are chosen on pormake.dartwork.io, and the crystal changes](https://raw.githubusercontent.com/Sangwon91/PORMAKE/main/docs/assets/site.webp)](https://pormake.dartwork.io)

**Try it in your browser at [pormake.dartwork.io](https://pormake.dartwork.io). There is nothing to install.** Build a crystal in the [constructor](https://pormake.dartwork.io/constructor), copy a script from the [examples](https://pormake.dartwork.io/examples), or read the [guides](https://pormake.dartwork.io/docs).

## The idea

![A net and two building blocks give the crystal HKUST-1](https://raw.githubusercontent.com/Sangwon91/PORMAKE/main/docs/assets/idea.svg)

PORMAKE is a Python library. It puts building blocks on the nodes and edges of a net, works out the cell, and writes a CIF file. The result can be a MOF, a COF, a ZIF, or another framework, known or hypothetical. PORMAKE computes geometry only, not energy, so relax the structure with another program before computing properties.

## Why it does more than that

The sentence at the top is all you need to know to begin. The rest answers the questions that come after it:

1. **Can I trust the structure?** Blocks turn and settle together with the cell until the bonds between them are right, and PORMAKE says what does not fit. UiO-66 gets a cell length of 20.72 Å, compared with 20.75 Å in the experimental crystal. This happens automatically.
2. **Can my material be built?** Infinite metal rods as in MOF-74, bent linkers as in ZIF-8, the layers of 2D COFs, single metal atoms, and hydrogen bonds can be placed on a net as well.
3. **Which net and which blocks?** PORMAKE ranks the nets that suit your blocks and the blocks that suit your net. It has more than 2,400 nets and 900 blocks, and fetches nearly every other [RCSR](http://rcsr.net) net by name.
4. **What if the crystal is not perfect?** Leave out linkers or clusters, mix them, change the layer stacking, or build interpenetrating nets.
5. **Can I start from a crystal?** PORMAKE takes a CIF file apart into building blocks and a net, verifies them by rebuilding the crystal, and lets you replace them.
6. **Can I work without a script, or with thousands of structures?** There is a command-line tool, a local web page, and a skill for AI agents. Scripts for version 1.0 will run with every version 1.x.

[What PORMAKE can do, and why](https://github.com/Sangwon91/PORMAKE/blob/main/docs/features.md) lists every function under these questions.

[![Eight frameworks at the same scale, from a honeycomb layer and MOF-74 to HKUST-1 and UiO-66 with defects](https://raw.githubusercontent.com/Sangwon91/PORMAKE/main/docs/assets/site-crystals.webp)](https://pormake.dartwork.io/examples)

## Installation

> This page describes version 1.0.1, which is not released yet. PyPI has version 1.0.0 with [a page of its own](https://github.com/Sangwon91/PORMAKE/tree/v1.0.0). To install the new version today, use `git+https://github.com/Sangwon91/PORMAKE.git` instead of `pormake`.

PORMAKE needs Python 3.12 or newer and runs on Linux, macOS and Windows. With [uv](https://docs.astral.sh/uv/), which also gets the right Python:

```bash
uv init --python 3.12 mof-study && cd mof-study
uv add pormake
```

In your own Python environment, run `pip install pormake`. To run only the command-line tool or web page without setting up a project, `uvx --python 3.12 pormake web` is enough. If something goes wrong, see [this list](https://github.com/Sangwon91/PORMAKE/blob/main/docs/examples.md#if-the-installation-makes-trouble).

## Your first structure

HKUST-1 has the net `tbo`. Its nodes with three neighbors are benzene rings, and those with four are pairs of copper atoms.

```python
import pormake as pm

database = pm.Database()
framework = pm.Builder().build_by_type(
    topology=database.get_topo("tbo"),
    node_bbs={0: database.get_bb("N10"), 1: database.get_bb("N409")},
)
framework.write_cif("HKUST-1.cif")

print(framework.atoms.get_chemical_formula())
print("cell: %.2f Å" % framework.atoms.cell.lengths().mean())
print("doubts:", pm.find_doubts(framework))
```

```text
C288H96Cu48O192
cell: 26.37 Å
doubts: []
```

The experimental crystal has a cell length of 26.34 Å ([Chui et al., 1999](https://doi.org/10.1126/science.283.5405.1148)). The same call with a linker on the edges of the net gives a larger analog:

```python
larger = pm.Builder().build_by_type(
    topology=database.get_topo("tbo"),
    node_bbs={0: database.get_bb("N10"), 1: database.get_bb("N409")},
    edge_bbs={(0, 1): database.get_bb("E14")},  # benzene ring
)
print("cell: %.2f Å" % larger.atoms.cell.lengths().mean())
```

```text
cell: 47.39 Å
```

## Without a script

```bash
pormake nets 3 4                                   # nets for blocks with three and four connection points
pormake build tbo -n 0=N10 -n 1=N409 -o HKUST-1.cif
pormake web                                        # choose, build and look at it in 3D
```

AI agents know only old versions of PORMAKE. The folder [`skills/pormake`](https://github.com/Sangwon91/PORMAKE/tree/main/skills/pormake) teaches them how to choose blocks, build structures, and check them. Copy it to where your agent looks for skills, such as `.claude/skills/` or `.agents/skills/`.

## Where to read on

| You want to | Read |
| --- | --- |
| Build a crystal without installing anything | [Constructor](https://pormake.dartwork.io/constructor) on pormake.dartwork.io |
| Learn step by step, or look up a function | [Guides and API reference](https://pormake.dartwork.io/docs) on pormake.dartwork.io |
| See what is possible, and which function does it | [What PORMAKE can do, and why](https://github.com/Sangwon91/PORMAKE/blob/main/docs/features.md) |
| Build something like an example | [Examples](https://github.com/Sangwon91/PORMAKE/blob/main/docs/examples.md), from HKUST-1 to crystals that are taken apart |
| Evaluate a structure | [Numbers of a build](https://github.com/Sangwon91/PORMAKE/blob/main/docs/examples.md#numbers-of-a-build) |
| Know what it cannot do | [Known limits](https://github.com/Sangwon91/PORMAKE/blob/main/docs/handbook/purpose.md#known-limits) |
| Migrate a script from version 0.2 | [CHANGELOG.md](https://github.com/Sangwon91/PORMAKE/blob/main/CHANGELOG.md) |
| Change PORMAKE itself | [Handbook](https://github.com/Sangwon91/PORMAKE/blob/main/docs/handbook/index.md) and [plans](https://github.com/Sangwon91/PORMAKE/blob/main/ROADMAP.md) |

## What stays the same in new versions

A script that runs with version 1.0 runs with every version 1.x. This applies to the public interface, though generated structures can still improve:

| Stays the same in all versions 1.x | Can change |
| --- | --- |
| The names that `pormake` offers, the methods of its objects, and the names, order and defaults of their arguments ([full list](https://github.com/Sangwon91/PORMAKE/blob/main/tests/data/interface.json)) | What you import from a submodule, such as `pormake.assembly`. The import paths of version 0.2 keep working |
| The numbers and types of the slots of a net, and the order of their neighbors | The structure that comes out, if the builder finds a better one or a mistake is corrected |
| The names of nets and building blocks, and the indices of the atoms in a block | The coordinates of the atoms in a block that turns out to be wrong. A wrong rod or sheet may also be removed, and the error then says why |
| The keys of `Framework.info` | Message text and command-line output |
| The commands of `pormake` and their options | The web page and its HTTP endpoints |
| The files that PORMAKE can read | The versions of Python and of other packages that it needs |

[CHANGELOG.md](https://github.com/Sangwon91/PORMAKE/blob/main/CHANGELOG.md) lists every change in the results that we know of. With the same versions of PORMAKE and its dependencies, the same input gives the same structure, so record `pormake.__version__` with your results.

Versions such as `1.0.0rc1` are release candidates for testing. You only get one if you request it by version number: `uv add pormake==1.0.0rc1`, or `pip install pormake==1.0.0rc1`.

## How to cite

If you use PORMAKE in your work, please cite

> S. Lee, B. Kim, H. Cho, H. Lee, S. Y. Lee, E. S. Cho, J. Kim, Computational Screening of Trillions of Metal–Organic Frameworks for High-Performance Methane Storage, *ACS Applied Materials & Interfaces* **2021**, 13 (20), 23647–23654. [doi:10.1021/acsami.1c02471](https://doi.org/10.1021/acsami.1c02471)

"Cite this repository" on the page of the repository gives the same reference for BibTeX.

## Contributions

The [Handbook](https://github.com/Sangwon91/PORMAKE/blob/main/docs/handbook/index.md) says how PORMAKE works, what must not change, and how to check a change. You need [uv](https://docs.astral.sh/uv/), `make`, and Git Bash on Windows.

```bash
git clone https://github.com/Sangwon91/PORMAKE.git
cd PORMAKE
make setup   # Installs everything, and a git hook that formats each commit.
make check   # A minute or two: lint checks, formatting, types, and code structure.
make verify  # The same and all tests, before a pull request.
```

## Acknowledgements

- [@geonho42](https://github.com/geonho42) first worked on the rotation of linkers about their axes, in a [fork](https://github.com/geonho42/PORMAKE) of PORMAKE. PORMAKE now chooses this rotation itself, with another method. The fork also has building blocks with single metal atoms and small linkers; see its [README](https://github.com/geonho42/PORMAKE/blob/main/example/script/pormake_v2/README.md).
- [@aniruddha-seal](https://github.com/aniruddha-seal) contributed building blocks with partial charges.
