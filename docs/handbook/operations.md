# Working on the project

> **At a glance**
>
> Branch from `main`, change, prove, describe the change in the changelog, open a
> pull request. A release is a version number in a pull request and a tag on the
> result.

## Set up

PORMAKE needs Python 3.12 or newer. The project is managed with
[uv](https://docs.astral.sh/uv/), and every command is a target of the `Makefile`:

```bash
git clone https://github.com/Sangwon91/PORMAKE.git
cd PORMAKE
make setup
```

`make setup` installs the exact versions in `uv.lock` together with the development
tools, and a git hook with which ruff checks every commit. `make help` lists all targets.
`make notebook` opens the notebooks in `example/notebook/`, and `make web` the web page.

Developers, agents and the checks on GitHub use the same targets, so what passes here
passes there. A new command becomes a target first, and documents name the target.
`tests/test_commands.py` finds workflows and documents that go around the `Makefile`. On
Windows, run `make` in Git Bash.

## Make a change

1. Create a branch from `main`. Nothing is committed to `main` directly.
2. Read the invariants in [architecture.md](architecture.md#invariants) that belong
   to the files you will touch.
3. Write a failing test, then the change.
4. Run the checks in [verification.md](verification.md).
5. Update the documentation: this Handbook if a statement in it is no longer true,
   the README if users see something new, and
   [CHANGELOG.md](../../CHANGELOG.md) under `Unreleased` for every change that users
   can notice.
6. Record a decision in `docs/adr/` if it was hard to make or would be hard to take
   back.
7. Open a pull request to `main`.

### Where to make common changes

| Goal | Place |
| --- | --- |
| Read nets from another file or database | A new reader, see [data-sources.md](data-sources.md#how-to-add-a-net-source) |
| Correct a net of RCSR | `_ERRATA` in `src/pormake/nets/rcsr_format.py` |
| Add a net or building block | `src/pormake/database/`, see [data-sources.md](data-sources.md#how-to-add-or-correct-a-bundled-net) |
| Change how a block is fitted to a slot | `src/pormake/assembly/locator.py`, or pass your own object to `Builder(locator=...)`. The builder then keeps the orientations it returns |
| Change how the net is resized | `src/pormake/assembly/scaler.py`, or pass your own object to `Builder(scaler=...)` |
| Change how one linker turns to suit its neighbours | `src/pormake/assembly/twist.py`, and `src/pormake/assembly/laying_linkers.py` where atoms overlap |
| Change how equivalent linkers are made alike | `src/pormake/assembly/equivalence.py`; for nodes `src/pormake/assembly/regular_nodes.py` |
| Add a coordination for nodes of one atom | `GEOMETRIES` in `src/pormake/blocks/single_atoms.py` |
| Change how long the bonds of a metal are | `src/pormake/blocks/metal_bonds.py`, see [data-sources.md](data-sources.md#nodes-of-one-atom) |
| Change how layers and rods of a net are spaced | `src/pormake/assembly/layers.py` |
| Change how nodes are chosen | `src/pormake/assembly/orientation.py`; which choices are built and compared: `src/pormake/assembly/arranging.py` |
| Add a stage to a build | A module of its own, called by `Builder.build` or `src/pormake/assembly/cells.py`; for rods and sheets by `src/pormake/rods_sheets/arrangements.py` |
| Report another number about a build | `describe` in `src/pormake/assembly/report.py`, and the docstring of `Builder.build` |
| Warn of another problem of a structure | `describe_doubts` in `src/pormake/assembly/report.py`, or the one in `src/pormake/rods_sheets/joint_doubts.py` for rods and sheets |
| Change how the page shows structures in 3D | `src/pormake/web/static/viewer.js` and `render/`, see [architecture.md](architecture.md#the-3d-view) |
| Change what other pages can do with the 3D view | The same, see [what is public](architecture.md#the-3d-view-for-other-pages), with a check in `src/pormake/web/tests/view_checks.js` |
| Add an option to the command or web page | The Python API first, then `src/pormake/web/selection.py`, which both share, and the module of the command in `src/pormake/cli/` |
| Change what agents know about PORMAKE | `skills/pormake/`. `tests/test_skill.py` runs its code, but only a reader can tell whether the advice is good |
| Use a module of another folder that is not declared yet | `__all__` in the `__init__.py` of that folder, see [architecture.md](architecture.md#folders) |
| Move a module that was in a release | Enter its old address in `NEW_ADDRESSES` in `src/pormake/compat/old_addresses.py` |

## Dependencies

`pyproject.toml` lists the oldest version of each dependency that passes the tests.
A job in the checks installs exactly these versions. Raise a lower bound only when
the tests fail without it, and set an upper bound only for a proven conflict,
because it blocks other packages of the user.

After a change of `pyproject.toml`, `make lock` writes `uv.lock` again.
`make add ARGS=NAME` does both. A new dependency needs a strong reason, because every user has to install it. The
scaler has its own gradient instead of using JAX
([ADR 0006](../adr/0006-drop-jax.md#decision)), the space groups are in a table instead of
coming from pymatgen ([ADR 0008](../adr/0008-drop-pymatgen.md#decision)), and the web page uses the standard
library only ([ADR 0005](../adr/0005-python-api-first.md#decision)). The page uses no
JavaScript library either, so that it works without internet
([ADR 0007](../adr/0007-own-3d-view.md#decision)). If you ever put a copy of
something else into the package, name its licence in `license` and add its text to
`license-files` in `pyproject.toml`. The table of space groups comes from pymatgen, which is
under MIT too, and most rods and sheets from CoRE MOF 2019, which is under CC BY 4.0
([data sources](data-sources.md#rods-and-sheets-from-crystals)). Both texts are in `LICENSES/`.
All code is under MIT.

`spglib` and pymatgen are in the group `dev`: tests ask them for a second opinion, and the
package does not use them. `spglib` does not exist for web browsers, and a browser has to
say the same as Python. So `name_space_group` in `src/pormake/nets/group_names.py` finds the
names of space groups, `PlacedAtoms` in `src/pormake/assembly/atom_symmetry.py` the operations
of placed atoms, and `space_group_settings` in `src/pormake/nets/space_groups.py` what a name in
a CIF file stands for.

`networkx` is used only by the older decomposer in `src/pormake/experimental/`. It stays
because old scripts may need it, and its 8 MB have no dependencies of their own.

## Checks on GitHub

`.github/workflows/test.yaml` runs for every pull request and for pushes to `main`
and `dev`:

| Job | What it shows |
| --- | --- |
| `lint` | `make lint`, `make format-check` and `make types` pass |
| `build` | The wheel works in a clean environment, away from the sources |
| `test` | The tests pass on Python 3.12, 3.13 and 3.14 on Ubuntu, on Python 3.14 on Windows and, once a pull request is merged and before a release, on Python 3.14 on macOS |
| `lowest-dependencies` | The tests pass with the oldest allowed versions |
| `browser` | `make test-browser` checks calculations in Pyodide, where NumPy defaults to 32-bit integers |
| `all-checks` | All jobs above succeeded. Require this one in the branch rules, so that the list there never has to change |

The [browser check](verification.md#integers-in-a-browser) runs separately on Ubuntu.
It needs Node with npm and a network connection. Pyodide supplies Python, so a fresh
checkout needs no `make setup` for this check. The job has five minutes. A second Node
process stops Pyodide after four minutes or if one test takes more than 30 seconds.

To change Pyodide, update the exact version and npm lock together in
`.github/scripts/browser/`. The npm lock pins the interpreter and its package list.
`.github/scripts/browser/run.mjs` reads the wheel names and SHA-256 hashes from that
list and checks each download before unpacking it. ASE is absent from the list.
Update its wheel URL and hash together from PyPI.

The tests are divided among three machines, because all of them take 10 to 20 minutes on
one: `--part 2/3` takes every third test, beginning with the second. The option is in
`conftest.py`, and `tests/test_parts.py` shows that no test is left out. The tests that
read the results of one browser are a group (`in_one_browser` in
`src/pormake/web/tests/browser.py`): they stay in one part and in one process, because every
further process would open the browser again and wait 2 to 5 minutes for the same results.
If a browser stops answering, the failed test names the check in which it stopped and
shows what the browser wrote last.

Pull requests do not wait for macOS, because GitHub often has no computer free for it. If
a change depends on the system, start the tests with macOS by hand:
`make ci BRANCH=NAME`.

`.github/workflows/weekly.yaml` runs every Monday. It fetches the real RCSR files,
runs the tests with the newest versions of all dependencies, and builds the rods and sheets
with the nets and linkers that their [index](data-sources.md#what-can-be-built) names. A failure of the first two
usually means that the outside world has changed, not the code. If a combination is lost, a
change of the last week made the builder worse. The summary of this run
shows which share of the lines the tests reach.

## Release a version

A version goes to PyPI when a tag is pushed. PyPI trusts this repository and the
workflow file directly (OIDC), so there is no token to keep.

1. In a pull request, set the version with `make version VERSION=X.Y.Z`. It changes
   `pyproject.toml` and `uv.lock`. In `CHANGELOG.md`, turn `Unreleased` into
   `## [X.Y.Z] - YYYY-MM-DD`, start a new empty `Unreleased` section, and add the
   link at the end of the file.
2. Merge it after the checks have passed.
3. Tag the merge commit as `vX.Y.Z`, with the `v`, and push the tag.
4. In the next pull request, set the version of the coming release with `.dev0` at the
   end, such as `make version VERSION=0.4.0.dev0`. A package built from the repository is then
   not mistaken for the one on PyPI.

`.github/workflows/release.yml` then checks that the tag equals the version and that
the changelog has a section for it, runs all checks again, uploads the files that
the `build` job of these checks has made to PyPI, and creates a release on GitHub with the text of the changelog.

You can test a tag before you push it. This prints the text of the release, or what is
wrong:

```bash
make release-check TAG=vX.Y.Z
```

> **Caution**
>
> Do not rename `release.yml` and do not add `environment:` to its jobs. PyPI
> identifies the publisher by both, and publishing would fail. A version on PyPI
> cannot be replaced; a mistake needs a new version number.

The package contains neither `docs/` nor `.github/`. The wheel is about 2 MB.
`Database` reads its files from the installed package, so a new kind of data file must
be inside `src/pormake/` to reach the user.
