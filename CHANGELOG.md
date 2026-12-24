# Changelog

All notable changes to **PORMAKE** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changes that affect existing scripts

Apart from the eight nets below, slot numbers are the same as in 0.2.3, so
`bbs[33] = block` still means the same slot. The names of the public classes and
methods are the same as well. Please check these points:

- **Saved `permutations` no longer apply.** The order in which a node lists its
  neighbors is now defined: by ascending slot number. Before, it came from an
  unstable sort. *What to do:* build once without `permutations`, and save
  `framework.info["permutations"]` again.
- **Structures have another geometry.** Linkers, and nodes that fit their slot in
  several ways, are now turned so that neighboring groups lie in one plane. Which
  atoms are bonded does not change. *What to do:* nothing, or pass
  `optimize_orientation=False` to `Builder.build` or `build_by_type` to keep the
  orientation arbitrary as before.
- **Eight names now mean another net:** `dnv`, `fnf`, `msx`, `pti`, `tfm`, `xay`,
  `xbo` and `ydq`. The files did not describe the nets that RCSR publishes under
  these names. *What to do:* do not use old results under these names. The old nets
  of four files have another name in RCSR: use `dnc` for the old `dnv`, `dnf` for
  `fnf`, `zbd` for `xbo`, and `ydq-a` for `ydq`; their slot numbers can differ. RCSR
  does not list the other four.
- **Five nets had wrong edges:** `hjm`, `sxt`, `ulf`, `yyz` and `dng-a`. Their names
  and slots are the same, but edges joined the wrong nodes. *What to do:* build
  structures on these nets again.
- **Unknown names now lead to a download.** `Database.get_topology` asks RCSR for a
  net that is not in the directory. *What to do:* nothing, or use
  `Database(download=False)` or the environment variable `PORMAKE_OFFLINE=1` to
  prevent any connection.
- **A name that does not exist raises a subclass of `KeyError`**:
  `TopologyNotFoundError` or `BuildingBlockNotFoundError`. Before, it was a plain
  `Exception`. If a net is not bundled and RCSR cannot be reached, the error is a
  `RcsrError`. *What to do:* nothing if you catch `Exception`.
- **`write_cif` raises an error when it cannot write.** Before, it wrote a message
  to the log and continued. A file that exists already is left alone. *What to do:*
  catch the error if a script must continue.
- **`Builder.build` raises `TypeError` for an argument it does not know.** Before, a
  misspelled argument was ignored. `accuracy`, `wrap` and `optimize_orientation` can
  be given by name only.
- **No `runtime.log` appears any more.** *What to do:* call
  `pm.log.start_file_log("runtime.log")` if you want the file.
- **Python 3.11.5 or newer is required** (0.2.3 accepted 3.10).

### Added

- Every net of [RCSR](http://rcsr.net) by name, including layers such as `hcb` and
  `sql`. The data files are downloaded on first use and kept in a cache directory,
  which `PORMAKE_CACHE_DIR` changes. `Database.rcsr_topology_list` lists the names
  and `Database.update_topologies()` fetches newer files. ([#27], [#29])
- Layers and rods as topologies. `Topology.periodicity` tells in how many directions
  a net repeats.
- Orientation of linkers and nodes. MOF-5 on `pcu * 2` agrees with the crystal within
  0.03 Å for every atom. `info` of a framework has the new entries
  `twist_residuals`, `max_twist` and `mean_twist`. A warning names a supercell when
  the cell is too small for the best arrangement.
- `pormake.subgroups`: `maximal_subgroups`, `lower_symmetry` and `to_p1` split node
  and edge types by removing symmetry.
- Symmetry classes of edges (negative numbers) as keys of `edge_bbs`, so that
  different edges between the same node types can get different linkers.
- Rods and sheets as building blocks: `PeriodicBlock`, `PeriodicBuilder`, and nine
  blocks cut from published crystals of MOF-74, MIL-53 and pillared-layer MOFs.
- The command `pormake` with `build` and `topology`, and `pormake web`, a web page
  that runs on your own computer and needs no other package.
- `Topology.from_net` builds a topology from a description that is not in a file, and
  `Topology.get_edge_ends` tells which nodes an edge joins.
- `pm.log.start_file_log` and `pm.log.stop_file_log`.
- Type information for type checkers (`py.typed`).
- A [Handbook](./docs/handbook/index.md) for contributors and
  [records of the main decisions](./docs/adr/index.md).
- Documented per-slot linker assignment for edges in the README: edge slots that
  share an edge type are not locked together, so individual edge slots can be
  given different linkers. ([#57])

### Changed

- The edges of a net are computed from its symmetry and checked against the published
  coordination numbers and sequences. Before, they were guessed from distances.
- Topologies are read from their files every time, which is fast enough now. PORMAKE
  neither reads nor writes `.pickle` files.
- The scaler uses its own gradient in double precision. Cell lengths can differ in
  the last digits.
- Matching a node block to its slot is about four times faster.
- `Database.serialize()` does nothing except to show a `DeprecationWarning`.
- The logger is called `pormake`; it was `unique_logger`.
- `NeighborList` is created from given connections, not from atoms and a method name.
- The wheel is smaller, and neither figures nor documents are in the source archive.
- Lower bounds of the dependencies: `numpy>=1.26`, `scipy>=1.11.1` and
  `spglib>=2.7.0` are now listed because PORMAKE imports them directly.

### Fixed

- 40 bundled nets that could not be loaded, for example `ddy`, `roa` and `tcb`. Two of
  them, `llw-z` and `mhq`, had wrong coordinates in their files. ([#27])
- CIF files lost bonds when two atoms were bonded through several cell boundaries, as
  in small cells, and could not hold bonds longer than 6 Å.
- `Topology.write_cif` failed for supercells, and for nets with more types than there
  are chemical elements.
- Importing PORMAKE no longer fails in a directory that is not writable.
- `BuildingBlock` raises `TypeError` for an invalid `has_metal`.
- `MOFDecomposer.connecting_bonds` failed when it was read first.
- `read_building_block_xyz` is spelled correctly. The old name
  `read_budiling_block_xyz` still works.

### Removed

- The dependency on JAX.
- The extra `pormake[web]` with Streamlit. The web page is part of the package.
- `pillow` and `soupsieve` as direct dependencies; PORMAKE does not import them.

## [0.2.3] - 2026-05-30

### Fixed
- Relaxed the `pymatgen` dependency constraint by removing the `< 2024.0.0` upper
  bound (now `pymatgen >= 2023.8.10`). This resolves the unsatisfiable dependency
  set on Python 3.12, where `pymatgen >= 2024` is required. ([#36])

### Added
- NumPy-style docstrings across `src/pormake`.
- A comprehensive `pytest` test suite (unit, integration, and smoke tests) running
  on a CI matrix of Python 3.10–3.12 on Ubuntu and macOS.
- Tag-based PyPI publishing via GitHub Actions using OIDC Trusted Publishing:
  pushing a `v*` tag builds and publishes the release with no API token. ([#58], [#59])

### Changed
- Migrated project management from `poetry` to `uv`.
- Dropped support for Python 3.8 and 3.9; the minimum supported version is now
  Python 3.10.
- Routine dependency updates via Dependabot.

## [0.2.2] - 2024-06-27

_Released on PyPI. This release predates the changelog — see the
[commit history](https://github.com/Sangwon91/PORMAKE/commits/main) for details._

## [0.2.1] - 2024-01-13

### Added
- Building blocks with partial charge. Thanks to [@aniruddha-seal](https://github.com/aniruddha-seal)!

## [0.2.0] - 2023-09-24

### Added
- A module for extracting building blocks from MOFs (MOF Decomposer).

## [0.1.2] - 2023-09-07

_Released on PyPI._

## [0.1.1] - 2022-12-31

_Released on PyPI._

## [0.1.0] - 2022-12-31

- Initial public release on PyPI.

[Unreleased]: https://github.com/Sangwon91/PORMAKE/compare/v0.2.3...HEAD
[0.2.3]: https://pypi.org/project/pormake/0.2.3/
[0.2.2]: https://pypi.org/project/pormake/0.2.2/
[0.2.1]: https://pypi.org/project/pormake/0.2.1/
[0.2.0]: https://pypi.org/project/pormake/0.2.0/
[0.1.2]: https://pypi.org/project/pormake/0.1.2/
[0.1.1]: https://pypi.org/project/pormake/0.1.1/
[0.1.0]: https://pypi.org/project/pormake/0.1.0/
[#27]: https://github.com/Sangwon91/PORMAKE/issues/27
[#29]: https://github.com/Sangwon91/PORMAKE/issues/29
[#36]: https://github.com/Sangwon91/PORMAKE/issues/36
[#57]: https://github.com/Sangwon91/PORMAKE/pull/57
[#58]: https://github.com/Sangwon91/PORMAKE/issues/58
[#59]: https://github.com/Sangwon91/PORMAKE/pull/59
