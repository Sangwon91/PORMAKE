# Leave nothing loose at the top of the package

| | |
| --- | --- |
| Number | 0014 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-26 |
| Decider | The owner of the project |
| Source | A request of the owner: whoever opens `src/pormake/` should see what the package does |

## Context

[ADR 0010](0010-folders-by-feature.md) sorted the package into folders and left 17 files beside
them. Eight were shared by several folders. Seven were there only for scripts for version 0.2: the
helpers in `utils.py`, and six files that led from an old address to the new one. The other two
were the command line, with 876 lines, and `__main__.py`.

Nobody could tell from the list which file mattered. Most of the shared files had an owner all
the same: what a metal is belongs to the blocks, and what overlaps is a question of the
assembly, which every user of `contacts.py` may use anyway.

## Decision

- **Only `__init__.py`, `__main__.py`, `py.typed` and folders lie in `src/pormake/`.**
  `tests/test_folders.py` fails for anything else.
- **What is shared goes to the nearest folder that all its users may use:** `contacts.py` to
  `assembly`, `metals.py` to `blocks`, `neighbor_list.py` to `nets`.
- **What knows nothing of nets and blocks goes to `platform`:** messages, limits on time and
  memory, the writer of CIF files, and directions around a point. `platform` uses no other folder.
- **The command line is the folder `cli`** with a module for each command.
- **All that exists only for scripts for 0.2 is in `compat`:** the helpers of `pormake.utils`, and
  one table of old addresses with an import hook that reads it. The hook gives the same module
  object as the new address, as the files did.
- **An address that was never in a release gets no entry** in this table.

## Trade-off

**For:** The list of folders says what the package does. One table shows which old addresses
exist, and all of them can go one day by deleting one folder.

**Against:** An import hook is less obvious than a file. Programs that only read the source, such
as type checkers and editors, no longer find the old addresses; running scripts do. The history of
a file has to be followed over one more move.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Keep a file for each old address | They were six of the 17 files, and `log`, `neighbor_list` and `local_structure` would have become three more |
| Keep the old addresses as files in `compat` and put this folder on the search path of the package | Python would load a second copy of a module under the old name, or need the same lines in every file |
| Enter the old names in `sys.modules` when `pormake` is imported | It would have to load all these modules at once, and `import pormake` and `pormake --help` would take about ten times as long |
| A folder `shared` or `common` for everything that several folders use | It says nothing about its content, and such a folder grows |
| Move `local_structure.py` to `nets` or `blocks` | Both use it, and neither may use the other |

## Consequences

- `import pormake.builder` and the other addresses of version 0.2.3 work as before, also for
  pickled objects. `src/pormake/compat/tests/test_old_addresses.py` tries every way to import them.
- `import pormake` still loads no other part of the package except for the table.
- This replaces two consequences of ADR 0010: that shared files stay at the top, and that the old
  addresses are files there.
- If a module that was in a release moves, its old address needs an entry in `NEW_ADDRESSES`.
