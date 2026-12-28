---
handbook_format: markdown
catalog_schema: 1
---

# PORMAKE Handbook

This Handbook describes how PORMAKE works now: what each part is for, what must
stay true when the code changes, and how to prove that a change is right. It is
written for people who change the code. To use the library, start with the
[README](../../README.md) or [what PORMAKE can do, and why](../features.md).

If the Handbook and the code disagree, the code shows what happens and the
Handbook shows what was intended. One of them is wrong; fix it in the same pull
request.

## Topics

Read the first three topics once. Open the others when the last column matches
your change.

<!-- handbook-catalog:start -->

| role | file | responsibility | read or update when |
| --- | --- | --- | --- |
| purpose | [purpose.md](purpose.md) | What PORMAKE is for, what it leaves out, where each kind of fact is defined, and the known limits | The scope, a source of truth or a known limit changes |
|  | [documents.md](documents.md) | Which text answers which question, who owns each fact, and what to write when a function is added | A text is added, moved or grows, or a function is added |
|  | [domain.md](domain.md) | The words of the project: net, slot, types, building block, permutation, twist, strain, rod, sheet, and those of the decomposer | A term is unclear, or a new concept gets a name |
| architecture | [architecture.md](architecture.md) | The build pipeline, the modules and their dependency direction, and the invariants with the tests that protect them | A module is added or gets a new dependency, or an invariant is touched |
|  | [data-sources.md](data-sources.md) | Bundled files, RCSR and its corrections, the cache, the block formats, and how to add a net source, a net or a block | A reader, a data file, a download or a correction changes |
|  | [numerics.md](numerics.md) | Numerical tolerances, search limits and weights: value, place and reason | A threshold changes, or a result differs in the last digits |
| verification | [verification.md](verification.md) | Which check proves which kind of change, and what the tests do not show | A test, a reference file or a check changes, and before every pull request |
|  | [stable.md](stable.md) | The ten limits that a version has to reach before it is released, how they are measured, and the procedure | A version is about to be released, or a program that measures a limit changes |
|  | [operations.md](operations.md) | Development setup, change recipes, continuous integration and release | A workflow, a dependency, the packaging or the release process changes |

<!-- handbook-catalog:end -->

## Where things are

<!-- handbook-filemap:start -->

| path pattern | responsibility | update trigger | who updates |
| --- | --- | --- | --- |
| `src/pormake/` | The library, one folder for each thing it does, see [architecture.md](architecture.md#folders) | A change of behaviour | The author of the change |
| `src/pormake/web/` | The local web page: server, catalogue, page files | A change of the page or its limits | The author of the change |
| `src/pormake/database/` | Bundled nets and building blocks | A net or block is added or corrected | The author of the change |
| `src/pormake/decomposer/` | From a crystal to blocks and net, and back | A change of the conventions, the options or the proof | The author of the change |
| `src/pormake/compat/` | The addresses and helpers of version 0.2 | A module that was in a release moves | The author of the change |
| `src/pormake/*/tests/`, `tests/` | The tests of each folder; those of the package as a whole, and what tests share | Any change of behaviour | The author of the change |
| `tests/data/`, `src/pormake/*/tests/data/` | Reference data that did not come from this code, and `results.json`, a record of its results | The reference itself is shown to be wrong, or a [recorded result](verification.md#when-a-recorded-result-changes) changes on purpose | The author, with the source in the commit message |
| `docs/features.md` | Every public function, under the question that it answers | A public name, option or command is added, or its explanation moves | The author of the change |
| `docs/examples.md` | Code to start from, and what it prints | An example no longer runs or prints something else | The author of the change |
| `skills/pormake/` | What AI agents have to know to use PORMAKE | A name, an option or a number that it mentions changes, or an agent went wrong | The author of the change |
| `.github/` | Checks, weekly jobs, release | The checks or the release process change | The maintainer |
| `docs/adr/` | Why large decisions were made | A decision is made or replaced | The maintainer accepts by merging |
| `docs/releases/` | What was measured for each version | `make stable-report` writes it before a release | The maintainer |
| `docs/superpowers/specs/` | Design notes of finished and running work | The design they describe changes | The author of the design |
| `docs/handbook/` | This Handbook | The code no longer matches a statement here | The author of the change |

<!-- handbook-filemap:end -->

Decisions with real alternatives are recorded in the
[decision records](../adr/index.md). Plans are in the
[roadmap](../../ROADMAP.md) and finished changes in the
[changelog](../../CHANGELOG.md).
