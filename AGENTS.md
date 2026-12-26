# Working on PORMAKE

PORMAKE builds MOF and COF structures from nets and building blocks. The rules of
the project are in the [Handbook](docs/handbook/index.md). Read these parts before
you change code:

1. [Purpose and scope](docs/handbook/purpose.md): what the library does and what
   it leaves out.
2. [Architecture and invariants](docs/handbook/architecture.md): what must stay
   true, and the test that protects each rule.
3. [Verification](docs/handbook/verification.md): how to prove that a change is
   right.

The [index](docs/handbook/index.md) says which other topic belongs to your change.

## Rules

- Start a branch from `main` and open a pull request. Do not commit to `main`.
- Slot numbers, the order of neighbours, and public names are used by scripts of
  the users. Do not change them by accident.
- Compare results with crystals or published numbers, not with earlier output.
- Update the Handbook and `CHANGELOG.md` in the same pull request as the code.
- Write code, comments and documents in English.

## Commands

```bash
uv sync
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest -n auto
```
