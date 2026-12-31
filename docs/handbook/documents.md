# What is written where

> **At a glance**
>
> Every text about PORMAKE answers one question of one reader. Every fact has one owner, and
> all other places link to it, are made from it, or are compared with it by a test.

The reason for these rules is in [ADR 0016](../adr/0016-one-question-per-document.md).

## One question for each text

| Text | Its question | Only here | Not here |
| --- | --- | --- | --- |
| [README](../../README.md) | Do I need this, and does it work in five minutes? | The idea in one picture, the way to the [site](https://pormake.dartwork.io), the first structure | A second example, options, tables of numbers. It stays below 200 lines |
| [features.md](../features.md) | What is possible, why is it there, and what is it called? | One line for each function, under the question that it answers | How it is used or how it works |
| [examples.md](../examples.md) | How do I build something like this? | Code that runs, and what it prints | Why a method was chosen, limits of the search |
| Docstrings | What does this argument take and return? | Types, units, defaults, errors | Stories |
| [Skill](../../skills/pormake/SKILL.md) | Where does an AI agent go wrong? | The order of decisions, and which number means what to do | What an agent finds with `help()` |
| [Known limits](purpose.md#known-limits) | What will it not do? | What a user sees at a limit | Plans |
| This Handbook | What must stay true when I change the code? | Rules, reasons and the tests that protect them | How to use the library |
| [Decision records](../adr/index.md) | Why is it this way and not another? | What was not chosen | The present state |
| [CHANGELOG.md](../../CHANGELOG.md) | What happens to my old script? | What to do about each change | Functions explained in full |

A new text starts with its question. If a text here answers it already, extend that one.

## The six questions come first

[Why each part exists](purpose.md#why-each-part-exists) is where every explanation starts, short
or long. A text that presents PORMAKE as a whole, inside this repository or outside, takes the
six questions in the same words and the same order. It then goes only as deep as its reader needs.
This is how deep each one goes for the same function, the settling of blocks:

| Text | What it says about settling |
| --- | --- |
| README | Blocks settle together with the cell until the bonds between them are right |
| features.md | The option is called `settle`, on the command line `--no-settle` |
| examples.md | ZIF-8 with and without it: 16.78 and 16.97 Å, and the crystal has 17.01 Å |
| Skill | A strain below 1 is good. If it is larger, take another net or block |
| Docstring | What `settle=False` does, and when nothing settles |
| Handbook | Which weights the bonds have, and the measurements behind them |

## One owner for each fact

[Sources of truth](purpose.md#sources-of-truth) names the owner of each kind of fact. For all other
places, in this order:

1. **Link to it.** This is right whenever the reader can follow the link.
2. **Make it from its owner**, as the release notes are made from the changelog.
3. **Repeat it and test it.** `tests/test_readme.py` runs the code of the README and compares what
   it prints, `tests/test_skill.py` does so for the skill, and `tests/test_docstrings.py` for the
   docstrings. `tests/test_features.py` compares [features.md](../features.md) with the functions
   that there are.

If none of the three is possible, leave the fact out.

## Words

Two reviews in December 2026 found that these texts read like a literal translation. They had
avoided the usual words of the field to stay simple, and were harder to read for it. So:

- **Use the word that a chemist expects.** A rod is infinite and not "without an end". Nets
  interpenetrate, neighbors alternate, a block is replaced. A missing linker is a defect;
  a "gap" is a distance, or a band gap. A node has connection points, not arms.
- **Say what a number measures.** "26.34 Å" needs "cell length" or "distance between layers" next
  to it, and a strain or an RMSD its good and bad values.
- **Name what "it", "this" and "one" stand for** if two things could be meant.
- **A block or a net does nothing on purpose.** It does not ask, want or know. A message says what
  was found, in which slot or file, and what the user can do.
- **Keep it plain.** The usual word is not the grand one: "use", not "utilize".

## Texts outside of this repository

- **An article describes one version** and names it. It is not changed when the library moves on,
  so its numbers are measured once, with the version that it names.
- **A site or a talk shows what one version returns.** It names or pins that version, and takes its
  numbers from the output and not from a document.
- **Neither owns a fact about the library.** What is found there and missing here is written here
  first.

## Pictures

A picture that explains shows one change: before and after, or net and crystal, with the number
that changed. It is drawn from what PORMAKE returns and can be made again: `make picture` draws the one
of the README. Take pictures from an article only if its publisher allows it; drawing them anew
is safer.

The README also shows two pictures of [pormake.dartwork.io](https://pormake.dartwork.io), to lead
readers there. They are not explanations. `make site-pictures` takes them from the public site
with Google Chrome; run it again when the site looks different.

## When you add a function

1. Say which of the six questions it answers. If none, it does not belong here.
2. Write its docstring, and a line in [features.md](../features.md). `tests/test_features.py` fails
   without that line.
3. Put an example into the docstring if the arguments come from other functions, or if one could guess
   them wrongly. It begins with its imports, so that it can be copied, and `tests/test_docstrings.py`
   runs it and compares what it prints. A longer one belongs in [examples.md](../examples.md).
4. Change the skill if an agent would choose wrongly without knowing it.
5. Leave the README as it is, unless one of its six answers has become wrong.
