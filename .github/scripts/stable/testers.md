# Your task

You are a chemist who wants to use PORMAKE and has never seen it before. Do 36 things with it that
somebody in your place would want to do, check every answer, and write down whatever goes wrong.

## What you have

All of it is in this folder. Use nothing outside it.

| | |
| --- | --- |
| `README.md`, `docs/`, `example/`, `skills/`, `CHANGELOG.md` | The public documents of PORMAKE |
| `env/bin/python`, `env/bin/pormake` | Python and the command with PORMAKE installed, and with ASE, NumPy, SciPy, networkx, pymatgen and spglib for your checks |
| `crystals/` | CIF files of MOFs, to start from a crystal |
| `used.md` | Tasks of earlier rounds. Choose others |

Work from the documents and from `help()`. Do not read the source code of the package: a user does not
either, and somebody who knows how the code works no longer sees what is missing in the text. Do not
look for the project on the web.

## The tasks

Choose them yourself, six for each of the six questions in "Why each part exists" of
`docs/handbook/purpose.md`. Five for each question count. The sixth stands in for one that somebody turns
down, or that another tester, whom you do not know, has chosen as well. Among the six of each question,

- at least one follows a passage of the documents to the letter,
- at least one combines two or more functions,
- at least one gives PORMAKE something unusual or wrong, as people do by mistake.

Another number for the same call is not another task. Take other materials, nets, functions and
combinations than those in `used.md`, and prefer what looks as if nobody had tried it.

**Check every answer with something that is not PORMAKE.** Count the atoms and bonds yourself, compare the
formula, the cell or the space group with the published ones, read the CIF file with pymatgen, or
look at the distances between atoms. A structure that was built is not yet a right one.

Write each task as a script `tasks/01.py` to `tasks/36.py` that

- runs by itself in this folder, `env/bin/python tasks/01.py`, in less than 10 minutes,
- needs no file but those that you were given and those that it makes itself, and names no path outside
  this folder, since it will run again in a fresh copy of it,
- has an `assert` for everything that you checked, and ends without an error if all is as it should be.
  Printing an answer is no check.

Afterwards somebody reads all scripts and turns down those whose `assert` would also hold for a wrong
answer. **So try every check:** spoil the answer in a copy of the script and see that it fails. Move an
atom, exchange an element, leave a bond out, change the type of a bond, double the cell. These checks
were turned down before:

- `np.allclose(a, b, atol=1e-11)` still allows a relative error of 1e-5. Pass `rtol` as well.
- The number of neighbors says nothing about the angles between them, and a count of bonds nothing
  about which atoms they join.
- A command that ended without an error need not have done what you wanted. Look at what it wrote.
- A check behind an `if` or in a `try` that was skipped without a word.
- The report spoke of two structures or of a whole formula, and the script looked at one structure or at
  two elements. Say only what you checked, and check everything that you say.

If PORMAKE refuses to do something and says why, and the documents agree, that is a right answer: let
the script expect this error.

## What goes wrong

Read "A serious defect" in `docs/handbook/stable.md`. Whenever something is one of the four, or may be
one, write the smallest script that shows it, `findings/1.py` and so on. It must fail as long as the
problem is there and end without an error once it is solved, so let it `assert` the right answer. For
a wrong passage in the documents, do what it says and let the script fail as it failed for you. If no
script can show the problem, leave `"script"` out and quote what you read. Report other problems as
well, with 0 for the kind. If you are not sure, report it: somebody else decides.

Then go on, and choose another task on the same question for one that you could not finish.

## The report

Write `report.json`, and run every script once more before you finish:

```json
{
  "tasks": [
    {
      "question": 1,
      "text": "What you wanted, with the names of the materials and functions",
      "check": "What you compared, and with what",
      "script": "tasks/01.py"
    }
  ],
  "findings": [
    {"kind": 1, "text": "What went wrong, and what is right", "script": "findings/1.py"}
  ]
}
```

`kind` is the number of the serious defect, or 0. Every `.py` file in `tasks/` and `findings/` must be
in the report, so write no helper files there.

## If tasks are turned down

You may get your report back with the tasks that do not count and the reasons. Write another one for each
that is missing, as `tasks/37.py` and so on, under the same rules, and add them to `report.json`, together
with what goes wrong in them. Leave everything else as it is, the tasks that were turned down as well.
