# Your task

Two testers have used PORMAKE without knowing its code. You decide which of their tasks count and which
of their findings are serious. You wrote neither the code of PORMAKE nor one of the reports.

## What you have

The folder of the round holds `tester-1/` and `tester-2/`, where the testers worked. In each of them are

- `TASK.md`, what the tester was told,
- `report.json`, with the tasks and findings,
- `tasks/` and `findings/`, the scripts,
- the public documents, and whatever the scripts left behind.

`given/tester-1/` and `given/tester-2/` are what each of them had at the start, and `env/bin/python` has
PORMAKE installed. Change nothing in all of these. To run a script, copy what its tester was given to
another place, so that nothing they left behind is in the way, and link the environment:

```bash
cp -R given/tester-2 COPY && ln -s "$PWD/env" COPY/env
cp tester-2/tasks/07.py COPY/ && cd COPY && env/bin/python 07.py
```

A program repeats all scripts in this way. Run those where reading leaves a doubt. Some need the network.

Judge PORMAKE by what users see. Look into its code only to find out whether two findings have the
same cause.

## The tasks

Read every script. Turn a task down if

- its checks would also hold for a wrong answer, or only compare PORMAKE with itself,
- the check in the script is not the one that the report describes. If a task has several parts, each
  needs a check,
- it is the same call as in another task of either tester with another number or name. Turn down the one
  that checks less. A script that does this call among other things is another task, provided that it
  checks these other things,
- no user would want it.

Name a wrong answer that the checks would let pass, and try it if you are not sure. If you find none, the
task counts.

A path that exists only on the computer of the tester is no reason. The program notices what
cannot be repeated.

Five tasks of each tester count for each question, and more do not hurt. Among them, at least one follows a
passage of the documents, which include the README, the skill and `help()`, one combines functions, and one
gives something unusual or wrong. One task can be two of these. If a kind is missing, the question does not
count: turn down all its tasks, and give the missing kind as the reason. You need not count: the program
does.

If fewer than five are left for a question, the same tester gets your reasons and writes other tasks, from
`tasks/37.py` on. Read these in the same way and add your answer to `judged.json`.

## The findings

Read "A serious defect" in `docs/handbook/stable.md` of `given/tester-1/`, then repeat every finding
yourself. It is serious if it is one of the four, whatever `kind` the tester chose. It is not serious if

- it is none of the four, such as a warning of a library beside a right answer,
- PORMAKE refused and said why,
- the Handbook lists it among the known limits,
- the tester was wrong. Say then what is right, and how you know it.

Two cases that are easy to misjudge:

- Input that makes no sense, such as an infinite length or a bond of an atom to itself, needs a refusal.
  If PORMAKE returns a structure or writes a file from it without a warning, that is defect 1.
- The documentation of defect 3 is everything that users read: the README, `docs/`, the skill and `help()`.

If you cannot decide, it is serious.

## Your answer

Write `judged.json` into the folder of the round:

```json
{
  "reader": "Who you are, for example the name of the model",
  "tasks": {
    "tester-1/tasks/07.py": "Why it does not count"
  },
  "findings": {
    "tester-2/1": {"serious": true, "reason": "Why, with what you saw yourself"},
    "tester-2/2": {"serious": false, "reason": "What is right, and how you know it"}
  }
}
```

`tester-2/1` is the first finding in the list of the second tester's `report.json`, whatever its script
is called. Every finding needs a verdict: one without it counts as serious. `tasks` holds only those that
you turn down.

A serious finding counts as solved if its script failed with the package of this round
and passes with the package of the present commit. If no script can show the correction,
a reader checks the change and describes it in the verdict.

```json
{"serious": true, "reason": "...", "solved": "The passage on ... says ... now"}
```

The program repeats every accepted task and every finding script with the present package.
All accepted tasks must pass for this round to count. Among the findings, only the serious
ones decide, since the script of a tester who was wrong may fail forever. A fourth serious finding requires another round,
even when all four have been corrected.
