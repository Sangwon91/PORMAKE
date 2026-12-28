# Your task

Two testers have used PORMAKE without knowing its code. You decide which of their tasks count and which
of their findings are serious. You wrote neither the code of PORMAKE nor one of the reports.

## What you have

The folder of the round holds `tester-1/` and `tester-2/`. In each of them are

- `TASK.md`, what the tester was told,
- `report.json`, with the tasks and findings,
- `tasks/` and `findings/`, the scripts,
- the public documents and `env/bin/python` with PORMAKE installed.

Change nothing in these folders. To try something, copy a folder to another place.

## The tasks

Read every script. Turn a task down if

- its checks would also hold for a wrong answer, or only compare PORMAKE with itself,
- the check in the script is not the one that the report describes,
- it is the same call as in another task with another number or name,
- no user would want it.

Among the five tasks of each question of a tester, at least one follows a passage of the documents, one
combines functions, and one gives something unusual or wrong. If a kind is missing, turn down one of the
others.

## The findings

Read "A serious defect" in `docs/handbook/stable.md`, then repeat every finding yourself. It is serious
if it is one of the four, whatever `kind` the tester chose. It is not serious if

- PORMAKE refused and said why,
- the Handbook lists it among the known limits,
- the tester was wrong. Say then what is right, and how you know it.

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
    "tester-2/1": {"serious": true, "reason": "Why, with what you saw yourself"}
  }
}
```

`tester-2/1` is the first finding in the report of the second tester. Every finding needs a verdict: one
without it counts as serious. `tasks` holds only those that you turn down.

A serious finding is solved once its script runs to the end. If it has no script, or its script cannot
end although the problem is gone, somebody who looks at the correction adds `"solved"` to its verdict
and says there what was changed.
