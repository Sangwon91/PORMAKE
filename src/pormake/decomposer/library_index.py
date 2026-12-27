"""Read the index of a library, one line of JSON for each file."""

import json
from pathlib import Path
from typing import Any, TypeGuard

# What is known about a file, as JSON holds it. Its keys depend on the ``status``, and
# an index may come from another version of PORMAKE.
type Entry = dict[str, Any]

_UNIT_KEYS = {"name", "count", "block", "distance", "known_as"}


def read_index(path: Path) -> tuple[dict[str, Entry], int]:
    """Read the entries that are whole.

    A program that was stopped while it wrote, or an editor, can leave lines that are
    cut off or are no entry.

    Parameters
    ----------
    path : pathlib.Path
        The index.

    Returns
    -------
    entries : dict
        The last entry of every file, by its name.
    n_damaged : int
        How many lines were left out.
    """
    entries, n_damaged = {}, 0
    # Names of files may contain characters that `str.splitlines` takes for ends.
    for line in path.read_bytes().split(b"\n"):
        if not line.strip():
            continue
        try:
            entry = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):
            entry = None
        if _is_entry(entry):
            entries[entry["file"]] = entry
        else:
            n_damaged += 1
    return entries, n_damaged


def is_done(entry: Entry) -> bool:
    """Return whether a file gave a result, and not the reason why there is none."""
    return bool(entry.get("status") == "done")


def _is_entry(entry: object) -> TypeGuard[Entry]:
    """Return whether the content of a line describes a file."""
    if not (
        isinstance(entry, dict)
        and isinstance(entry.get("file"), str)
        and isinstance(entry.get("options"), dict)
        and "verify" in entry["options"]
        and "sha256" in entry
    ):
        return False
    if not is_done(entry):
        return "status" in entry and "reason" in entry
    units, nets = entry.get("units"), entry.get("nets")
    return (
        "reproduced" in entry
        and isinstance(units, list)
        and all(isinstance(u, dict) and u.keys() >= _UNIT_KEYS for u in units)
        and isinstance(nets, list)
        and all(isinstance(net, dict) and "names" in net for net in nets)
    )
