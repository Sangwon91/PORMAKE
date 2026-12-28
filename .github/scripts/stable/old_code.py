"""Run the examples of 0.2.3 and compare its public calls with this version."""

import argparse
import ast
import contextlib
import hashlib
import importlib
import inspect
import io
import json
import re
import sys
import tempfile
import textwrap
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import record
from trial_outcome import write_trial

from pormake.platform.bounded import BoundedWorker, TaskError

TAG = "v0.2.3"
DECOMPOSER = "example/notebook/decomposer-test.ipynb"
CHARGED = "example/notebook/test_charged.py"
HKUST = "example/script/1_make_HKUST1.py"
CORRECTED = (
    "653 of the 867 bundled building blocks have changed, "
    "so unit cell sizes change."
)
SETTLED = (
    "Blocks move off the edges of the net, and the cell changes with them."
)
REMOVED = "`pormake.experimental` is gone."
REMOVED_METHODS = (
    "Its methods\n  `distance_based_build` and "
    "`nearest_two_based_build` are gone."
)
CELL = "HKUST-1 cell lengths 27.14 -> 26.37"
CHANGES = {
    ("README 11", CELL): CORRECTED,
    (HKUST, CELL): CORRECTED,
    (DECOMPOSER, CELL): CORRECTED,
    (CHARGED, "HKUST-1 cell lengths 27.14 -> 26.97"): SETTLED,
    (
        "README 26",
        "RMSD at acs node type 0: 0.02 -> RMSD at acs node type 0: 0.00",
    ): CORRECTED,
    ("README 30", "RMSD: 0.16 -> RMSD: 0.15"): CORRECTED,
    (DECOMPOSER, "import of pormake.experimental removed"): REMOVED,
    ("pormake.experimental.decomposer", "module removed"): REMOVED,
    (
        "pormake.topology",
        "Topology.describe was (symmetry_edge_type=False, slot_info=False, "
        "file=sys.stdout), is (symmetry_edge_type=False, slot_info=False, "
        "file=None)",
    ): (
        "`Topology.describe` prints to the present `sys.stdout`, so that "
        "`contextlib.redirect_stdout`\n  catches its text."
    ),
    (
        "pormake.neighbor_list",
        "NeighborList.distance_based_build is gone",
    ): REMOVED_METHODS,
    (
        "pormake.neighbor_list",
        "NeighborList.nearest_two_based_build is gone",
    ): REMOVED_METHODS,
    (
        "pormake.neighbor_list",
        "NeighborList was (atoms, method), is (data)",
    ): (
        "`NeighborList` is created from given connections, "
        "not from atoms and a method name."
    ),
}


@dataclass(frozen=True)
class Piece:
    """One separately counted example, with any printed answer in the tag."""

    name: str
    code: str
    output: str = ""


def released(path: str) -> str:
    """Read source without importing any code from the older package."""
    return record.git("show", f"{TAG}:{path}")


def examples() -> list[list[Piece]]:
    """Group blocks that share variables. Each notebook counts as one piece."""
    readme = released("README.md")
    blocks = re.findall(
        r"^```python\n(.*?)^```(.*?)(?=^```python|\Z)", readme, re.S | re.M
    )
    session = []
    for number, (code, after) in enumerate(blocks, 1):
        # The final unlabelled fence is the input N10.xyz, not an answer.
        answer = re.search(r"^```\n(.*?)^```", after, re.S | re.M)
        output = (
            answer[1]
            if answer and (".describe()" in code or "print(" in code)
            else ""
        )
        session.append(Piece(f"README {number}", code, output))
    groups = [session]
    files = record.git(
        "ls-tree",
        "-r",
        "--name-only",
        TAG,
        "example/script",
        "example/notebook",
    )
    for path in files.splitlines():
        if path.endswith(".py"):
            groups.append([Piece(path, released(path))])
        elif path.endswith(".ipynb"):
            cells = [
                c
                for c in json.loads(released(path))["cells"]
                if c["cell_type"] == "code"
            ]
            code = "\n\n".join("".join(c["source"]) for c in cells)
            output = "".join(
                "".join(o["text"])
                for c in cells
                for o in c["outputs"]
                if o.get("name") == "stdout"
            )
            groups.append(
                [Piece(path, code, "" if path == DECOMPOSER else output)]
            )
    if not session or any(not p.code.strip() for g in groups for p in g):
        raise ValueError("missing example code")
    return groups


def prepare(folder: Path, first: str) -> None:
    """Copy inputs for the README and charged example."""
    if first == "README 1":
        xyz = (
            released("README.md").split("`N10.xyz`:\n```\n")[1].split("```")[0]
        )
        (folder / "N10.xyz").write_text(xyz, "utf-8")
    if first == CHARGED:
        (folder / "bbs").mkdir()
        for name in ("N10", "N409"):
            path = f"bbs/{name}_charged.xyz"
            (folder / path).write_text(
                released("example/notebook/" + path), "utf-8"
            )


def no_window(atoms, *args, **kwargs):
    """Keep the real view methods and check the atoms they pass to ASE."""
    from ase import Atoms

    if not isinstance(atoms, Atoms) or not len(atoms):
        raise ValueError("view needs atoms")


def printed_changes(expected: str, actual: str) -> list[str]:
    """Ignore spacing, preserving every slot, type and number in order."""
    before, after = (" ".join(text.split()) for text in (expected, actual))
    if not before or before == after:
        return []
    if before.startswith("RMSD"):
        # Keep the other printed values in the comparison as well.
        lines = [line.strip() for line in expected.splitlines() if line.strip()]
        got = [line.strip() for line in actual.splitlines() if line.strip()]
        if len(lines) == len(got):
            return [
                f"{a} -> {b}" for a, b in zip(lines, got, strict=True) if a != b
            ]
    offset = next(
        (
            i
            for i, (a, b) in enumerate(zip(before, after, strict=False))
            if a != b
        ),
        min(len(before), len(after)),
    )
    return [
        f"printed {after[offset : offset + 60]!r}, "
        f"expected {before[offset : offset + 60]!r}"
    ]


def check_slots(topo) -> list[str]:
    """Check slot order within types against hashes from pymatgen."""
    import numpy as np

    # The same arrays as slot_hash in test_topology_samples, here read from
    # the actual object on which the example addresses slots.
    path = record.ROOT / "src/pormake/nets/tests/data/slot_hashes.txt"
    hashes = dict(
        line.split()
        for line in path.read_text().splitlines()
        if not line.startswith("#")
    )
    nodes, edges = topo.node_indices, topo.edge_indices
    ends = [topo.get_edge_ends(i) for i in edges]
    if [*nodes, *edges] != list(range(topo.n_slots)):
        return [f"{topo.name} slot indices changed"]
    for i in nodes:
        if topo.cn[i] != len(topo.get_neighbor_indices(i)):
            return [f"{topo.name} slot {i} coordination number changed"]
    for i, (a, b, _) in zip(edges, ends, strict=True):
        types = sorted((topo.node_types[a], topo.node_types[b]))
        if list(topo.get_edge_type(i)) != types:
            return [f"{topo.name} slot {i} edge type changed"]
    positions = topo.atoms.get_scaled_positions(wrap=False)[nodes]
    digest = hashlib.blake2b(digest_size=8)
    for array in (
        topo.node_types[nodes],
        np.rint(positions * 3141.592653589793),
        [pair[:2] for pair in ends],
        [pair[2] for pair in ends],
        -1 - topo.node_types[edges],
    ):
        digest.update(np.asarray(array, dtype="<i8").tobytes())
    if digest.hexdigest() != hashes[topo.name]:
        return [f"{topo.name} slot order or connectivity changed"]
    return []


def cif_changes(name: str, code: str) -> list[str]:
    """Compare HKUST-1 with the tagged integration test and blocks."""
    import numpy as np
    from ase.io import read

    changes = []
    for filename in re.findall(r"""\.write_cif\(["']([^"']+)["']\)""", code):
        atoms = read(filename, store_tags=True)
        if atoms.get_chemical_formula() != "C288H96Cu48O192":
            changes.append(f"{filename}: {atoms.get_chemical_formula()}")
        charges = atoms.info["_atom_type_partial_charge"]
        if charges != [float(name == CHARGED)] * 624:
            changes.append(f"{filename}: wrong partial charges")
        # 32 rings with 9 bonds, 24 clusters with 17, 96 joints.
        if len(atoms.info["_geom_bond_distance"]) != 792:
            changes.append(f"{filename}: wrong bond count")
        if not np.allclose(atoms.cell.angles(), 90, atol=0.01):
            changes.append(f"{filename}: angles {atoms.cell.angles()}")
        lengths = sorted({f"{x:.2f}" for x in atoms.cell.lengths()})
        if lengths != ["27.14"]:
            changes.append(
                f"HKUST-1 cell lengths 27.14 -> {', '.join(lengths)}"
            )
    return changes


class Session:
    """One namespace in one worker, retained across README headings."""

    def __init__(self, folder: Path):
        """Use a separate working directory for each script or notebook."""
        self.folder = folder
        self.scope = {"__name__": "__main__"}

    def __call__(self, piece: Piece) -> list[str]:
        """Report exceptions at their source and still check any CIF written."""
        # Only PORMAKE imported these in 0.2.3. Development dependencies in
        # the worker must not hide a regression in an ordinary installation.
        sys.modules.update(jax=None, pymatgen=None)
        import pormake as pm

        changes = []
        printed = io.StringIO()
        with (
            contextlib.chdir(self.folder),
            patch("ase.visualize.view", no_window),
        ):
            try:
                with contextlib.redirect_stdout(printed):
                    exec(compile(piece.code, piece.name, "exec"), self.scope)
            except ModuleNotFoundError as error:
                if str(error).startswith(
                    "pormake.experimental was removed in version 1.0:"
                ):
                    changes.append("import of pormake.experimental removed")
                else:
                    raise
            changes += printed_changes(piece.output, printed.getvalue())
            changes += cif_changes(piece.name, piece.code)
            for name, obj in list(self.scope.items()):
                if isinstance(obj, pm.Topology) and f"{name} =" in piece.code:
                    changes += check_slots(obj)
        return changes


def run_group(
    group: list[Piece], *, seconds: float = 120
) -> dict[str, list[str]]:
    """Keep counting after an exception, timeout or worker crash."""
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        prepare(Path(folder), group[0].name)
        with BoundedWorker(
            Session(Path(folder)), seconds=seconds, gigabytes=2
        ) as worker:
            for piece in group:
                try:
                    results[piece.name] = worker.run(piece)
                except TaskError as error:
                    results[piece.name] = [str(error)]
    return results


def old_arguments(name: str, function: ast.FunctionDef) -> list[str]:
    """Describe a tagged call in the notation of tests/interface.py."""
    decorators = [ast.unparse(d) for d in function.decorator_list]
    if "property" in decorators:
        return ["attribute"]
    args = function.args
    places = [a.arg for a in args.args]
    for i, value in enumerate(args.defaults, len(places) - len(args.defaults)):
        places[i] += "=" + ast.unparse(value)
    if places[:1] == ["self"]:
        places.pop(0)
    # The variadic arguments here were forwarded to the two private
    # _write_cif_* methods, both of which took only scale=1.0.
    if name == "Topology.write_cif" and args.vararg:
        return [*places, "scale=1.0"]
    if args.vararg:
        places.append("*" + args.vararg.arg)
    named = [
        a.arg + ("" if value is None else "=" + ast.unparse(value))
        for a, value in zip(args.kwonlyargs, args.kw_defaults, strict=True)
    ]
    if args.kwarg:
        # Builder.build read exactly these two keys from kwargs. build_by_type
        # also forwarded permutations. Other keys were silently ignored.
        if name == "Builder.build":
            named += ["accuracy=6", "wrap=True"]
        elif name == "Builder.build_by_type":
            named += ["accuracy=...", "permutations=...", "wrap=..."]
        else:
            named.append("**" + args.kwarg.arg)
    return [*places, "*", *sorted(named)] if named else places


def old_names(source: str) -> dict[str, list[str]]:
    """Extract definitions, including constructors, properties and operators."""
    names = {}
    for item in ast.parse(source).body:
        if isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name) and not target.id.startswith(
                    "_"
                ):
                    names[target.id] = ["attribute"]
        elif isinstance(item, ast.FunctionDef) and not item.name.startswith(
            "_"
        ):
            names[item.name] = old_arguments(item.name, item)
        elif isinstance(item, ast.ClassDef) and not item.name.startswith("_"):
            names[item.name] = []
            names.update(old_methods(item))
    return names


def old_methods(cls: ast.ClassDef) -> dict[str, list[str]]:
    """Keep argument order and defaults, including property setters."""
    names = {}
    for method in cls.body:
        if not isinstance(method, ast.FunctionDef):
            continue
        name = f"{cls.name}.{method.name}"
        if method.name == "__init__":
            name = cls.name
        elif method.name.startswith("_") and method.name not in {
            "__getitem__",
            "__iter__",
            "__mul__",
            "__rmul__",
        }:
            continue
        if any(
            ast.unparse(d).endswith(".setter") for d in method.decorator_list
        ):
            name += ".fset"
        names[name] = old_arguments(name, method)
    return names


def interface_tools():
    """Use the signature conventions of the interface tests."""
    tests = str(record.ROOT / "tests")
    sys.path.insert(0, tests)
    try:
        return importlib.import_module("interface")
    finally:
        sys.path.remove(tests)


def comparable(interface: dict[str, list[str]]) -> dict[str, list[str]]:
    """Treat the two spellings of an empty sequence default as equivalent."""
    return {
        name: [
            arg.removesuffix("=[]") + "=()" if arg.endswith("=[]") else arg
            for arg in args
        ]
        for name, args in interface.items()
    }


def assigned_names(cls: ast.ClassDef) -> set[str]:
    """Collect public class and instance fields, including unpacked targets."""
    names = set()
    for node in ast.walk(cls):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        for target in targets:
            for part in ast.walk(target):
                match part:
                    case ast.Attribute(
                        value=ast.Name(id="self"), attr=name, ctx=ast.Store()
                    ):
                        names.add(name)
                    case ast.Name(id=name, ctx=ast.Store()) if node in cls.body:
                        names.add(name)
    return {name for name in names if not name.startswith("_")}


def missing_attributes(source: str, module) -> list[str]:
    """Look for old attributes in the class and its bases."""
    losses = []
    absent = object()
    for item in ast.parse(source).body:
        if not isinstance(item, ast.ClassDef) or item.name.startswith("_"):
            continue
        cls = getattr(module, item.name, None)
        if not isinstance(cls, type):
            continue
        assigned = set()
        for base in cls.__mro__:
            if base.__module__ == "builtins":
                continue
            code = textwrap.dedent(inspect.getsource(base))
            assigned.update(assigned_names(ast.parse(code).body[0]))
        for name in sorted(assigned_names(item)):
            value = inspect.getattr_static(cls, name, absent)
            if callable(value) or isinstance(
                value, (classmethod, staticmethod)
            ):
                losses.append(f"{item.name}.{name} became a method")
            elif value is absent and name not in assigned:
                losses.append(f"{item.name}.{name} is gone")
    return losses


def module_breaks(source: str, module) -> list[str]:
    """Compare each public definition at its released import address."""
    tools = interface_tools()
    old = old_names(source)
    now = {}
    for name, args in old.items():
        value = module
        try:
            for part in name.split("."):
                value = getattr(value, part)
        except AttributeError:
            continue
        if args == ["attribute"] and "." not in name:
            now[name] = ["attribute"]
        elif value is not None:
            now[name] = tools._arguments(value)
    breaks = tools.find_breaks(comparable(old), comparable(now))
    return breaks + missing_attributes(source, module)


def interface_changes() -> dict[str, list[str]]:
    """Check both the current record and the names of the actual release."""
    import pormake

    tools = interface_tools()
    losses = tools.find_breaks(
        comparable(json.loads(tools.RECORD.read_text("utf-8"))),
        comparable(tools.read_interface()),
    )
    recorded = tools.BLOCK_NAMES.read_text("utf-8").split()
    losses += [
        f"block {b} is gone"
        for b in sorted(set(recorded) - set(tools.read_block_names()))
    ]
    exports = ast.parse(released("src/pormake/__init__.py"))
    for node in exports.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                if not hasattr(pormake, name):
                    losses.append(f"pormake.{name} is gone")
    changes = {"interface": losses}
    paths = record.git("ls-tree", "-r", "--name-only", TAG, "src/pormake")
    for path in paths.splitlines():
        if not path.endswith(".py") or path == "src/pormake/__init__.py":
            continue
        module = path[4:-3].replace("/", ".").removesuffix(".__init__")
        source = released(path)
        try:
            current = importlib.import_module(module)
        except ModuleNotFoundError as error:
            if str(error).startswith(
                "pormake.experimental was removed in version 1.0:"
            ):
                changes[module] = ["module removed"]
            else:
                changes[module] = [str(error)]
        else:
            changes[module] = module_breaks(source, current)
    return changes


def evaluate(
    results: dict[str, list[str]],
    api: dict[str, list[str]],
    changelog: str,
    *,
    trial: bool = False,
):
    """Count each broken piece once and each interface loss separately."""
    if not results or not api:
        raise ValueError("no examples or interface checked")
    differences = {
        (name, change)
        for name, changes in (results | api).items()
        for change in changes
    }
    stale = set(CHANGES) - differences
    if trial:
        stale = {key for key in stale if key[0] in results or key[0] in api}
    if stale:
        raise ValueError(f"outdated changelog entries: {sorted(stale)}")
    broken = set()
    losses = 0
    notes = []
    for name, change in sorted(differences):
        reason = CHANGES.get((name, change))
        if reason and reason in changelog:
            notes.append(f"{name}: {change} ({' '.join(reason.split())})")
        else:
            notes.append(f"{name}: {change}")
            if name in results:
                broken.add(name)
            else:
                losses += 1
    return {
        "pieces of old code": len(results),
        "broken and not in the changelog": len(broken),
        "losses in the interface": losses,
    }, notes


def main(arguments: Sequence[str]) -> None:
    """Run all pieces or a prefix, and check the interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(arguments)
    groups = examples()
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be positive")
        remaining = args.limit
        selected = []
        for group in groups:
            if remaining > 0:
                selected.append(group[:remaining])
                remaining -= len(group)
        groups = selected
    with ThreadPoolExecutor(max_workers=args.processes) as pool:
        results = {
            name: changes
            for group in pool.map(run_group, groups)
            for name, changes in group.items()
        }
    api = interface_changes()
    changelog = (record.ROOT / "CHANGELOG.md").read_text("utf-8")
    values, notes = evaluate(
        results, api, changelog, trial=args.limit is not None
    )
    if args.limit is None:
        record.write_outcome(args.out, 7, values, notes)
    else:
        write_trial(args.out, 7, values, notes)
    print(values, *notes, sep="\n")
