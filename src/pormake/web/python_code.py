"""Write a selection as a script for the Python API."""

import json
import pprint
from collections import defaultdict
from collections.abc import Sequence

from ..periodic_block import periodic_block_names
from ..topology import Topology
from .blocks import is_file, split_reference
from .nets import P1, STACK, Net, node_coordination
from .selection import MIRROR, Selection, edge_order


def python_code(
    selection: Selection,
    topology: Topology,
    *,
    periodic: bool = False,
    arrangement: int = 1,
    steps: Sequence[str] = (),
) -> str:
    """Write a script that builds the selection with the Python API.

    Node types that have no block yet are marked for the reader to fill in.

    Parameters
    ----------
    selection : Selection
        What to build, finished or not.
    topology : Topology
        The net that ``selection.net`` stands for.
    periodic : bool, optional
        Whether node blocks from files are rods or sheets. For bundled ones
        this is known.
    arrangement : int, optional
        Which arrangement of rods or sheets to write, counted from 1.
    steps : sequence of str, optional
        What each step down in symmetry leads to, for comments.
    """
    bundled = set(periodic_block_names())
    periodic = periodic or not bundled.isdisjoint(selection.nodes.values())
    node_class = "PeriodicBlock" if periodic else "BuildingBlock"

    def load(reference, file_class="BuildingBlock"):
        name, mirrored = split_reference(reference)
        if is_file(name):
            call = f"pm.{file_class}({_quote(name)})"
        elif name in bundled:
            call = f"pm.load_periodic_block({_quote(name)})"
        else:
            call = f"database.get_building_block({_quote(name)})"
        return call + ".make_chiral_building_block()" * mirrored

    imports, lines = _write_net(selection.net, steps)
    lines += ["", "node_bbs = {"]
    for t in node_coordination(topology):
        if t in selection.nodes:
            lines.append(f"    {t}: {load(selection.nodes[t], node_class)},")
        else:
            lines.append(f"    {t}: None,  # choose a building block")
    lines.append("}")
    blocks = "topology, node_bbs"
    if selection.edges:
        lines.append("edge_bbs = {")
        for t in sorted(selection.edges, key=edge_order):
            reference = selection.edges[t]
            lines.append(f"    {t}: {load(reference) if reference else None},")
        lines.append("}")
        blocks += ", edge_bbs"

    # Every slot needs a block of its own, so the loops load them anew.
    slots_of = defaultdict(list)
    for i in sorted(selection.slots):
        slots_of[selection.slots[i]].append(i)
    by_slot = []
    for reference, slots in slots_of.items():
        is_node = topology.node_types[slots[0]] >= 0
        file_class = node_class if is_node else "BuildingBlock"
        call = load(reference, file_class) if reference else "None"
        if len(slots) == 1:
            by_slot.append(f"bbs[{slots[0]}] = {call}")
        else:
            by_slot += [
                f"for i in {_wrap(slots, indent=len('for i in '))}:",
                f"    bbs[i] = {call}",
            ]

    lines.append("")
    if periodic:
        lines += _build_periodic(blocks, by_slot, selection.mirror, arrangement)
    else:
        lines += _build(blocks, by_slot, selection)
    if any("database." in line for line in lines):
        lines.insert(0, "database = pm.Database()")
    file_name = selection.title(arrangement) + ".cif"
    lines.append(f"framework.write_cif({_quote(file_name)})")
    return "\n".join(["import pormake as pm", *imports, "", *lines]) + "\n"


def _write_net(net: Net, steps: Sequence[str]) -> tuple[list, list]:
    """Return the imports and the lines that make the net."""
    imports = []
    copies = "" if net.copies is None else f", copies={net.copies}"
    if net.name == STACK:
        call = "pm.stack()" if net.sheets == 1 else f"pm.stack({net.sheets})"
    elif not net.is_file:
        call = f"database.get_topology({_quote(net.name)}{copies})"
    elif net.entry is None:
        call = f"pm.Topology({_quote(net.name)}{copies})"
    else:
        imports.append("from pormake.cgd import read_cgd_nets")
        call = (
            f"pm.Topology.from_net(\n    "
            f"read_cgd_nets({_quote(net.name)})[{net.entry}]{copies}\n)"
        )
    if net.supercell != (1, 1, 1):
        call += f" * {net.supercell}"
    lines = [f"topology = {call}"]
    functions = set()
    for number, step in enumerate(net.symmetry):
        if step == P1:
            functions.add("to_p1")
            lines.append("topology = to_p1(topology)")
            continue
        functions |= {"lower_symmetry", "maximal_subgroups"}
        if number < len(steps):
            lines.append(f"# {steps[number]}")
        lines += [
            f"step = maximal_subgroups(topology)[{step}]",
            "topology = lower_symmetry(topology, step)",
        ]
    if functions:
        names = ", ".join(sorted(functions))
        imports.append(f"from pormake.subgroups import {names}")
    return imports, lines


def _build(blocks: str, by_slot: list[str], selection: Selection) -> list[str]:
    """Return the lines that build a structure of ordinary blocks."""
    options = [
        f"{name}={value}" for name, value in selection.builder_options().items()
    ]
    lines = []
    if by_slot:
        lines += [
            "builder = pm.Builder()",
            f"bbs = builder.make_bbs_by_type({blocks})",
            *by_slot,
        ]
        call, blocks = "builder.build(", "topology, bbs"
    else:
        call = "pm.Builder().build_by_type("
    if selection.turns:
        lines += [
            "permutations = {",
            *(
                f"    {i}: {list(selection.turns[i])},"
                for i in sorted(selection.turns)
            ),
            "}",
        ]
        options.insert(0, "permutations=permutations")
    if not options:
        return [*lines, f"framework = {call}{blocks})"]
    return [
        *lines,
        f"framework = {call}",
        *(f"    {argument}," for argument in [*blocks.split(", "), *options]),
        ")",
    ]


def _build_periodic(
    blocks: str, by_slot: list[str], mirror: str, arrangement: int
) -> list[str]:
    """Return the lines that build a structure of rods or sheets."""
    choice = MIRROR[mirror]
    option = "" if choice is None else f", mirror={choice}"
    if not by_slot and arrangement == 1:
        return [
            "framework = pm.PeriodicBuilder().build_by_type(",
            f"    {blocks}{option}",
            ")",
        ]
    lines = [f"bbs = pm.Builder().make_bbs_by_type({blocks})", *by_slot]
    call = f"(topology, bbs{option})"
    if arrangement == 1:
        return [*lines, f"framework = pm.PeriodicBuilder().build{call}"]
    return [
        *lines,
        f"frameworks = pm.PeriodicBuilder().build_all{call}",
        f"framework = frameworks[{arrangement - 1}]  "
        f"# arrangement {arrangement} of those that fit",
    ]


def _wrap(numbers: list[int], indent: int) -> str:
    """Write a list of numbers over as many lines as it takes."""
    text = pprint.pformat(numbers, width=78 - indent, compact=True)
    return text.replace("\n", "\n" + " " * indent)


def _quote(text: str) -> str:
    """Write a string literal that Python reads back unchanged."""
    # Printable text reads the same as JSON and as Python, with the double
    # quotes that the documentation uses.
    if text.isprintable():
        return json.dumps(text, ensure_ascii=False)
    return repr(text)
