"""Write a selection as a script for the Python API."""

import json
import pprint
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace

from ..blocks.periodic_index import periodic_block_names
from ..database import Database
from ..nets.topology import Topology
from .blocks import is_endless, is_file, split_reference
from .combinations import GROUPS, Combinations
from .defects import USUAL_CAP, Missing, edges_beside, strand_edges
from .nets import P1, STACK, EdgeType, Net, node_coordination
from .selection import Selection, edge_order


def python_code(
    selection: Selection,
    topology: Topology,
    *,
    missing: Missing | None = None,
    endless_files: Collection[str] = (),
    arrangement: int = 1,
    steps: Sequence[str] = (),
    database: str = "pm.Database()",
) -> str:
    """Write a script that builds the selection with the Python API.

    Node types that have no block yet are marked for the reader to fill in.

    Parameters
    ----------
    selection : Selection
        What to build, finished or not.
    topology : Topology
        The net that ``selection.net`` stands for.
    missing : Missing, optional
        The slots that lose their block, if any do.
    endless_files : collection of str, optional
        The files that hold a rod or sheet. Of bundled blocks this is known.
    arrangement : int, optional
        Which arrangement of rods or sheets to write, counted from 1.
    steps : sequence of str, optional
        What each step down in symmetry leads to, for comments.
    database : str, optional
        The call that makes the database, see :func:`write_database`.
    """
    endless = selection.find_endless(topology, endless_files)

    def load(reference: str | None) -> str:
        return write_load(reference, endless_files) if reference else "None"

    imports, lines = _write_net(selection.net, steps)
    lines += ["", "node_bbs = {"]
    for node_type in node_coordination(topology):
        if node_type in selection.nodes:
            call = load(selection.nodes[node_type])
            lines.append(f"    {node_type}: {call},")
        else:
            lines.append(f"    {node_type}: None,  # choose a building block")
    lines.append("}")
    blocks = "topology, node_bbs"
    edges: dict[EdgeType | int, str | None] = {**selection.edges}
    if not (endless or selection.slots or missing):
        edges.update(_name_joined_nodes(selection, topology))
    if edges:
        lines.append("edge_bbs = {")
        for t in sorted(edges, key=edge_order):
            lines.append(f"    {t}: {load(edges[t])},")
        lines.append("}")
        blocks += ", edge_bbs"

    by_slot = _write_blocks_by_slot(selection.slots, load)

    if missing:
        by_slot += _write_cap(selection)
        by_slot += _write_missing(selection, topology, missing, endless)
        turns = selection.turns_without(missing.slots)
        selection = replace(selection, turns=turns)

    lines.append("")
    if endless:
        lines += _build_periodic(blocks, by_slot, selection, arrangement)
    else:
        lines += _build(blocks, by_slot, selection)
    if selection.packing:
        lines.append(f"framework = {selection.packing.call()}")
    file_name = selection.title(arrangement) + ".cif"
    lines.append(f"framework.write_cif({quote(file_name)})")
    return _script(imports, lines, database)


def python_code_of_all(
    combinations: Combinations,
    topology: Topology,
    *,
    missing: Missing | None = None,
    endless_files: Collection[str] = (),
    steps: Sequence[str] = (),
    database: str = "pm.Database()",
) -> str:
    """Write a script that builds every combination.

    Parameters
    ----------
    combinations : Combinations
        What to build.
    topology, missing, endless_files, steps, database
        As for :func:`python_code`.
    """
    selection = combinations.selection
    endless = combinations.first.find_endless(topology, endless_files)
    imports, lines = _write_net(selection.net, steps)
    labels = combinations.labels
    lines += ["", "blocks = {"]
    for reference, label in labels.items():
        call = write_load(reference, endless_files) if reference else "None"
        lines.append(f"    {quote(label)}: {call},")
    lines.append("}")
    lines += _write_choices(combinations)

    lines += ["", "builder = pm.Builder()"]
    if endless:
        lines.append("periodic_builder = pm.PeriodicBuilder()")
    if missing:
        lines += _write_cap(selection)
        turns = selection.turns_without(missing.slots)
        selection = replace(selection, turns=turns)
    if selection.turns:
        lines += _write_turns(selection)
    choices = "*nodes.values(), *edges.values()" + (
        ", *slots.values()" if combinations.slots else ""
    )
    if combinations.is_numbered:
        lines += [
            f"combinations = itertools.product({choices})",
            "for number, names in enumerate(combinations, 1):",
            f'    title = f"{combinations.prefix}_{{number}}"',
        ]
    else:
        lines += [
            f"for names in itertools.product({choices}):",
            f'    title = "_".join(["{combinations.prefix}", *names])',
        ]
    lines += [
        "    chosen = [blocks[name] for name in names]",
        "    node_bbs = dict(zip(nodes, chosen))",
        "    edge_bbs = dict(zip(edges, chosen[len(nodes) :]))",
        *(
            f"    {group[:-1]}_bbs[{key}] = node_bbs[{t}]"
            for (group, key), t in combinations.follows.items()
        ),
        "    try:",
        "        bbs = builder.make_bbs_by_type(topology, node_bbs, edge_bbs)",
    ]
    if combinations.slots:
        lines += [
            "        rest = chosen[len(nodes) + len(edges) :]",
            "        for i, block in zip(slots, rest):",
            "            bbs[i] = block and block.copy()",
        ]
    if missing:
        taking_out = _write_missing(selection, topology, missing, endless)
        lines += [f"        {line}" for line in taking_out]
    options = selection.builder_options()
    if endless:
        options = {k: v for k, v in options.items() if k == "mirror"}
    arguments = [f"{name}={value}" for name, value in options.items()]
    if selection.turns:
        arguments.insert(0, "permutations=permutations")
    builder = "periodic_builder" if endless else "builder"
    call = f"framework = {builder}.build("
    if arguments:
        lines.append(f"        {call}")
        lines += [f"            {each}," for each in ["topology", "bbs"]]
        lines += [f"            {each}," for each in arguments]
        lines.append("        )")
    else:
        lines.append(f"        {call}topology, bbs)")
    if selection.packing:
        lines.append(f"        framework = {selection.packing.call()}")
    lines += [
        "    except Exception as error:",
        '        print(f"{title} failed: {error}")',
        "        continue",
        '    framework.write_cif(f"{title}.cif")',
        '    print(title, framework.info["max_rmsd"])',
    ]
    return _script(["import itertools", *imports], lines, database)


def _write_blocks_by_slot(
    slots: Mapping[int, str], load: Callable[[str], str]
) -> list[str]:
    """Write the lines that give single slots a block.

    ``slots`` maps them to the references of their blocks, and ``load`` writes the
    call that loads one.
    """
    # Every slot needs a block of its own, so the loops load them anew.
    slots_of: defaultdict[str, list[int]] = defaultdict(list)
    for i in sorted(slots):
        slots_of[slots[i]].append(i)
    lines = []
    for reference, found in slots_of.items():
        call = load(reference)
        if len(found) == 1:
            lines.append(f"bbs[{found[0]}] = {call}")
        else:
            lines += [
                f"for i in {wrap(found, indent=len('for i in '))}:",
                f"    bbs[i] = {call}",
            ]
    return lines


def _write_choices(combinations: Combinations) -> list[str]:
    """Write which blocks every node type, edge type and slot may have."""
    labels, lines = combinations.labels, []
    # Most scripts do without slots, so an empty dictionary would only confuse.
    groups = [g for g in GROUPS if g != "slots" or combinations.slots]
    for group in groups:
        choices = getattr(combinations, group)
        lines.append(f"{group} = {{")
        for place, key in combinations.places:
            if place == group:
                found = [labels[reference] for reference in choices[key]]
                start = f"    {key}: "
                # Labels are plain, so no quotes can be inside of them.
                text = wrap(found, len(start)).replace("'", '"')
                lines.append(f"{start}{text},")
        lines.append("}")
    return lines


def write_database(database: Database) -> str:
    """Write the call that makes a database with the same directories."""
    usual = Database()
    arguments = [
        f"{name}={quote(str(getattr(database, name)))}"
        for name in ("topo_dir", "bb_dir")
        if getattr(database, name) != getattr(usual, name)
    ]
    return f"pm.Database({', '.join(arguments)})"


def _script(imports: list[str], lines: list[str], database: str) -> str:
    """Join the parts of a script; add what nearly all of them need."""
    if any("database." in line for line in lines):
        lines = [f"database = {database}", *lines]
    of_python = [line for line in imports if line.startswith("import ")]
    head = [*of_python, "", "import pormake as pm"]
    head += [line for line in imports if line not in of_python]
    return "\n".join([*head, "", *lines]).lstrip() + "\n"


def write_load(reference: str, endless_files: Collection[str] = ()) -> str:
    """Write the call that loads a block; some files hold a rod or sheet."""
    name, mirrored = split_reference(reference)
    if is_file(name):
        endless = is_endless(name, endless_files)
        file_class = "PeriodicBlock" if endless else "BuildingBlock"
        call = f"pm.{file_class}({quote(name)})"
    elif name in periodic_block_names():
        call = f"pm.load_periodic_block({quote(name)})"
    else:
        call = f"database.get_building_block({quote(name)})"
    return call + ".make_chiral_building_block()" * mirrored


def _write_turns(selection: Selection) -> list[str]:
    """Return the lines that define the fixed turns."""
    return [
        "permutations = {",
        *(
            f"    {i}: {list(selection.turns[i])},"
            for i in sorted(selection.turns)
        ),
        "}",
    ]


def _write_cap(selection: Selection) -> list[str]:
    """Return the lines that load the caps, if these are blocks."""
    caps = {
        "cap": selection.defects.cap_block,
        "metal_cap": selection.defects.metal_cap_block,
    }
    return [f"{name} = {write_load(ref)}" for name, ref in caps.items() if ref]


def _write_missing(
    selection: Selection,
    topology: Topology,
    missing: Missing,
    endless: Collection[int],
) -> list[str]:
    """Return the lines that take linkers and nodes out of ``bbs``.

    ``endless`` are the slots that hold a part of a rod or sheet.
    """
    defects = selection.defects
    cap = "" if defects.cap == USUAL_CAP else f", {quote(defects.cap)}"
    if defects.cap_block:
        cap = ", cap"
    if defects.metal_cap:
        own = (
            "metal_cap" if defects.metal_cap_block else quote(defects.metal_cap)
        )
        cap += f", metal_cap={own}"

    def remove(function: str, slots: list[int]) -> str:
        call = f"bbs = {function}(topology, bbs, "
        return f"{call}{wrap(slots, len(call) + len(cap))}{cap})"

    lines: list[str] = []
    if missing.linkers:
        lines.append(remove("pm.remove_linkers", missing.linkers))
    if missing.nodes:
        lines.append(remove("pm.remove_nodes", missing.nodes))
    if defects.drawn_nodes:
        # These nodes are not among those that are gone already.
        lines += [
            *_write_amounts(defects.drawn_nodes, sorted(defects.drawn_nodes)),
            f"drawn = pm.draw_nodes(topology, bbs, amounts, seed={defects.seed})",
            f"bbs = pm.remove_nodes(topology, bbs, drawn{cap})",
        ]
    if amounts := defects.drawn_linkers:
        # Those that go anyway are not drawn, nor are empty edges and rods.
        beside = edges_beside(topology, missing.nodes)
        on_strands = strand_edges(topology, endless)
        gone = sorted({*missing.linkers, *beside, *on_strands})
        if gone:
            lines.append(f"without = {wrap(gone, 10)}")
        lines.append(
            f"without {'+=' if gone else '='} "
            "[i for i in topology.edge_indices if bbs[i] is None]"
        )
        if defects.drawn_nodes:
            lines += [
                "for i in drawn:",
                "    without += [n.index for n in topology.neighbor_list[i]]",
            ]
        lines += [
            *_write_amounts(amounts, sorted(amounts, key=edge_order)),
            "linkers = pm.draw_linkers(",
            f"    topology, amounts, seed={defects.seed}, without=without",
            ")",
            f"bbs = pm.remove_linkers(topology, bbs, linkers{cap})",
        ]
    return "\n".join(lines).split("\n")


def _write_amounts[Type](
    amounts: Mapping[Type, str], order: Sequence[Type]
) -> list[str]:
    """Return the lines that say how many linkers or nodes to draw."""
    values = {t: amounts[t] for t in order}
    return [
        "amounts = {",
        *(
            f"    {t}: {quote(amount) if '%' in amount else amount},"
            for t, amount in values.items()
        ),
        "}",
    ]


def _write_net(net: Net, steps: Sequence[str]) -> tuple[list[str], list[str]]:
    """Return the imports and the lines that make the net."""
    imports = []
    copies = "" if net.copies is None else f", copies={net.copies}"
    if net.name == STACK:
        call = "pm.stack()" if net.sheets == 1 else f"pm.stack({net.sheets})"
    elif not net.is_file:
        call = f"database.get_topology({quote(net.name)}{copies})"
    elif net.entry is None:
        call = f"pm.Topology({quote(net.name)}{copies})"
    else:
        imports.append("from pormake.nets.cgd import read_cgd_nets")
        call = (
            f"pm.Topology.from_net(\n    "
            f"read_cgd_nets({quote(net.name)})[{net.entry}]{copies}\n)"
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
        imports.append(f"from pormake.nets.subgroups import {names}")
    return imports, lines


def _name_joined_nodes(
    selection: Selection, topology: Topology
) -> dict[EdgeType | int, None]:
    """Return the types of edges that join equal nodes without a linker.

    ``Builder.build_by_type`` warns of them unless they are given.
    """
    pairs = topology.edge_types.tolist()
    return {
        (pairs[i][0], pairs[i][1]): None
        for i in sorted(selection.empty_edges(topology))
        if pairs[i][0] == pairs[i][1]
        and int(topology.node_types[i]) not in selection.edges
    }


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
        lines += _write_turns(selection)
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
    blocks: str, by_slot: list[str], selection: Selection, arrangement: int
) -> list[str]:
    """Return the lines that build a structure of rods or sheets."""
    options = "".join(
        f", {name}={value}" for name, value in selection.rods_options().items()
    )
    if not by_slot and arrangement == 1:
        return [
            "framework = pm.PeriodicBuilder().build_by_type(",
            f"    {blocks}{options}",
            ")",
        ]
    lines = [f"bbs = pm.Builder().make_bbs_by_type({blocks})", *by_slot]
    call = f"(topology, bbs{options})"
    if arrangement == 1:
        return [*lines, f"framework = pm.PeriodicBuilder().build{call}"]
    return [
        *lines,
        f"frameworks = pm.PeriodicBuilder().build_all{call}",
        f"framework = frameworks[{arrangement - 1}]  "
        f"# arrangement {arrangement} of those that fit",
    ]


def wrap(items: Sequence[object], indent: int) -> str:
    """Write a list over as many lines as it takes."""
    text = pprint.pformat(items, width=78 - indent, compact=True)
    return text.replace("\n", "\n" + " " * indent)


def quote(text: str) -> str:
    """Write a string literal that Python reads back unchanged."""
    # Printable text reads the same as JSON and as Python, with the double
    # quotes that the documentation uses.
    if text.isprintable():
        return json.dumps(text, ensure_ascii=False)
    return repr(text)
