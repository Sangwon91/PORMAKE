"""Take a crystal apart with :func:`pormake.decompose` for the web page.

The tasks run in a process with limits, one after the other: nothing is kept
between them, because the first answer takes a second or less. What cannot be
done is returned, not raised, with a sentence for the visitor.
"""

import base64
import io
import tempfile
import zipfile
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import numpy as np

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block
from ..decomposer import (
    Ambiguous,
    Convention,
    DecompositionError,
    Hydrogen,
    Solvent,
    StartingNet,
    decompose,
)
from ..platform.cif import Bond
from .blocks import short_name
from .builds import describe_alone
from .catalog import block_files, block_structure, describe_block, net_cgd
from .changes import Changes, change, write_caps, write_changes
from .crystals import crystal_cif
from .messages import Facts, SelectionError, allow_more, collect_warnings
from .nets import MAX_SHEETS, format_edge_type
from .python_code import quote, write_load

if TYPE_CHECKING:
    from ..decomposer import Decomposition

#: Values of the options of :func:`pormake.decompose`, the default first.
CONVENTIONS: tuple[Convention, ...] = get_args(Convention.__value__)
SOLVENTS: tuple[Solvent, ...] = get_args(Solvent.__value__)
HYDROGENS: tuple[Hydrogen, ...] = get_args(Hydrogen.__value__)
AMBIGUOUS: tuple[Ambiguous, ...] = get_args(Ambiguous.__value__)
#: How long the crystal is built again and compared, and the longest time that
#: a visitor may ask for.
SECONDS = 20
MAX_SECONDS = 200
#: Different units that are described.
MAX_UNITS = 60
#: A net with more nodes would fill the page with types of nodes.
_MAX_OWN_NODES = 60


@dataclass(frozen=True)
class Options:
    """What a visitor may choose about :func:`pormake.decompose`.

    The attributes are its arguments.
    """

    convention: Convention = "blocks"
    solvent: Solvent = "keep"
    hydrogen: Hydrogen = "report"
    hydrogen_bonds: bool = False
    ambiguous: Ambiguous = "raise"

    def call(self, filename: str) -> str:
        """Write the call with the options that are not the usual ones."""
        usual = asdict(Options())
        changed = [
            f"{name}={quote(value) if isinstance(value, str) else value}"
            for name, value in asdict(self).items()
            if value != usual[name]
        ]
        return f"pm.decompose({', '.join([quote(filename), *changed])})"


def take_apart(
    filename: str,
    text: str,
    options: Options,
    max_atoms: int,
    seconds: float,
    most_seconds: float,
) -> Iterator[Facts]:
    """Yield the parts of a crystal, then the proof, and then the rest.

    Parameters
    ----------
    filename : str
        Name of the file on the computer of the visitor.
    text : str
        Its content.
    options : Options
        How to take it apart.
    max_atoms : int
        Size of the largest crystal.
    seconds : float
        About the longest time to build it again and to compare it.
    most_seconds : float
        How many a visitor may ask for.
    """
    try:
        parts = read_parts(filename, text, options, max_atoms)
    except SelectionError as error:
        yield {"error": str(error), "choices": error.choices}
        return
    yield _describe(parts)
    yield {"proof": _prove(parts, seconds, most_seconds)}
    yield {"nets": _list_nets(parts), "files": _pack(parts)}


def rebuild(
    filename: str,
    text: str,
    options: Options,
    max_atoms: int,
    blocks: dict[str, Block],
    net: StartingNet,
    framework: int | None,
    changes: Changes,
    caps: tuple[str | BuildingBlock, str | BuildingBlock | None],
) -> Facts:
    """Build a crystal with other blocks in the place of some units.

    Parameters
    ----------
    filename, text, options, max_atoms
        See :func:`take_apart`.
    blocks : dict of str to Block
        New blocks by the names of the units.
    net : {"ideal", "crystal"}
        See :meth:`pormake.decomposer.Design.build`.
    framework : int or None
        Which of several separate frameworks to build, counted from 0.
    changes : Changes
        How large its cell is to be, and what is left out.
    caps : tuple
        What ends get in place of a missing block, and those of metal atoms.
    """
    from ..decomposer import DecompositionError

    try:
        parts = read_parts(filename, text, options, max_atoms)
        check_framework(parts, framework)
        with collect_warnings() as warnings:
            design = parts.replace(blocks)
            check_size(
                parts,
                find_framework(net, framework),
                blocks,
                max_atoms,
                changes.n_cells,
            )
            built = design.build(net=net, framework=framework)
            built, notes = change(built, changes, *caps)
    except SelectionError as error:
        return {"error": str(error), "choices": error.choices}
    except DecompositionError as error:
        other = {"ideal": "crystal", "crystal": "ideal"}[net]
        return {
            "error": f"This cannot be built: {_sentence(str(error))}",
            "choices": {"net": other},
        }
    except (KeyError, ValueError) as error:
        return {"error": _sentence(str(error.args[0])), "choices": {}}
    names = [block.name for block in blocks.values()]
    title = _title(filename, [*names, *changes.describe()])
    return describe_alone(built, title, [*dict.fromkeys(warnings), *notes])


def decomposition_code(
    filename: str,
    options: Options,
    blocks: dict[str, str],
    net: StartingNet,
    framework: int | None,
    changes: Changes,
    database: str,
) -> str:
    """Write the script that does the same as the page.

    Parameters
    ----------
    filename, options, net, framework, changes
        See :func:`rebuild`. Without any changes and new blocks, nothing is built.
    blocks : dict of str to str
        References to the new blocks by the names of the units.
    database : str
        The call that makes the database.
    """
    lines = [
        "import pormake as pm",
        "",
        f"parts = {options.call(filename)}",
        "print(parts.verify())",
        "print(parts.summary())",
        "# The blocks, the net and the summary go into this folder.",
        f"parts.write({quote(f'{Path(filename).stem}-parts')})",
    ]
    if not (blocks or changes):
        return "\n".join(lines) + "\n"
    calls = {name: write_load(each) for name, each in blocks.items()}
    caps = write_caps(changes)
    loads = [*calls.values(), *caps.values()]
    if any(call.startswith("database.") for call in loads):
        lines += ["", f"database = {database}"]
    names = [*map(short_name, blocks.values()), *changes.describe()]
    title = _title(filename, names)
    arguments = [f"net={quote(net)}"]
    # What is built without a word needs none.
    if find_framework(net, framework) != find_framework(net, None):
        arguments.append(f"framework={framework}")
    lines.append("")
    if blocks:
        lines += [
            "# Exchange units of the crystal for other blocks.",
            "design = parts.replace(",
            "    {",
            *(f"        {quote(n)}: {call}," for n, call in calls.items()),
            "    }",
            ")",
        ]
    lines.append(
        f"framework = {'design' if blocks else 'parts'}.build("
        f"{', '.join(arguments)})"
    )
    lines += [f"{name} = {call}" for name, call in caps.items()]
    lines += write_changes(changes, caps)
    lines.append(f"framework.write_cif({quote(f'{title}.cif')})")
    return "\n".join(lines) + "\n"


def find_framework(net: StartingNet, framework: int | None) -> int | None:
    """Return which framework is built, ``None`` for all.

    On the regular net it is always one, the first unless another one is named.
    """
    match net:
        case "ideal":
            return framework or 0
        case "crystal":
            return framework


def _title(filename: str, blocks: Iterable[str]) -> str:
    """Name a structure after the crystal and what is new in it."""
    # Some systems have no files with names that are much longer.
    return "-".join([Path(filename).stem, *blocks])[:100]


def read_parts(
    filename: str, text: str, options: Options, max_atoms: int
) -> "Decomposition":
    """Take the crystal in a file apart.

    Raises
    ------
    pormake.web.messages.SelectionError
        If there is no answer, with the reason.
    """
    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        # The name of the file comes from outside, so it names no path.
        path = Path(directory) / "crystal.cif"
        path.write_text(text, encoding="utf-8", newline="\n")
        try:
            parts: Decomposition = decompose(
                path, name=Path(filename).stem, **asdict(options)
            )
        except DecompositionError as error:
            raise SelectionError(
                _sentence(
                    error.reason.replace(path.name, filename),
                    Path(filename).stem,
                ),
                dict(error.options),
            ) from error
    n_atoms = len(parts.crystal.atoms)
    if n_atoms > max_atoms:
        raise SelectionError(
            f"{filename} has {n_atoms} atoms per cell. The web page takes at "
            f"most {max_atoms}." + allow_more("--max-atoms")
        )
    return parts


def _sentence(text: str, name: str = "") -> str:
    """Return a text with a full stop, and a capital letter unless it starts
    with the name of the crystal."""
    if not (name and text.startswith(name)):
        text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."


# --- What the crystal consists of --------------------------------------------


def _describe(parts: "Decomposition") -> Facts:
    """Return the parts of a crystal, and what the 3D view needs of them."""
    told = parts.as_dict()
    shown = parts.units[:MAX_UNITS]
    blocks = [
        describe_block(unit.block)
        | block_structure(unit.block)
        | entry
        | {
            "text": block_files(unit.block)["xyz"],
            "has_several_bonds": unit.block.has_several_bonds,
        }
        for unit, entry in zip(shown, told["units"], strict=False)
    ]
    doubts = set(told["doubts"])
    return {
        "name": parts.name,
        "convention": parts.convention,
        "formula": parts.crystal.atoms.get_chemical_formula(),
        "n_atoms": len(parts.crystal.atoms),
        "units": blocks,
        "n_units": len(parts.units),
        "nets": [
            entry | {"text": framework.describe()}
            for entry, framework in zip(
                told["nets"], parts.frameworks, strict=True
            )
        ],
        "n_frameworks": parts.n_frameworks,
        "contents": told["contents"],
        "notes": told["notes"],
        "warnings": [w for w in told["warnings"] if w not in doubts],
        "doubts": told["doubts"],
        "structure": _color_by_unit(parts),
        "selection": _find_selection(parts),
    }


def _color_by_unit(parts: "Decomposition") -> Facts:
    """Return the crystal with the unit of every atom.

    Frameworks with rods or sheets are described in a cell of their own, which
    may hold nothing else. ``owners`` numbers the units, and whatever is not
    bonded to them, one by one; ``kinds`` has the place of each in the list of
    units, or ``None``.
    """
    crystal = parts.net.crystal
    numbers = {id(unit): k for k, unit in enumerate(parts.units)}
    owners = np.full(len(crystal.atoms), -1)
    kinds: list[int | None] = []
    for framework in parts.frameworks:
        for fragment, (unit, _) in zip(
            framework.network.part.fragments, framework.units, strict=True
        ):
            owners[list(fragment.atoms)] = len(kinds)
            kinds.append(numbers[id(unit)])
    for piece in crystal.graph.whole:
        atoms = list(piece.cells)
        if owners[atoms[0]] < 0:
            owners[atoms] = len(kinds)
            kinds.append(None)
    return {
        "cif": crystal_cif(crystal.atoms, _list_bonds(parts)),
        "owners": owners.tolist(),
        "kinds": kinds,
        "is_whole": len(crystal.atoms) == len(parts.crystal.atoms),
    }


def _list_bonds(parts: "Decomposition") -> list[Bond]:
    """Return the bonds between the units as a CIF file lists them."""
    crystal = parts.net.crystal
    positions, cell = crystal.atoms.positions, crystal.atoms.cell.array
    return [
        Bond(i, j, float(np.linalg.norm(vector)), image)
        for i, j, image in crystal.graph.bonds
        for vector in [positions[j] - positions[i] + np.array(image) @ cell]
    ]


def _list_nets(parts: "Decomposition") -> list[Facts]:
    """Return the net under every convention, or why there is none."""
    return [
        {
            "convention": convention,
            "text": net if isinstance(net, str) else net.describe(),
            "is_net": not isinstance(net, str),
        }
        for convention, net in parts.nets().items()
    ]


def _prove(
    parts: "Decomposition", seconds: float, most_seconds: float
) -> Facts:
    """Build the crystal again and tell how close that comes."""
    proof = parts.verify(seconds=seconds)
    conclusion, *checks = str(proof).splitlines()
    # What the checks of rods and sheets took from the crystal.
    starts = {
        check.explain(): check.start
        for of_framework in proof.checks
        for check in of_framework
        if check.start
    }
    return {
        "conclusion": conclusion,
        "checks": checks,
        "starts": [
            next((starts[each] for each in starts if text.endswith(each)), "")
            for text in checks
        ],
        "is_complete": proof.is_complete,
        "is_cut": proof.is_cut,
        "seconds": round(seconds),
        # Worth another search only if that may take clearly longer.
        "more_seconds": round(min(6 * seconds, most_seconds))
        if proof.is_cut and most_seconds > 1.5 * seconds
        else None,
    }


def _pack(parts: "Decomposition") -> str:
    """Return everything as a ZIP file, in the letters of base64."""
    data = io.BytesIO()
    with (
        tempfile.TemporaryDirectory(prefix="pormake-") as directory,
        zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive,
    ):
        for path in parts.write(directory):
            archive.write(path, path.name)
    return base64.b64encode(data.getvalue()).decode()


# --- The same on the page for one structure ----------------------------------


def _find_selection(parts: "Decomposition") -> Facts:
    """Return the net and the blocks as somebody would choose them.

    Blocks are given by their place in the list of units. If there is no such
    choice, ``problem`` says why.
    """
    from ..decomposer import DecompositionError

    if len(parts.units) > MAX_UNITS:
        return {"problem": "There are too many different units."}
    numbers = {id(unit): k for k, unit in enumerate(parts.units)}
    try:
        return _choose_known_net(parts, numbers)
    except (DecompositionError, SelectionError):
        # Without a name, or with different units on slots of one type.
        pass
    try:
        return _choose_own_net(parts, numbers)
    except (DecompositionError, SelectionError) as error:
        return {"problem": _sentence(str(error))}


def _choose_known_net(parts: "Decomposition", numbers: dict[int, int]) -> Facts:
    """Return the blocks by the types of a known net."""
    choice = parts.net.blocks_by_type
    n_sheets = choice.topology.n_nodes if parts.net.is_stack else 1
    if n_sheets > MAX_SHEETS:
        raise SelectionError(f"The stack has {n_sheets} different sheets.")
    return {
        "topology": parts.net.name,
        "sheets": n_sheets,
        "nodes": {
            str(t): numbers[id(unit)] for t, unit in choice.nodes.items()
        },
        "edges": {
            format_edge_type(t): numbers[id(unit)]
            for t, unit in choice.edges.items()
        },
    } | _name_replaced({unit.name for unit in choice.replaced})


def _choose_own_net(parts: "Decomposition", numbers: dict[int, int]) -> Facts:
    """Return the blocks on the net as it is in the crystal."""
    units, topology = parts.net.units_by_slot, parts.net.topology
    n = topology.n_nodes
    if n > _MAX_OWN_NODES:
        raise SelectionError(
            f"The net has no known name and {n} nodes per cell, which are too "
            "many to choose blocks one by one."
        )
    # Reading the file gives every node a type of its own.
    types = []
    for e in topology.edge_indices.tolist():
        first, second = sorted(topology.get_edge_ends(e)[:2])
        types.append(format_edge_type((first, second)))
    # By their place in the list of units, or None without a linker.
    linkers = [
        None if unit is None else numbers[id(unit)] for unit in units[n:]
    ]
    found: defaultdict[str, Counter[int | None]] = defaultdict(Counter)
    for name, linker in zip(types, linkers, strict=True):
        found[name][linker] += 1
    edges = {
        name: min(
            (k for k in each if k is not None),
            key=lambda k: (-each[k], parts.units[k].name),
        )
        for name, each in found.items()
        if set(each) != {None}
    }
    # Edges between the same two nodes may hold linkers that differ by more.
    mixed = {
        name
        for name, each in found.items()
        if len({None if k is None else parts.units[k].family for k in each}) > 1
    }
    slots = {
        str(n + k): linker
        for k, (name, linker) in enumerate(zip(types, linkers, strict=True))
        if name in mixed
    }
    name = "".join(c if c.isalnum() else "-" for c in topology.name)
    return {
        "topology": f"{name[:60]}.cgd",
        "net_text": net_cgd(topology),
        "slots": slots,
        "nodes": {
            str(v): numbers[id(unit)] for v, unit in enumerate(units[:n])
        },
        "edges": edges,
    } | _name_replaced(
        {
            parts.units[linker].name
            for name, linker in zip(types, linkers, strict=True)
            if linker is not None
            and name not in mixed
            and linker != edges[name]
        }
    )


def _name_replaced(names: Collection[str]) -> Facts:
    """Return a note about units, by name, whose shape is not on the net."""
    if not names:
        return {}
    return {
        "note": "Units that differ only in their shape are replaced by the "
        f"most frequent one: {', '.join(sorted(names))}."
    }


def check_framework(parts: "Decomposition", framework: int | None) -> None:
    """Refuse a framework that the crystal does not have."""
    if framework is not None and framework >= len(parts.frameworks):
        raise SelectionError(
            f"The crystal has {len(parts.frameworks)} separate frameworks."
        )


def check_size(
    parts: "Decomposition",
    framework: int | None,
    blocks: dict[str, Block],
    max_atoms: int,
    n_cells: int,
) -> None:
    """Refuse a structure that would keep the server busy for too long."""
    chosen = parts.frameworks
    if framework is not None:
        chosen = [chosen[framework]]
    n_atoms = n_cells * sum(
        np.count_nonzero(blocks.get(unit.name, unit.block).atoms.numbers)
        for one in chosen
        for unit, _ in one.units
    )
    if n_atoms > max_atoms:
        raise SelectionError(
            f"This structure would have about {n_atoms} atoms. The web page "
            f"builds at most {max_atoms}." + allow_more("--max-atoms")
        )
