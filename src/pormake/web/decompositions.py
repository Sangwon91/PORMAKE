"""Take a crystal apart with :func:`pormake.decompose` for the web page.

The tasks run in a process with limits, one after the other: nothing is kept
between them, because the first answer takes a second or less. What cannot be
done is returned, not raised, with a sentence for the visitor.
"""

import base64
import io
import re
import tempfile
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..cif import Bond
from .blocks import Block, short_name
from .builds import describe_alone
from .catalog import block_files, block_structure, describe_block, net_cgd
from .crystals import crystal_cif
from .messages import SelectionError, allow_more, collect_warnings
from .nets import format_edge_type
from .python_code import quote, write_load

#: Values of the options of :func:`pormake.decompose`, the default first.
CHOICES = {
    "convention": ("blocks", "single-node", "all-node", "ligand"),
    "solvent": ("keep", "remove"),
    "hydrogen": ("report", "add"),
    "ambiguous": ("raise", "accept"),
}
#: How long the crystal is built again and compared, and the longest time that
#: a visitor may ask for.
SECONDS = 20
MAX_SECONDS = 200
#: Different units that are described.
MAX_UNITS = 60
#: A net with more nodes would fill the page with types of nodes.
_MAX_OWN_NODES = 60
#: What an error of the decomposer may ask for, and the option that does it.
_WAYS_OUT = {
    r"Pass ambiguous='accept'[^.]*\.": {"ambiguous": "accept"},
    r"Pass hydrogen_bonds=True[^.]*\.": {"hydrogen_bonds": True},
}


@dataclass(frozen=True)
class Options:
    """What a visitor may choose about :func:`pormake.decompose`.

    The attributes are its arguments.
    """

    convention: str = "blocks"
    solvent: str = "keep"
    hydrogen: str = "report"
    hydrogen_bonds: bool = False
    ambiguous: str = "raise"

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
) -> Iterator[dict]:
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
        parts = _decompose(filename, text, options, max_atoms)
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
    net: str,
    framework: int,
) -> dict:
    """Build a crystal with other blocks in the place of some units.

    Parameters
    ----------
    filename, text, options, max_atoms
        See :func:`take_apart`.
    blocks : dict of str to Block
        New blocks by the names of the units.
    net : {"ideal", "crystal"}
        See :meth:`pormake.decomposer.Design.build`.
    framework : int
        Which of several separate frameworks to build, counted from 0.
    """
    from ..decomposer import DecompositionError

    try:
        parts = _decompose(filename, text, options, max_atoms)
        if framework >= len(parts.frameworks):
            raise SelectionError(
                f"The crystal has {len(parts.frameworks)} separate frameworks."
            )
        with collect_warnings() as warnings:
            design = parts.replace(blocks)
            _check_size(parts.frameworks[framework], blocks, max_atoms)
            built = design.build(net=net, framework=framework)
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
    result = describe_alone(built, _title(filename, names))
    told = {
        warning
        for each in [result, *result.get("arrangements", [])]
        for warning in each["warnings"]
    }
    result["warnings"] += [w for w in dict.fromkeys(warnings) if w not in told]
    return result


def decomposition_code(
    filename: str,
    options: Options,
    blocks: dict[str, str],
    net: str,
    framework: int,
    database: str,
) -> str:
    """Write the script that does the same as the page.

    Parameters
    ----------
    filename, options, net, framework
        See :func:`rebuild`.
    blocks : dict of str to str
        References to the new blocks by the names of the units. Without any,
        nothing is built.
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
    if not blocks:
        return "\n".join(lines) + "\n"
    calls = {name: write_load(each) for name, each in blocks.items()}
    if any(call.startswith("database.") for call in calls.values()):
        lines += ["", f"database = {database}"]
    title = _title(filename, map(short_name, blocks.values()))
    arguments = [f"net={quote(net)}"]
    if framework:
        arguments.append(f"framework={framework}")
    return "\n".join(
        [
            *lines,
            "",
            "# Exchange units of the crystal for other blocks.",
            "design = parts.replace(",
            "    {",
            *(f"        {quote(n)}: {call}," for n, call in calls.items()),
            "    }",
            ")",
            f"framework = design.build({', '.join(arguments)})",
            f"framework.write_cif({quote(f'{title}.cif')})",
            "",
        ]
    )


def _title(filename: str, blocks: Iterable[str]) -> str:
    """Name a structure after the crystal and what is new in it."""
    # Some systems have no files with names that are much longer.
    return "-".join([Path(filename).stem, *blocks])[:100]


def _decompose(filename, text, options, max_atoms):
    """Take the crystal in a file apart.

    Raises
    ------
    pormake.web.messages.SelectionError
        If there is no answer, with the reason.
    """
    # Reading needs spglib, which other users of this package do without.
    from ..decomposer import DecompositionError, decompose

    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        # The name of the file comes from outside, so it names no path.
        path = Path(directory) / "crystal.cif"
        path.write_text(text, encoding="utf-8")
        try:
            parts = decompose(path, name=Path(filename).stem, **asdict(options))
        except DecompositionError as error:
            text, choices = _find_ways_out(str(error))
            raise SelectionError(
                _sentence(
                    text.replace(path.name, filename), Path(filename).stem
                ),
                choices,
            ) from error
    n_atoms = len(parts.crystal.atoms)
    if n_atoms > max_atoms:
        raise SelectionError(
            f"{filename} has {n_atoms} atoms per cell. The web page takes at "
            f"most {max_atoms}." + allow_more("--max-atoms")
        )
    return parts


def _find_ways_out(text: str) -> tuple[str, dict]:
    """Take advice for Python out of an error; return it as options."""
    choices = {}
    for advice, option in _WAYS_OUT.items():
        text, n = re.subn(advice, "", text)
        if n:
            choices |= option
    return " ".join(text.split()), choices


def _sentence(text: str, name: str = "") -> str:
    """Return a text with a full stop, and a capital letter unless it starts
    with the name of the crystal."""
    if not (name and text.startswith(name)):
        text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."


# --- What the crystal consists of --------------------------------------------


def _describe(parts) -> dict:
    """Return the parts of a crystal, and what the 3D view needs of them."""
    told = parts.as_dict()
    shown = parts.units[:MAX_UNITS]
    blocks = [
        describe_block(unit.block)
        | block_structure(unit.block)
        | entry
        | {"text": block_files(unit.block)["xyz"]}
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


def _color_by_unit(parts) -> dict:
    """Return the crystal with the unit of every atom.

    Frameworks with rods or sheets are described in a cell of their own, which
    may hold nothing else. ``owners`` numbers the units, and whatever is not
    bonded to them, one by one; ``kinds`` has the place of each in the list of
    units, or ``None``.
    """
    crystal = parts.net.crystal
    numbers = {id(unit): k for k, unit in enumerate(parts.units)}
    owners = np.full(len(crystal.atoms), -1)
    kinds = []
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
        "cif": crystal_cif(crystal.atoms, _list_bonds(crystal)),
        "owners": owners.tolist(),
        "kinds": kinds,
        "is_whole": len(crystal.atoms) == len(parts.crystal.atoms),
    }


def _list_bonds(crystal) -> list[Bond]:
    """Return the bonds of a crystal as a CIF file lists them."""
    positions, cell = crystal.atoms.positions, crystal.atoms.cell.array
    return [
        Bond(i, j, float(np.linalg.norm(vector)), image)
        for i, j, image in crystal.graph.bonds
        for vector in [positions[j] - positions[i] + np.array(image) @ cell]
    ]


def _list_nets(parts) -> list[dict]:
    """Return the net under every convention, or why there is none."""
    return [
        {
            "convention": convention,
            "text": net if isinstance(net, str) else net.describe(),
            "is_net": not isinstance(net, str),
        }
        for convention, net in parts.nets().items()
    ]


def _prove(parts, seconds: float, most_seconds: float) -> dict:
    """Build the crystal again and tell how close that comes."""
    proof = parts.verify(seconds=seconds)
    conclusion, *checks = str(proof).splitlines()
    return {
        "conclusion": conclusion,
        "checks": checks,
        "is_complete": proof.is_complete,
        "is_cut": proof.is_cut,
        "seconds": round(seconds),
        # Worth another search only if that may take clearly longer.
        "more_seconds": round(min(6 * seconds, most_seconds))
        if proof.is_cut and most_seconds > 1.5 * seconds
        else None,
    }


def _pack(parts) -> str:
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


def _find_selection(parts) -> dict:
    """Return the net and the blocks as somebody would choose them.

    Blocks are given by their place in the list of units. If there is no such
    choice, ``problem`` says why.
    """
    if len(parts.units) > MAX_UNITS:
        return {"problem": "There are too many different units."}
    framework = parts.net
    try:
        placed = _Placed(framework, parts.units)
        if framework.name:
            topology = framework.database.get_topology(framework.name)
            lie = framework.identity.correspondences.get(framework.name)
            if lie and (chosen := placed.on(topology, lie)):
                return {"topology": framework.name} | chosen
        return placed.on_own_net()
    except (SelectionError, KeyError, ValueError) as error:
        return {"problem": _sentence(str(error.args[0]))}


class _Placed:
    """The units of a framework as blocks on the slots of a net.

    Raises
    ------
    pormake.web.messages.SelectionError
        If they are joined in a way that cannot be chosen on the page.
    """

    def __init__(self, framework, units):
        """Find out what is on every vertex and every edge."""
        self.framework = framework
        self.units = units
        self._numbers = {id(unit): k for k, unit in enumerate(units)}
        network = framework.network
        if framework.has_rods:
            from ..decomposer.rods import shrink

            net = shrink(network)
            bundles, ends = net.bundles, net.ends
        else:
            bundles = [[edge] for edge in network.edges]
            ends = [edge.ends for edge in network.edges]
        self.vertices = [self._number_of(f) for f in network.vertices]
        self.edges = [self._linker_of(bundle) for bundle in bundles]
        if framework.has_parallel_edges:
            raise SelectionError(
                "Several linkers join the same two units, and an edge of a "
                "net takes one."
            )
        degrees = Counter(v for pair in ends for v in pair)
        for v, k in enumerate(self.vertices):
            points = units[k].n_connection_points
            if not framework.has_rods and points != degrees[v]:
                raise SelectionError(
                    f"{units[k].name} has {points} connection points for "
                    f"{degrees[v]} neighbors, and an edge of a net takes one."
                )

    def _number_of(self, fragment):
        unit, _ = self.framework.units[fragment]
        return self._numbers[id(unit)]

    def _linker_of(self, bundle):
        """Return the linker on an edge, ``None`` if there is none."""
        if any(len(edge.steps) > 1 for edge in bundle):
            raise SelectionError(
                "Several linkers follow each other between two units, and an "
                "edge of a net takes one."
            )
        steps = [[s.fragment for s in edge.steps] for edge in bundle]
        linkers = {self._number_of(f) for each in steps for f in each}
        if len(linkers) > 1 or (linkers and not all(steps)):
            raise SelectionError(
                "Different linkers join the same two units, and an edge of a "
                "net takes one kind."
            )
        return linkers.pop() if linkers else None

    def on(self, topology, lie):
        """Return the blocks by the types of a known net.

        ``None`` if units of different kinds are on slots of one type.
        """
        nodes, edges = defaultdict(Counter), defaultdict(Counter)
        types = topology.node_types.tolist()
        lies = lie.by_vertex
        for v, slot in zip(lies.elements, lies.slots, strict=True):
            nodes[str(types[slot])][self.vertices[v]] += 1
        lies = lie.by_edge
        for e, slot in zip(lies.elements, lies.slots, strict=True):
            name = format_edge_type(topology.edge_types[slot].tolist())
            edges[name][self.edges[e]] += 1
        if not all(map(self._are_alike, [*nodes.values(), *edges.values()])):
            return None
        return self._choose(nodes, edges)

    def on_own_net(self):
        """Return the blocks on the net as it is in the crystal."""
        topology = self.framework.topology
        if topology.n_nodes > _MAX_OWN_NODES:
            raise SelectionError(
                f"The net has no known name and {topology.n_nodes} nodes per "
                "cell, which are too many to choose blocks one by one."
            )
        nodes = {str(v): Counter([k]) for v, k in enumerate(self.vertices)}
        # Reading the file gives every node a type of its own.
        types = [
            format_edge_type(sorted(topology.get_edge_ends(e)[:2]))
            for e in topology.edge_indices
        ]
        edges = defaultdict(Counter)
        for name, k in zip(types, self.edges, strict=True):
            edges[name][k] += 1
        slots = {
            str(topology.n_nodes + number): k
            for number, (name, k) in enumerate(
                zip(types, self.edges, strict=True)
            )
            if not self._are_alike(edges[name])
        }
        name = "".join(c if c.isalnum() else "-" for c in topology.name)
        chosen = self._choose(nodes, edges)
        return {
            "topology": f"{name[:60]}.cgd",
            "net_text": net_cgd(topology),
            "slots": slots,
        } | chosen

    def _are_alike(self, found):
        """Tell whether units differ by no more than their shape."""
        return (
            len({None if k is None else self.units[k].family for k in found})
            == 1
        )

    def _choose(self, nodes, edges):
        """Take the most frequent shape of the units on each type."""
        chosen = {
            "nodes": {
                t: found.most_common(1)[0][0] for t, found in nodes.items()
            },
            "edges": {
                t: found.most_common(1)[0][0]
                for t, found in edges.items()
                if set(found) != {None}
            },
        }
        given_up = sorted(
            {
                self.units[k].name
                for found in [*nodes.values(), *edges.values()]
                for k in found
                if k is not None
            }
            - {
                self.units[k].name
                for group in chosen.values()
                for k in group.values()
            }
        )
        if given_up:
            chosen["note"] = (
                "Units that differ only in their shape are replaced by the "
                f"most frequent one: {', '.join(given_up)}."
            )
        return chosen


def _check_size(framework, blocks: dict[str, Block], max_atoms: int) -> None:
    """Refuse a structure that would keep the server busy for too long."""
    n_atoms = sum(
        np.count_nonzero(blocks.get(unit.name, unit.block).atoms.numbers)
        for unit, _ in framework.units
    )
    if n_atoms > max_atoms:
        raise SelectionError(
            f"This structure would have about {n_atoms} atoms. The web page "
            f"builds at most {max_atoms}." + allow_more("--max-atoms")
        )
