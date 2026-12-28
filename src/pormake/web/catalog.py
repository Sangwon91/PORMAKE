"""Nets and building blocks in the form that the web page shows them.

Loading a net takes up to seconds and comparing it with every building block
longer, so both are kept. All methods may be called from several threads: at
worst, two of them compute the same thing.
"""

import functools
import io
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

import ase
import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..blocks.periodic_index import (
    PeriodicBlockEntry,
    find_periodic_blocks,
    load_periodic_block,
    periodic_block_index,
    why_removed,
)
from ..blocks.single_atoms import (
    GEOMETRIES,
    explain,
    from_name,
    single_atom,
)
from ..database import Database
from ..nets.topology import Topology
from ..platform.ase_values import symbols_of
from . import nets
from .blocks import (
    describe_bonding,
    is_file,
    iter_fits,
    kind_of,
    read_block_file,
    read_lattice,
)
from .messages import (
    Facts,
    Failure,
    SelectionError,
    UnknownNameError,
    collect_warnings,
)
from .nets import Net, OpenNet

if TYPE_CHECKING:
    from .processes import Runner

#: The formats in which a net can be written.
type NetFormat = Literal["cif", "cgd"]
NET_FORMATS: tuple[NetFormat, ...] = get_args(NetFormat.__value__)
MAX_UPLOAD_BYTES = 256 * 1024
MAX_UPLOAD_ATOMS = 1000
MAX_UPLOAD_CONNECTION_POINTS = 24
#: Finding the bonds of a rod or sheet compares every atom with the images of
#: all others that the longest bonds, of about this length (angstrom), reach.
MAX_COMPARED_PAIRS = 2_000_000
_LONGEST_BOND = 6.0
#: Atoms to show at most in a rod or sheet that is drawn several times.
_MAX_SHOWN_ATOMS = 3000
#: Nets kept in memory, each with its comparisons.
_KEPT_NETS = 32


class Catalog:
    """Describe the contents of a database.

    Parameters
    ----------
    database : pormake.Database
        Where nets and building blocks come from.
    runner : Runner
        Runs what takes time or memory that cannot be told in advance. Anything
        with its ``run`` method will do where there are no processes.
    max_slots : int
        Size of the largest net to open.
    """

    def __init__(
        self, database: Database, runner: "Runner", max_slots: int
    ) -> None:
        """Keep the database; nothing is loaded yet."""
        self.database = database
        self._runner = runner
        self._max_slots = max_slots
        self._opened = functools.lru_cache(_KEPT_NETS)(self._open_net)
        self._known_fits = functools.lru_cache(_KEPT_NETS * 4)(self._no_fits)

    @property
    def net_names(self) -> list[str]:
        """list of str: The nets that need no download."""
        return [*self.database.topology_list, nets.STACK]

    def open_net(self, net: Net, text: str | None = None) -> OpenNet:
        """Load a net or return it as it was loaded before.

        Parameters
        ----------
        net : Net
            The net.
        text : str, optional
            Contents of the file if the net comes from one.

        Raises
        ------
        SelectionError
            If the net cannot be used.
        BusyError
            If too many nets are being opened.
        """
        return self._opened(net, text)

    def _open_net(self, net: Net, text: str | None) -> OpenNet:
        """Load a net; see ``open_net``, which remembers it."""
        if net.is_file:
            if text is None:
                raise UnknownNameError(
                    f"The file {net.name} was not sent. Add it again."
                )
            return self._run_apart(nets.read_net, net, text)
        if net != net.base:
            opened = self.open_net(net.base)
            if net.symmetry:
                return self._run_apart(
                    nets.take_steps_apart, opened.topology, net
                )
            return nets.take_steps(opened.topology, net, self._max_slots)
        with collect_warnings() as warnings:
            topology = nets.load_base(self.database, net)
        return OpenNet(topology, warnings=tuple(warnings))

    def _run_apart[*Arguments](
        self,
        task: Callable[[*Arguments, int], OpenNet | SelectionError],
        *arguments: *Arguments,
    ) -> OpenNet:
        """Open a net in a process with limits."""
        outcome = self._runner.run(task, *arguments, self._max_slots)
        match outcome:
            case OpenNet():
                return outcome
            case SelectionError():
                raise outcome
            case Failure():
                raise _explain_failure(outcome)

    def find_nets(
        self, coordination_numbers: list[int], periodicity: int | None
    ) -> Facts:
        """List the nets whose nodes have these numbers of neighbors."""
        with collect_warnings() as warnings:
            found = self.database.find_topologies(
                coordination_numbers, periodicity=periodicity
            )
        return {
            "nets": [
                {
                    "name": net.name,
                    "coordination_numbers": net.coordination_numbers,
                    "n_edge_types": net.n_edge_types,
                    "periodicity": net.periodicity,
                }
                for net in found
            ],
            # The warnings themselves name directories of this computer.
            "is_complete": not warnings,
        }

    def update(self) -> list[str]:
        """Bring the nets of RCSR up to date and return their names.

        Raises
        ------
        pormake.nets.rcsr.RcsrError
            If that is not possible. What was there before stays.
        """
        try:
            self.database.update_topologies()
        finally:
            # One of several files may have changed even then.
            self._opened.cache_clear()
            self._known_fits.cache_clear()
        return self.database.rcsr_topology_list

    def describe_subgroups(self, net: Net, text: str | None) -> list[Facts]:
        """List the next steps down in symmetry of a net."""
        topology = self.open_net(net, text).topology
        outcome = self._runner.run(nets.describe_subgroups, topology)
        match outcome:
            case list():
                return outcome
            case Failure():
                raise _explain_failure(outcome)

    @staticmethod
    def _no_fits(
        _net: Net, _text: str | None, _node_type: int
    ) -> dict[str, float]:
        """Start the store of the RMSDs known for a node type."""
        return {}

    @functools.cached_property
    def _read_blocks(self) -> tuple[dict[str, BuildingBlock], list[str]]:
        """Read all building blocks; say which files are of no use, and why.

        The directory may be one of the user, in which anything can be.
        """
        taken = periodic_block_index()
        blocks: dict[str, BuildingBlock] = {}
        problems = []
        for name in self.database.building_block_list:
            if name in taken:
                problems.append(
                    f"{name}.xyz has the name of a block that comes with "
                    "PORMAKE. Give it another one."
                )
                continue
            try:
                block = read_block_file(self.database.bb_dir / f"{name}.xyz")
            except SelectionError as error:
                problems.append(str(error))
                continue
            match block:
                case BuildingBlock():
                    blocks[name] = block
                case PeriodicBlock():
                    problems.append(
                        f"{name}.xyz is a rod or sheet, which a directory of "
                        "building blocks cannot hold. Add the file on the page."
                    )
        return blocks, problems

    @property
    def blocks(self) -> dict[str, BuildingBlock]:
        """dict: Every building block of the database by name."""
        return self._read_blocks[0]

    @property
    def problems(self) -> list[str]:
        """list of str: Why files of the database are not listed."""
        return self._read_blocks[1]

    @functools.cached_property
    def _shapes(self) -> dict[str, BuildingBlock]:
        """dict: A single atom in every geometry, with a star as its element.

        All elements fit equally well, as only directions count.
        """
        shapes = {}
        for geometry in GEOMETRIES:
            shape = single_atom("H", geometry)
            shape.name = f"N_{geometry}_*"
            shapes[shape.name] = shape
        return shapes

    def block(self, name: str) -> Block:
        """Return a bundled building block, rod or sheet, or a single atom.

        Raises
        ------
        pormake.web.messages.UnknownNameError
            If there is no such block.
        """
        if name in self.blocks:
            return self.blocks[name]
        if name in periodic_block_index():
            return _load_periodic_block(name)
        # A file that cannot be read keeps its name, as in Python.
        if name not in self.database.building_block_list:
            atom = from_name(name)
            if atom is not None:
                return atom
        raise UnknownNameError(
            f"There is no building block called {name!r}. "
            f"{why_removed(name) or explain(name)}".strip()
        )

    def describe_blocks(self) -> list[Facts]:
        """Describe every bundled block; linkers for rods have a ``kind``."""
        described = [describe_block(block) for block in self.blocks.values()]
        for order, entry in enumerate(find_periodic_blocks()):
            described.append(describe_entry(entry) | {"order": order})
        for entry in find_periodic_blocks(kind="linker"):
            block = _load_periodic_block(entry.name)
            described.append(
                {"kind": "linker", "source": _source_of(entry)}
                | describe_block(block)
            )
        return described

    def iter_fits(
        self, net: Net, text: str | None, node_type: int
    ) -> Iterator[Facts]:
        """Yield the RMSD of each block that has the right size.

        Single atoms come before the others, as ``N_octahedral_*`` for all
        elements. What was computed before comes first and at once, so that a
        caller that stopped halfway can go on later.

        Raises
        ------
        pormake.web.messages.UnknownNameError
            If the net has no such node type.
        """
        topology = self.open_net(net, text).topology
        if node_type not in nets.node_coordination(topology):
            raise UnknownNameError(
                f"{topology.name} has no node type {node_type}."
            )
        # Neither more cells nor less symmetry change the shape of a slot.
        base = self.open_net(net.base, text).topology
        slot = list(topology.node_types).index(node_type) % base.n_slots
        base_type = int(base.node_types[slot])
        known = self._known_fits(net.base, text, base_type)

        def generate() -> Iterator[Facts]:
            done = dict(known)
            for block, rmsd in done.items():
                yield {"name": block, "rmsd": _finite(rmsd)}
            blocks = self._shapes | self.blocks
            rest = [block for n, block in blocks.items() if n not in done]
            for block, rmsd in iter_fits(base, base_type, rest):
                known[block] = rmsd
                yield {"name": block, "rmsd": _finite(rmsd)}

        return generate()


@functools.lru_cache(maxsize=64)
def _load_periodic_block(name: str) -> Block:
    """Load a bundled rod or sheet, or a linker of one."""
    return load_periodic_block(name)


def read_upload(filename: str, text: str) -> Block:
    """Read a building block that a user uploaded.

    ``filename`` only becomes the name of the block. It never becomes a path.

    Raises
    ------
    pormake.web.messages.SelectionError
        If the name or the contents are not acceptable.
    """
    if not (
        is_file(filename)
        and 4 < len(filename) <= 100
        and filename.isprintable()
        and set(filename).isdisjoint("/\\")
    ):
        raise SelectionError(
            "The file name must end in .xyz, have at most 100 characters and "
            "contain no slashes."
        )
    if len(text.encode()) > MAX_UPLOAD_BYTES:
        raise SelectionError(
            f"{filename} is larger than {MAX_UPLOAD_BYTES // 1024} KB."
        )
    # The reader takes every line end of old and new systems for one, so the
    # check below has to see the same first line.
    text = io.StringIO(text, newline=None).read()
    # Before parsing: finding missing bonds takes memory quadratic in atoms.
    if _count_atoms(text) > MAX_UPLOAD_ATOMS:
        raise SelectionError(
            f"{filename} has more than {MAX_UPLOAD_ATOMS} atoms."
        )
    if problem := _find_dense_lattice(text):
        raise SelectionError(f"{filename} cannot be used: {problem}")
    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        # Warnings name the block by this.
        path = Path(directory) / "This block.xyz"
        path.write_text(text, encoding="utf-8", newline="\n")
        try:
            block = read_block_file(path)
        except SelectionError as error:
            message = str(error).replace(path.name, filename, 1)
            raise SelectionError(message) from None
    if block.n_connection_points > MAX_UPLOAD_CONNECTION_POINTS:
        raise SelectionError(
            f"{filename} has {block.n_connection_points} connection points. "
            f"At most {MAX_UPLOAD_CONNECTION_POINTS} are supported."
        )
    block.name = filename.removesuffix(".xyz")
    return block


def _find_dense_lattice(text: str) -> str:
    """Say why the lattice of a file cannot be handled, if that is so.

    A tiny period makes every atom a neighbor of thousands of images.
    """
    try:
        lattice = read_lattice(text)
    except ValueError:
        return ""  # the reader explains what is wrong
    if lattice is None:
        return ""
    with np.errstate(all="ignore"):
        # Distances between the lattice points, or the lines of them.
        lengths = np.linalg.norm(lattice, axis=1)
        volume = np.sqrt(np.linalg.det(lattice @ lattice.T))
        spacings = volume / (np.prod(lengths) / lengths)
    if not (spacings >= 1.0).all():
        return "its periods must be at least 1 angstrom long."
    images = np.prod(2 * np.ceil(_LONGEST_BOND / spacings) + 1)
    n_atoms = _count_atoms(text)
    has_bonds = len(text.rstrip().split("\n")) > n_atoms + 2
    if not has_bonds and n_atoms**2 * images > MAX_COMPARED_PAIRS:
        return (
            f"{n_atoms} atoms in so short a period are too many to find the "
            "bonds between them. List the bonds after the atoms, as "
            "PeriodicBlock.write does."
        )
    return ""


#: What blocks are for whose names and formulas do not tell. People look for
#: these words.
_ZIF = "for ZIFs"
_ZEOLITE = "for zeolites"
_SILICA = "for zeolites and silica (SiO2)"
_CHELATE = "chelating linker, holds each metal atom with two {} atoms"
USES = {
    "N_hexaoxidotriphenylene": "HHTP, on hcb with N_bischelate_Cu",
    "N_hexaiminotriphenylene": "HITP, on hcb with N_bischelate_Ni",
    "N_hexathiolatotriphenylene": "HTTP, on hcb with N_bischelate_Ni",
    "N_hexaiminobenzene": "HIB, on hcb with N_bischelate_Ni",
    "N_hexaoxidobenzene": "HHB, on hcb with N_bischelate_Cu",
    "E_oxalate": _CHELATE.format("oxygen"),
    "E_dioxidobenzoquinone": "DHBQ, " + _CHELATE.format("oxygen"),
    "E_fluoranilate": _CHELATE.format("oxygen"),
    "E_chloranilate": _CHELATE.format("oxygen"),
    "E_bromanilate": _CHELATE.format("oxygen"),
    "E_bipyrimidine": "2,2'-bipyrimidine, " + _CHELATE.format("nitrogen"),
    "C_water": "cap for metal atoms",
    "N_tetrahedral_Zn": f"single atom, {_ZIF}",
    "N_tetrahedral_Co": f"single atom, {_ZIF}",
    "N_tetrahedral_Cd": f"single atom, {_ZIF}",
    "N_tetrahedral_Si": f"single atom, {_SILICA}",
    "N_tetrahedral_Al": f"single atom, {_ZEOLITE}",
    "N_tetrahedral_P": f"single atom, {_ZEOLITE}",
    "N_tetrahedral_Ge": f"single atom, {_ZEOLITE}",
    "N_tetrahedral_B": f"single atom, {_ZEOLITE}",
    "E_imidazolate": f"from imidazole, {_ZIF}",
    "E_2-methylimidazolate": f"from 2-methylimidazole, {_ZIF}",
    "E_2-nitroimidazolate": f"from 2-nitroimidazole, {_ZIF}",
    "E_benzimidazolate": f"from benzimidazole, {_ZIF}",
    "E_oxide": f"bridging oxygen, {_SILICA}",
}


def _source_of(entry: PeriodicBlockEntry) -> str:
    """Return the crystal and the article that a rod, sheet or linker is from."""
    return entry.source + (f", doi:{entry.doi}" if entry.doi else "")


def describe_entry(entry: PeriodicBlockEntry) -> Facts:
    """Return the same facts of a bundled rod or sheet without its file.

    There are too many to open all of them. ``nets`` and ``crystals`` say where it was
    found, ``builds_on`` on which of these nets it makes a structure without doubts, and
    ``source`` from which crystal it was cut.
    """
    n = entry.n_crystals
    found = " ".join(
        [
            *([f"in {n} crystal{'s' if n > 1 else ''}"] if n else []),
            *([f"on {', '.join(entry.nets)}"] if entry.nets else []),
            *([f"with {', '.join(entry.linkers)}"] if entry.linkers else []),
        ]
    )
    good_nets = list(dict.fromkeys(net for net, _ in entry.combinations))
    facts: Facts = {
        "name": entry.name,
        "connection_points": entry.n_connection_points,
        "formula": entry.formula,
        "kind": entry.kind,
        "periods": list(entry.periods),
        "nets": list(entry.nets),
        "builds_on": good_nets,
        "crystals": n,
        "source": _source_of(entry),
    }
    if entry.hydrogen_note:
        facts["hydrogen"] = entry.hydrogen_note
    good = ", ".join(
        f"on {net} with "
        + ", ".join(
            linker for each, linker in entry.combinations if each == net
        )
        for net in good_nets
    )
    good = f"builds {good}" if good else ""
    if note := "; ".join(filter(None, [found, good, entry.hydrogen_note])):
        facts["note"] = note
    return facts


def describe_block(block: Block) -> Facts:
    """Return the facts that help to choose a block.

    Rods and sheets have a ``kind`` and their periods, and all numbers are
    for one period.
    """
    # Connection points, called X, have the atomic number 0.
    real_atoms = block.atoms[block.atoms.numbers != 0]
    description: Facts = {
        "name": block.name,
        "connection_points": block.n_connection_points,
        "formula": real_atoms.get_chemical_formula(),
    }
    if note := describe_bonding(block) or USES.get(block.name):
        description["note"] = note
    charges = block.atoms.get_initial_charges()
    if charges.any():
        description["charge"] = round(float(charges.sum()), 4)
    match block:
        case PeriodicBlock():
            lengths = np.linalg.norm(block.lattice, axis=1)
            description |= {
                "kind": kind_of(block),
                "periods": lengths.round(4).tolist(),
            }
        case BuildingBlock():
            if n_open := len(block.open_ends):
                description["open_ends"] = n_open
            if block.is_edge:
                # Distance between the two connection points.
                description["length"] = float(block.lengths.sum())
    return description


def block_structure(block: Block) -> Facts:
    """Return the atoms and bonds of a block for the 3D view.

    A rod or sheet is repeated a few times. ``open_bonds`` holds both ends of
    the bonds with which it goes on.
    """
    match block:
        case BuildingBlock():
            bonds = np.asarray(block.bonds, dtype=int).reshape(-1, 2)
            whole: Facts = {"repeats": 1, "open_bonds": []}
            return whole | _list_atoms(block.atoms, bonds)
        case PeriodicBlock():
            return _repeated_structure(block)


def _repeated_structure(block: PeriodicBlock) -> Facts:
    """Return a few periods of a rod or sheet for the 3D view."""
    repeats = 3
    if block.n_atoms * repeats**block.periodicity > _MAX_SHOWN_ATOMS:
        repeats = 1
    shown = block.fitted([repeats] * block.periodicity, block.lattice * repeats)
    starts, ends = np.moveaxis(shown.atoms.positions[shown.bonds], 1, 0)
    leaves = np.linalg.norm(starts + shown.bond_vectors - ends, axis=1) > 1e-3
    vectors = shown.bond_vectors[leaves]
    open_bonds = np.concatenate(
        [
            np.stack([starts[leaves], starts[leaves] + vectors], 1),
            np.stack([ends[leaves], ends[leaves] - vectors], 1),
        ]
    )
    return {
        "repeats": repeats,
        "open_bonds": open_bonds.round(4).tolist(),
    } | _list_atoms(shown.atoms, shown.bonds[~leaves])


def _list_atoms(atoms: ase.Atoms, bonds: NDArray[np.int64]) -> Facts:
    """Return symbols, positions and bonds as the 3D view reads them."""
    return {
        "atoms": [
            [symbol, *position]
            for symbol, position in zip(
                symbols_of(atoms),
                atoms.positions.round(4).tolist(),
                strict=True,
            )
        ],
        "bonds": bonds.tolist(),
    }


def block_files(block: Block) -> dict[str, str]:
    """Return a block in every format that it can be written in, by suffix."""
    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        path = Path(directory) / "block"
        block.write(path.with_suffix(".xyz"))
        match block:
            case BuildingBlock():
                block.write_cif(path.with_suffix(".cif"))
            case PeriodicBlock():
                # A CIF file would need a cell in all directions.
                pass
        return {
            file.suffix.removeprefix("."): file.read_text(encoding="utf-8")
            for file in Path(directory).iterdir()
        }


def net_file(topology: Topology, with_edges: bool, scale: float) -> str:
    """Return the CIF text of a net."""
    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        path = Path(directory) / "net.cif"
        try:
            topology.write_cif(path, with_edge_atoms=with_edges, scale=scale)
        except ValueError as error:
            raise SelectionError(
                f"The net cannot be written as CIF: {error}"
            ) from error
        return path.read_text(encoding="utf-8")


def net_cgd(topology: Topology) -> str:
    """Return the text of a net as a file that can be opened again."""
    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        path = Path(directory) / "net.cgd"
        topology.write_cgd(path)
        return path.read_text(encoding="utf-8")


def _explain_failure(failure: Failure) -> SelectionError:
    """Say why a task about a net did not end."""
    return SelectionError(
        f"Reading this net {failure.what}. Use a smaller net or fewer cells."
        + failure.advice
    )


def _count_atoms(text: str) -> int:
    """Return the number of atoms that an ``.xyz`` file announces."""
    try:
        return int(text.split("\n", 1)[0])
    except ValueError:
        return 0  # the reader explains what is wrong


def _finite(value: float) -> float | None:
    """Return the value, or ``None`` for what JSON cannot express."""
    return float(value) if np.isfinite(value) else None
