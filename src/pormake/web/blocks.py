"""Everything about building blocks that page and command line share.

A block is chosen by a *reference*: the name of a block that comes with
PORMAKE or of a file, which ends in ``.xyz``. :data:`MIRRORED` after it asks
for the mirror image.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path

import ase
import numpy as np
from ase.io.extxyz import key_val_str_to_dict

from ..building_block import BuildingBlock
from ..database import Database
from ..locator import Locator
from ..orientation import good_fits, is_achiral
from ..periodic_block import (
    PeriodicBlock,
    load_periodic_block,
    periodic_block_names,
)
from ..rcsr import did_you_mean
from ..topology import Topology
from ..utils import read_building_block_xyz
from .messages import SelectionError, UnknownNameError
from .nets import node_coordination

#: Above this RMSD a block rarely gives a reasonable structure (see README).
GOOD_FIT = 0.3
#: Ends a reference to the mirror image of a block.
MIRRORED = " (mirror image)"

Block = BuildingBlock | PeriodicBlock
#: Loads the block that a reference stands for.
BlockLoader = Callable[[str], Block]

_XYZ_FORMAT = (
    "Expected the number of atoms, a comment line, one 'symbol x y z' line "
    "per atom with X for the connection points, and optionally one "
    "'index index type' line per bond."
)
_LATTICE_FORMAT = (
    "The second line has to give the lattice and the directions in which the "
    "block repeats, such as "
    '\'Lattice="0 0 0 0 0 0 0 0 6.8" pbc="F F T"\' for a rod along z. '
    'A sheet has pbc="T T F".'
)


def is_file(reference: str) -> bool:
    """Tell whether a block reference names a file, not a database entry."""
    return reference.endswith(".xyz")


def split_reference(reference: str) -> tuple[str, bool]:
    """Return the name in a reference and whether it is to be mirrored."""
    name = reference.removesuffix(MIRRORED)
    return name, name != reference


def short_name(reference: str) -> str:
    """Return what a file name says about a block."""
    name, mirrored = split_reference(reference)
    stem = Path(name).stem if is_file(name) else name
    return f"{stem}-mirrored" if mirrored else stem


def resolve_reference(reference: str, load: BlockLoader) -> Block:
    """Load the block of a reference and mirror it if that is asked for.

    Parameters
    ----------
    reference : str
        See the module.
    load : callable
        Returns the block with a name.
    """
    name, mirrored = split_reference(reference)
    block = load(name)
    if not mirrored:
        return block
    if isinstance(block, PeriodicBlock):
        raise SelectionError(
            f"{name} is a {kind_of(block)}. Whether those are mirrored is "
            "chosen for the whole structure."
        )
    return block.make_chiral_building_block()


def is_periodic(node_bbs: Mapping[int, Block]) -> bool:
    """Tell whether the nodes are rods or sheets; they are never mixed."""
    return any(isinstance(b, PeriodicBlock) for b in node_bbs.values())


def kind_of(block: PeriodicBlock) -> str:
    """Return whether a periodic block is a ``"rod"`` or a ``"sheet"``."""
    return {1: "rod", 2: "sheet"}[block.periodicity]


def load_block(database: Database, reference: str) -> Block:
    """Load a bundled building block, or one from an ``.xyz`` file.

    The rods and sheets that come with PORMAKE, and their linkers, are not in
    the database but are found by their names all the same.

    Raises
    ------
    UnknownNameError
        If there is no such block or the file does not exist.
    SelectionError
        If the file is not a usable building block.
    """
    if is_file(reference):
        return read_block_file(Path(reference))
    # The database looks up the last part of a path, whatever comes before.
    if reference in database.building_block_list:
        return database.get_building_block(reference)
    if reference in periodic_block_names():
        return load_periodic_block(reference)
    raise UnknownNameError(
        f"There is no building block called {reference!r}."
        + did_you_mean(
            reference,
            [*database.building_block_list, *periodic_block_names()],
        )
    )


def read_block_file(path: Path) -> Block:
    """Read a building block and check what the builder relies on.

    A file whose second line gives a lattice describes a rod or a sheet.

    Raises
    ------
    UnknownNameError
        If the file does not exist.
    SelectionError
        If the file cannot be read or describes no usable building block.
    """
    if not path.is_file():
        raise UnknownNameError(f"There is no file {str(path)!r}.")
    has_lattice = False
    try:
        text = path.read_text(encoding="utf-8")
        has_lattice = "Lattice=" in _header(text)
        repeats = read_lattice(text) is not None
        n_declared = int(text.split("\n", 1)[0])
        if n_declared < 1:
            raise ValueError("the number of atoms must be positive")
        atoms = read_building_block_xyz(path)
        problem = _find_problem_in_file(atoms, n_declared)
        if not problem:
            block = PeriodicBlock(path) if repeats else BuildingBlock(path)
            problem = _find_problem(block)
    except Exception as error:
        detail = str(error) if isinstance(error, ValueError) else repr(error)
        detail = detail.removeprefix(f"{path.stem}: ")
        kind = "rod or sheet" if has_lattice else "building block"
        raise SelectionError(
            f"{path.name} is not a readable {kind} ({detail}). "
            + (_LATTICE_FORMAT if has_lattice else _XYZ_FORMAT)
        ) from error
    if problem:
        raise SelectionError(f"{path.name} cannot be used: {problem}")
    return block


def _header(text: str) -> str:
    """Return the second line of a file."""
    return [*text.split("\n", 2), ""][1]


def read_lattice(text: str) -> np.ndarray | None:
    """Return the vectors along which the block in a file repeats.

    Returns
    -------
    numpy.ndarray of shape (n, 3) or None
        One vector for a rod and two for a sheet, or ``None`` if the file
        describes a finite block.

    Raises
    ------
    ValueError
        If the lattice or its directions cannot be used.
    """
    header = _header(text)
    if "Lattice=" not in header:
        return None
    try:
        entries = key_val_str_to_dict(header)
        lattice = np.asarray(entries["Lattice"], dtype=float).reshape(3, 3)
    except Exception:
        raise ValueError("the lattice does not consist of 9 numbers") from None
    if not np.isfinite(lattice).all():
        raise ValueError("a number of the lattice is not finite")
    pbc = np.broadcast_to(entries.get("pbc", True), 3).tolist()
    if pbc == [False, False, False]:
        return None
    if pbc not in ([False, False, True], [True, True, False]):
        raise ValueError("pbc is neither 'F F T' nor 'T T F'")
    # The extended XYZ format stores the lattice vectors as columns.
    return lattice.T[pbc]


def _find_problem_in_file(atoms: ase.Atoms, n_declared: int) -> str:
    """Return what is wrong with the atoms of a file, or an empty string."""
    n_atoms = len(atoms)
    if n_atoms != n_declared:
        return f"it announces {n_declared} atoms but lists {n_atoms}."
    if not np.isfinite(atoms.positions).all():
        return "a coordinate is not a finite number."
    if (n := len(atoms.info["cpi"])) < 2:
        return (
            f"it has {n} connection points (atoms called X) and needs at "
            "least 2."
        )
    bonds = atoms.info["bonds"]
    if bonds is not None and ((bonds < 0) | (bonds >= n_atoms)).any():
        return f"a bond names an atom outside 0 to {n_atoms - 1}."
    return ""


def _find_problem(block: Block) -> str:
    """Return what makes a block unusable, or an empty string."""
    if isinstance(block, BuildingBlock) and (block.lengths < 1e-3).any():
        return "a connection point lies at the center of all of them."

    # The builder replaces every X by a bond to the atom behind it.
    bonds = np.asarray(block.bonds, dtype=int).reshape(-1, 2)
    is_x = np.array(block.atoms.get_chemical_symbols()) == "X"
    for index in block.connection_point_indices:
        partners = set(bonds[(bonds == index).any(axis=1)].flat) - {index}
        if all(is_x[partner] for partner in partners):
            return (
                f"connection point {index} has no bond to an atom that is "
                "not a connection point."
            )
    return ""


def iter_fits(
    topology: Topology, node_type: int, blocks: Iterable[Block]
) -> Iterator[tuple[str, float]]:
    """Yield the name and RMSD of every block that has the right size.

    Blocks with another number of connection points are left out, and so are
    rods and sheets, whose points do not surround a center.
    """
    index = list(node_coordination(topology)).index(node_type)
    target = topology.unique_local_structures[index]
    needed = topology.unique_cn[index]
    locator = Locator()
    for block in blocks:
        if (
            isinstance(block, BuildingBlock)
            and block.n_connection_points == needed
        ):
            yield block.name, float(locator.calculate_rmsd(target, block))


def iter_periodic_fits(
    topology: Topology, node_type: int, blocks: Iterable[Block]
) -> Iterator[PeriodicBlock]:
    """Yield the rods or sheets that can reach all neighbors of a node.

    Those that share their connection points equally among the neighbors come
    first. Others need a net whose edges differ.
    """
    neighbors = node_coordination(topology)[node_type]
    fitting = [
        block
        for block in blocks
        if isinstance(block, PeriodicBlock)
        and block.periodicity == 3 - topology.periodicity
        and block.n_connection_points >= neighbors
    ]
    yield from sorted(
        fitting, key=lambda b: b.n_connection_points % neighbors > 0
    )


def find_turns(
    topology: Topology, slot: int, block: BuildingBlock
) -> list[list[int]]:
    """List the ways to put a block on a slot that fit equally well.

    Each is an order of the connection points, as the builder takes it in
    ``permutations``. A linker can only be turned around. The mirror image is
    used where it is no other molecule, or if nothing else fits.
    """
    if topology.node_types[slot] < 0:
        return [[0, 1], [1, 0]]
    target = topology.local_structure(slot).positions
    points = block.local_structure().positions
    fits = good_fits(target, points, mirror=True)
    own = [fit for fit in fits if not fit.mirrored]
    if own and not is_achiral(block):
        fits = own
    turns = [fit.permutation.tolist() for fit in fits]
    return [turn for i, turn in enumerate(turns) if turn not in turns[:i]]
