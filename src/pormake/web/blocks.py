"""Everything about building blocks that page and command line share.

A block is chosen by a *reference*: the name of a block that comes with
PORMAKE or of a file, which ends in ``.xyz``. :data:`MIRRORED` after it asks
for the mirror image.
"""

import itertools
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from pathlib import Path

import ase
import numpy as np
from ase.io.extxyz import key_val_str_to_dict
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..assembly.fits import good_fits, mirror_gain
from ..assembly.locator import Locator
from ..blocks import single_atoms
from ..blocks.block_file import read_building_block_xyz
from ..blocks.building_block import BuildingBlock, find_defect
from ..blocks.periodic_block import Block, PeriodicBlock
from ..blocks.periodic_index import (
    load_periodic_block,
    periodic_block_index,
    periodic_block_names,
    why_removed,
)
from ..database import Database
from ..nets.rcsr import did_you_mean
from ..nets.topology import Topology
from .messages import SelectionError, UnknownNameError
from .nets import node_coordination

#: Ends a reference to the mirror image of a block.
MIRRORED = " (mirror image)"

#: Nitrogen, oxygen and fluorine, and the longest distance (angstrom) between
#: one of them and the hydrogen of another that is a hydrogen bond.
_POLAR = [7, 8, 9]
_HYDROGEN_BOND = 2.3

# This many blocks take less than 0.1 seconds, and what was computed is lost if
# the caller stops in between.
_COMPARED_AT_ONCE = 16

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
    match block:
        case BuildingBlock():
            return block.make_chiral_building_block()
        case PeriodicBlock():
            raise SelectionError(
                f"{name} is a {kind_of(block)}. Whether those are mirrored is "
                "chosen for the whole structure."
            )


def is_periodic(node_bbs: Mapping[int, Block | None]) -> bool:
    """Tell whether some of the blocks are rods or sheets."""
    return any(isinstance(b, PeriodicBlock) for b in node_bbs.values())


def is_endless(reference: str, files: Collection[str] = ()) -> bool:
    """Tell from a reference whether the block is a rod or sheet.

    ``files`` names the files that hold one. Of bundled blocks it is known.
    """
    name, _ = split_reference(reference)
    if is_file(name):
        return name in files
    entry = periodic_block_index().get(name)
    return entry is not None and entry.kind != "linker"


def kind_of(block: PeriodicBlock) -> str:
    """Return whether a periodic block is a ``"rod"`` or a ``"sheet"``."""
    return {1: "rod", 2: "sheet"}[block.periodicity]


def load_block(database: Database, reference: str) -> Block:
    """Load a bundled building block, or one from an ``.xyz`` file.

    The rods and sheets that come with PORMAKE, and their linkers, are not in
    the database but are found by their names all the same. So are the nodes
    of :mod:`pormake.blocks.single_atoms`.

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
    if (
        reference in database.building_block_list
        or single_atoms.from_name(reference) is not None
    ):
        return database.get_building_block(reference)
    if reference in periodic_block_names():
        return load_periodic_block(reference)
    advice = why_removed(reference) or single_atoms.explain(reference)
    known = [*database.building_block_list, *periodic_block_names()]
    raise UnknownNameError(
        f"There is no building block called {reference!r}."
        + (f" {advice}" if advice else did_you_mean(reference, known))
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
        block: Block | None = None
        if not problem and repeats:
            block = PeriodicBlock(path)
            problem = _find_loose_point(block)
        elif not problem:
            block = BuildingBlock(path)
            problem = _find_problem(block, atoms.info["bonds"] is not None)
    except Exception as error:
        detail = str(error) if isinstance(error, ValueError) else repr(error)
        detail = detail.removeprefix(f"{path.stem}: ")
        kind = "rod or sheet" if has_lattice else "building block"
        raise SelectionError(
            f"{path.name} is not a readable {kind} ({detail}). "
            + (_LATTICE_FORMAT if has_lattice else _XYZ_FORMAT)
        ) from error
    if block is None or problem:
        raise SelectionError(f"{path.name} cannot be used: {problem}")
    return block


def _header(text: str) -> str:
    """Return the second line of a file."""
    return [*text.split("\n", 2), ""][1]


def read_lattice(text: str) -> NDArray[np.float64] | None:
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
    except Exception:  # noqa: BLE001 - ASE raises any, whatever is in the file
        raise ValueError("the lattice does not consist of 9 numbers") from None
    if not np.isfinite(lattice).all():
        raise ValueError("a number of the lattice is not finite")
    pbc = np.broadcast_to(entries.get("pbc", True), 3).tolist()
    if pbc == [False, False, False]:
        return None
    if pbc not in ([False, False, True], [True, True, False]):
        raise ValueError("pbc is neither 'F F T' nor 'T T F'")
    # The extended XYZ format stores the lattice vectors as columns.
    vectors: NDArray[np.float64] = lattice.T[pbc]
    return vectors


def _find_problem_in_file(atoms: ase.Atoms, n_declared: int) -> str:
    """Return what is wrong with the atoms of a file, or an empty string."""
    n_atoms = len(atoms)
    if n_atoms != n_declared:
        return f"it announces {n_declared} atoms but lists {n_atoms}."
    if not np.isfinite(atoms.positions).all():
        return "a coordinate is not a finite number."
    if not len(atoms.info["cpi"]):
        return "it has no connection points (atoms called X)."
    bonds = atoms.info["bonds"]
    if bonds is not None and ((bonds < 0) | (bonds >= n_atoms)).any():
        return f"a bond names an atom outside 0 to {n_atoms - 1}."
    return ""


def _find_problem(block: BuildingBlock, lists_bonds: bool) -> str:
    """Return what makes an ordinary block unusable, or an empty string."""
    if defect := find_defect(block):
        return defect
    # Nothing is bonded to an open end. Whoever wants that has to say so.
    if (block.atoms.numbers == 0).all() or lists_bonds:
        return ""
    if block.open_ends.size:
        index = block.connection_point_indices[block.open_ends[0]]
        return (
            f"connection point {index} is too far from all atoms for a bond. "
            "Move it to the middle of the bond to the next block. If nothing "
            "is to be bonded there, list the bonds of the block after its "
            "atoms, so that it is clear."
        )
    return ""


def _find_loose_point(block: PeriodicBlock) -> str:
    """Return which point of a rod or sheet has no atom, if one has not."""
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


def describe_bonding(block: Block) -> str:
    """Say what the formula of a block does not tell, in a few words.

    Two molecules that hydrogen bonds hold together make one linker.
    """
    match block:
        case PeriodicBlock():
            return ""
        case BuildingBlock():
            bonds = np.asarray(block.bonds, dtype=int).reshape(-1, 2)
    links = coo_matrix(
        (np.ones(len(bonds)), bonds.T), shape=(block.n_atoms,) * 2
    )
    n_pieces, pieces = connected_components(links, directed=False)
    if n_pieces < 2:
        return ""
    numbers = block.atoms.numbers
    polar = np.isin(numbers, _POLAR)
    first, second = np.concatenate([bonds, bonds[:, ::-1]]).T
    donated = second[(numbers[second] == 1) & polar[first]]
    distances = block.atoms.get_all_distances()[np.ix_(donated, polar)]
    is_apart = pieces[donated][:, np.newaxis] != pieces[polar]
    if (is_apart & (distances < _HYDROGEN_BOND)).any():
        return "hydrogen-bonded pair"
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
    fitting = (
        block
        for block in blocks
        if isinstance(block, BuildingBlock)
        # A single point has no shape to compare.
        and block.n_connection_points == needed > 1
    )
    locator = Locator()
    # Together they are compared faster, and the caller may stop in between.
    while some := list(itertools.islice(fitting, _COMPARED_AT_ONCE)):
        rmsds = locator.calculate_rmsds(target, some)
        for block, rmsd in zip(some, rmsds, strict=True):
            yield block.name, float(rmsd)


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
    used where the builder would use it.
    """
    if topology.node_types[slot] < 0:
        return [[0, 1], [1, 0]]
    target = topology.local_structure(slot).positions
    points = block.local_structure().positions
    fits = good_fits(target, points, mirror_gain(block))
    turns = [fit.permutation.tolist() for fit in fits]
    return [turn for i, turn in enumerate(turns) if turn not in turns[:i]]
