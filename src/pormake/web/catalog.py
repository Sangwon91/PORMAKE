"""Nets and building blocks in the form that the web page shows them.

Loading a net takes up to seconds and comparing it with every building block
longer, so both are kept. All methods may be called from several threads: at
worst, two of them compute the same thing.
"""

import functools
import io
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..building_block import BuildingBlock
from ..database import Database
from ..periodic_block import (
    PeriodicBlock,
    load_periodic_block,
    periodic_block_names,
)
from ..topology import Topology
from . import selection as s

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
    """

    def __init__(self, database: Database):
        """Keep the database; nothing is loaded yet."""
        self.database = database
        self.topology = functools.lru_cache(_KEPT_NETS)(self._load_topology)
        self._known_fits = functools.lru_cache(_KEPT_NETS * 4)(self._no_fits)

    def _load_topology(self, name: str) -> Topology:
        """Load a net; callers use the cached ``topology``."""
        return s.load_topology(self.database, name)

    @staticmethod
    def _no_fits(name: str, node_type: int) -> dict[str, float]:
        """Start the store of the RMSDs known for a node type."""
        return {}

    @property
    def net_names(self) -> list[str]:
        """list of str: The nets that need no download."""
        return [*self.database.topology_list, s.STACK]

    @functools.cached_property
    def blocks(self) -> dict[str, BuildingBlock]:
        """dict: Every building block of the database by name."""
        names = self.database.building_block_list
        return {name: self.database.get_building_block(name) for name in names}

    @functools.cached_property
    def periodic_blocks(self) -> dict[str, s.Block]:
        """dict: The bundled rods and sheets and their linkers by name."""
        return {
            name: load_periodic_block(name) for name in periodic_block_names()
        }

    def block(self, name: str) -> s.Block:
        """Return a bundled building block, rod or sheet.

        Raises
        ------
        pormake.web.selection.UnknownNameError
            If there is no such block.
        """
        for blocks in (self.blocks, self.periodic_blocks):
            if name in blocks:
                return blocks[name]
        raise s.UnknownNameError(f"There is no building block called {name!r}.")

    def describe_blocks(self) -> list[dict]:
        """Describe every bundled block; linkers for rods have a ``kind``."""
        described = [describe_block(block) for block in self.blocks.values()]
        for block in self.periodic_blocks.values():
            described.append({"kind": "linker"} | describe_block(block))
        return described

    def iter_fits(self, name: str, node_type: int) -> Iterator[dict]:
        """Yield the RMSD of each block that has the right size.

        What was computed before comes first and at once, so that a caller
        that stopped halfway can go on later.

        Raises
        ------
        pormake.web.selection.UnknownNameError
            If the net has no such node type.
        """
        topology = self.topology(name)
        if node_type not in s.node_coordination(topology):
            raise s.UnknownNameError(f"{name} has no node type {node_type}.")
        known = self._known_fits(name, node_type)

        def generate():
            done = dict(known)
            for block, rmsd in done.items():
                yield {"name": block, "rmsd": _finite(rmsd)}
            rest = [b for n, b in self.blocks.items() if n not in done]
            for block, rmsd in s.iter_fits(topology, node_type, rest):
                known[block] = rmsd
                yield {"name": block, "rmsd": _finite(rmsd)}

        return generate()


def read_upload(filename: str, text: str) -> s.Block:
    """Read a building block that a user uploaded.

    ``filename`` only becomes the name of the block. It never becomes a path.

    Raises
    ------
    pormake.web.selection.SelectionError
        If the name or the contents are not acceptable.
    """
    if not (
        s.is_file(filename)
        and 4 < len(filename) <= 100
        and filename.isprintable()
        and set(filename).isdisjoint("/\\")
    ):
        raise s.SelectionError(
            "The file name must end in .xyz, have at most 100 characters and "
            "contain no slashes."
        )
    if len(text.encode()) > MAX_UPLOAD_BYTES:
        raise s.SelectionError(
            f"{filename} is larger than {MAX_UPLOAD_BYTES // 1024} KB."
        )
    # The reader takes every line end of old and new systems for one, so the
    # check below has to see the same first line.
    text = io.StringIO(text, newline=None).read()
    # Before parsing: finding missing bonds takes memory quadratic in atoms.
    if _count_atoms(text) > MAX_UPLOAD_ATOMS:
        raise s.SelectionError(
            f"{filename} has more than {MAX_UPLOAD_ATOMS} atoms."
        )
    if problem := _find_dense_lattice(text):
        raise s.SelectionError(f"{filename} cannot be used: {problem}")
    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        path = Path(directory) / "block.xyz"
        path.write_text(text, encoding="utf-8")
        try:
            block = s.read_block_file(path)
        except s.SelectionError as error:
            message = str(error).replace(path.name, filename, 1)
            raise s.SelectionError(message) from None
    if block.n_connection_points > MAX_UPLOAD_CONNECTION_POINTS:
        raise s.SelectionError(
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
        lattice = s.read_lattice(text)
    except Exception:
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


def describe_block(block: s.Block) -> dict:
    """Return the facts that help to choose a block.

    Rods and sheets have a ``kind`` and their periods, and all numbers are
    for one period.
    """
    # Connection points, called X, have the atomic number 0.
    real_atoms = block.atoms[block.atoms.numbers != 0]
    description = {
        "name": block.name,
        "connection_points": block.n_connection_points,
        "formula": real_atoms.get_chemical_formula(),
    }
    if isinstance(block, PeriodicBlock):
        lengths = np.linalg.norm(block.lattice, axis=1)
        description |= {
            "kind": s.kind_of(block),
            "periods": lengths.round(4).tolist(),
        }
    elif block.is_edge:
        # Distance between the two connection points.
        description["length"] = float(block.lengths.sum())
    return description


def block_structure(block: s.Block) -> dict:
    """Return the atoms and bonds of a block for the 3D view.

    A rod or sheet is repeated a few times. ``open_bonds`` holds both ends of
    the bonds with which it goes on.
    """
    structure = {"repeats": 1, "open_bonds": []}
    bonds = np.asarray(block.bonds, dtype=int).reshape(-1, 2)
    if isinstance(block, PeriodicBlock):
        repeats = 3
        if block.n_atoms * repeats**block.periodicity > _MAX_SHOWN_ATOMS:
            repeats = 1
        block = block.fitted(
            [repeats] * block.periodicity, block.lattice * repeats
        )
        bonds = block.bonds
        starts, ends = np.moveaxis(block.atoms.positions[bonds], 1, 0)
        leaves = (
            np.linalg.norm(starts + block.bond_vectors - ends, axis=1) > 1e-3
        )
        vectors = block.bond_vectors[leaves]
        structure = {
            "repeats": repeats,
            "open_bonds": np.concatenate(
                [
                    np.stack([starts[leaves], starts[leaves] + vectors], 1),
                    np.stack([ends[leaves], ends[leaves] - vectors], 1),
                ]
            )
            .round(4)
            .tolist(),
        }
        bonds = bonds[~leaves]
    return structure | {
        "atoms": [
            [symbol, *position]
            for symbol, position in zip(
                block.atoms.get_chemical_symbols(),
                block.atoms.positions.round(4).tolist(),
                strict=True,
            )
        ],
        "bonds": bonds.tolist(),
    }


def describe_topology(topology: Topology) -> dict:
    """Return the types of a net and its geometry for the 3D view."""
    node_types = topology.node_types[topology.node_indices]
    edge_types = topology.edge_types[topology.edge_indices]
    centers = topology.atoms.positions
    pairs = s.list_edge_types(topology)
    return {
        "name": topology.name,
        "spacegroup": topology.spacegroup,
        "periodicity": topology.periodicity,
        "n_nodes": int(topology.n_nodes),
        "n_edges": int(topology.n_edges),
        "node_types": [
            {
                "type": t,
                "connections": cn,
                "count": int((node_types == t).sum()),
            }
            for t, cn in s.node_coordination(topology).items()
        ],
        "edge_types": [
            {
                "type": s.format_edge_type(pair),
                "count": int((edge_types == pair).all(axis=1).sum()),
            }
            for pair in pairs
        ],
        "cell": topology.atoms.cell.array.round(4).tolist(),
        # Node type and position of both ends of every edge. An end may lie
        # outside the cell.
        "edges": [
            [
                [
                    int(topology.node_types[n.index]),
                    *(centers[i] + n.distance_vector).round(3).tolist(),
                ]
                for n in topology.neighbor_list[i]
            ]
            for i in topology.edge_indices
        ],
    }


def _count_atoms(text: str) -> int:
    """Return the number of atoms that an ``.xyz`` file announces."""
    try:
        return int(text.split("\n", 1)[0])
    except ValueError:
        return 0  # the reader explains what is wrong


def _finite(value: float) -> float | None:
    """Return the value, or ``None`` for what JSON cannot express."""
    return float(value) if np.isfinite(value) else None
