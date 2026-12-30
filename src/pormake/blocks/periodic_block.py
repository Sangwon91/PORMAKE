"""Building blocks that repeat in space: rods and sheets.

Many frameworks contain inorganic units without an end, such as the metal
oxide chains of MOF-74 and MIL-53 or the layers of a pillared-layer MOF. A
:class:`PeriodicBlock` is one period of such a unit. It is the counterpart
of :class:`~pormake.blocks.building_block.BuildingBlock`: its ``X`` atoms mark the
connection points in the same way, but it also has one (rod) or two (sheet)
lattice vectors. :mod:`~pormake.rods_sheets.periodic_builder` joins these blocks.

Blocks are read from the extended XYZ format, with the bond list that all
building block files of the package may have at the end::

    34
    Lattice="0 0 0 0 0 0 0 0 6.63" pbc="F F T" source="where it is from"
    Al   0.0000  0.0000  0.0000
    ...
    X    1.2345  2.3456  0.0000
       0    1 S

``pbc`` tells rods (``"F F T"``, repeating along the third lattice vector)
from sheets (``"T T F"``, repeating along the first two). Vectors along
which a block does not repeat are ignored. A bond may reach into the next
period; it joins the nearest images, and a pair of atoms joined through two
different images is listed twice.
"""

import copy
import itertools
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn, Self, override

import ase
import ase.neighborlist
import ase.visualize
import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.io.extxyz import key_val_dict_to_str
from numpy.typing import ArrayLike, NDArray

from ..platform.ase_values import cell_of
from ..platform.cif import Bond
from ..platform.input_checks import (
    check_atoms,
    check_positions,
    check_type,
    read_block_bonds,
    read_bonds,
    read_turn,
)
from . import bond_checks
from .block_file import (
    read_building_block_xyz,
    read_lattice,
    write_building_block_xyz,
)
from .building_block import BuildingBlock, Caps, number_caps
from .metals import MAX_METAL_BOND, METAL_BOND_SCALE, METAL_LIKE, is_metal
from .partners import PARTNERS, remember, surroundings

# Atoms closer than this multiple of their covalent radii are bonded, unless
# the bonds are given.
BOND_SCALE = 1.2

# Atoms of one block are at the same place if they agree this well (angstrom).
SAME_PLACE = 0.05

# Elements whose bonds do not rearrange under the conditions of a synthesis.
# Metal centers and amines do, and therefore adopt either hand.
_STABLE_CENTERS = [atomic_numbers[symbol] for symbol in ("C", "Si", "P", "S")]
# Bonds to these do rearrange: an oxygen atom of a phosphonate can let go of
# one metal atom and take another, and then changes places with its neighbors.
_METALS = [
    atomic_numbers[symbol]
    for symbol in METAL_LIKE
    if atomic_numbers[symbol] not in _STABLE_CENTERS
]

_ROD = (False, False, True)
_SHEET = (True, True, False)

#: What a net is made of: a molecule, or a rod or sheet that goes on through the crystal.
type Block = BuildingBlock | PeriodicBlock


class PeriodicBlock:
    """One period of a rod or a sheet with its connection points.

    Rods run along z. Sheets lie in the xy plane, with their first lattice
    vector along x. Files may use any orientation; it is changed on reading.

    Parameters
    ----------
    bb_file : str or pathlib.Path
        Extended XYZ file, see the module documentation.

    Attributes
    ----------
    atoms : ase.Atoms
        The atoms of one period including the ``X`` atoms. ``atoms.cell``
        has zero vectors along the directions without repetition, and
        ``atoms.info`` holds the other entries of the file header.
    name : str
        Name of the block, taken from the file name.
    connection_point_indices : numpy.ndarray of int
        Indices of the ``X`` atoms.
    bonds : numpy.ndarray of int, shape (n_bonds, 2)
        Bonded pairs of atoms.
    bond_types : list of str
        Type of each bond.
    bond_vectors : numpy.ndarray of shape (n_bonds, 3)
        Vector from the first to the second atom of each bond.
    replaces : PeriodicBlock or None
        The rod or sheet that this block replaces, set by
        :mod:`pormake.assembly.capping`.
    caps : Caps or None
        The caps on the ends that the missing block has left.

    Raises
    ------
    ValueError
        If the file does not describe a rod or a sheet, or a connection
        point is not bonded to exactly one atom.
    """

    replaces: "PeriodicBlock | None" = None
    caps: Caps | None = None
    #: Each connection point of a rod or sheet stands for one bond.
    has_several_bonds = False

    def __init__(self, bb_file: str | Path) -> None:
        """Read a block from an extended XYZ file."""
        path = Path(bb_file)
        atoms = read_building_block_xyz(path)
        with path.open(encoding="utf-8") as file:
            next(file)
            lattice, pbc, header = read_lattice(next(file), path.stem)

        bonds, bond_types = atoms.info["bonds"], atoms.info["bond_types"]
        atoms.info = {
            key: value
            for key, value in header.items()
            if key not in ("Lattice", "pbc", "Properties", PARTNERS)
        }
        atoms.set_cell(lattice)
        atoms.set_pbc(pbc)
        self._set(path.stem, atoms, bonds, bond_types)

    @classmethod
    def from_atoms(
        cls,
        atoms: ase.Atoms,
        name: str,
        bonds: ArrayLike | None = None,
        bond_types: Sequence[str] | None = None,
        *,
        may_be_open: bool = False,
        as_it_lies: bool = False,
        bond_images: ArrayLike | None = None,
    ) -> Self:
        """Make a block from atoms instead of a file.

        Parameters
        ----------
        atoms : ase.Atoms
            One period. ``atoms.pbc`` tells rods from sheets as in a file.
        name : str
            Name of the block.
        bonds : array_like of int, shape (n_bonds, 2), optional
            Bonded pairs. Found from the distances if omitted.
        bond_types : list of str, optional
            Type of each bond, single bonds if omitted. As for
            :meth:`BuildingBlock.from_atoms`.
        may_be_open : bool, optional
            Whether a connection point may have no atom. Such a block can only
            take the place of a missing one.
        as_it_lies : bool, optional
            Whether to keep the rod or sheet in its current orientation, used
            for blocks already placed in a framework. By default it is aligned
            with the coordinate axes.
        bond_images : array_like of int, optional
            Translation of the second atom in each given bond, in periods of
            the rod or sheet. Give one column for rods and two for sheets.
            By default the nearest images are used, as in an XYZ file.

        Returns
        -------
        PeriodicBlock
            The block.
        """
        check_atoms(atoms)
        block = cls.__new__(cls)
        block._set(
            name,
            atoms.copy(),
            bonds,
            bond_types,
            may_be_open,
            as_it_lies,
            bond_images,
        )
        return block

    def _set(
        self,
        name: str,
        atoms: ase.Atoms,
        bonds: ArrayLike | None,
        bond_types: Sequence[str] | None,
        may_be_open: bool = False,
        as_it_lies: bool = False,
        images: ArrayLike | None = None,
    ) -> None:
        """Bring ``atoms`` into the standard orientation and find bonds."""
        self.name = name
        if tuple(atoms.pbc) not in (_ROD, _SHEET):
            raise ValueError(
                f"{name}: pbc must be 'F F T' for a rod or 'T T F' for a "
                f"sheet, not {atoms.pbc.tolist()}"
            )
        check_positions(atoms.positions, name)
        lattice = atoms.cell.array[atoms.pbc]
        if np.linalg.matrix_rank(lattice, tol=1e-3) < len(lattice):
            raise ValueError(f"{name}: the lattice vectors vanish or coincide")
        if as_it_lies:
            pass
        elif atoms.pbc[2]:
            atoms.rotate(lattice[0], "z", rotate_cell=True)
        else:
            atoms.rotate(np.cross(*lattice), "z", rotate_cell=True)
            atoms.rotate(cell_of(atoms)[0], "x", rotate_cell=True)
        cell = atoms.cell.array.copy()
        cell[~atoms.pbc] = 0.0
        # Components that vanish by orientation should not carry noise.
        cell[np.abs(cell) < 1e-9] = 0.0
        atoms.set_cell(cell)
        self.atoms = atoms

        self.connection_point_indices = np.flatnonzero(atoms.symbols == "X")
        if bonds is None:
            if images is not None:
                raise ValueError("bond images need an explicit list of bonds")
            bonds = _find_bonds(atoms)
        pairs, types = read_block_bonds(bonds, bond_types, len(atoms), name)
        self.bonds, self.bond_types = pairs, types
        if images is None:
            self.bond_vectors = _nearest_images(atoms, pairs)
        else:
            self.bond_vectors = bond_checks.given_vectors(atoms, pairs, images)
        bond_checks.warn_about_unbonded_atoms(name, atoms, pairs)
        bond_checks.warn_about_long_bonds(name, atoms, pairs, self.bond_vectors)
        for point in self.connection_point_indices:
            n = np.count_nonzero(self.bonds == point)
            if n != 1 and not (may_be_open and n == 0):
                raise ValueError(
                    f"{name}: connection point {point} has {n} bonds, not 1"
                )

    @property
    def periodicity(self) -> int:
        """int: Number of directions of repetition, 1 (rod) or 2 (sheet)."""
        return int(self.atoms.pbc.sum())

    @property
    def lattice(self) -> NDArray[np.float64]:
        """numpy.ndarray of shape (periodicity, 3): The lattice vectors."""
        lattice: NDArray[np.float64] = self.atoms.cell.array[self.atoms.pbc]
        return lattice

    @property
    def parts(self) -> NDArray[np.int64]:
        """numpy.ndarray of int: 0 for every atom, as a block is one part.

        Each cap replacing a missing block forms its own part.
        """
        return number_caps(self.atoms.numbers, self.caps)

    @property
    def n_atoms(self) -> int:
        """int: Number of atoms in one period, including ``X`` atoms."""
        return len(self.atoms)

    @property
    def n_connection_points(self) -> int:
        """int: Number of connection points in one period."""
        return len(self.connection_point_indices)

    @property
    def connection_points(self) -> NDArray[np.float64]:
        """numpy.ndarray of shape (n, 3): Positions of the ``X`` atoms."""
        points: NDArray[np.float64]
        points = self.atoms.positions[self.connection_point_indices]
        return points

    @property
    def anchors(self) -> NDArray[np.int64]:
        """Atom bonded to each connection point, or -1 for open ends.

        Only a block that replaces a missing block has open ends.

        Returns
        -------
        numpy.ndarray of int, shape (n_connection_points,)
            In the order of ``connection_point_indices``.
        """
        return self.find_anchors()[0]

    @property
    def open_ends(self) -> NDArray[np.int64]:
        """numpy.ndarray of int: Connection points without an atom."""
        return np.flatnonzero(self.anchors < 0)

    def find_anchors(self) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Return the atom bonded to each connection point and the vector to it.

        Returns
        -------
        anchors : numpy.ndarray of int, shape (n_connection_points,)
            See :attr:`anchors`.
        vectors : numpy.ndarray of shape (n_connection_points, 3)
            From every connection point to its atom, which may lie in the next
            period. Zero where there is none.
        """
        points = self.connection_point_indices
        anchors = np.full(len(points), -1)
        vectors = np.zeros((len(points), 3))
        for pairs, sign in ((self.bonds, 1.0), (self.bonds[:, ::-1], -1.0)):
            bond, k = np.nonzero(pairs[:, :1] == points)
            anchors[k] = pairs[bond, 1]
            vectors[k] = sign * self.bond_vectors[bond]
        return anchors, vectors

    @property
    def stereocenters(self) -> NDArray[np.int64]:
        """numpy.ndarray of int: Atoms that determine the handedness.

        These are C, Si, P and S atoms with four different substituents.
        Substituents count as different if their atoms or the way they are
        joined differ, but not if only their bonds to metal atoms do: the
        oxygen atoms of a phosphonate or a silicate are all alike. Other
        origins of a stable handedness, such as hindered axes, are not found.
        """
        is_metal = np.isin(self.atoms.numbers, _METALS)
        neighbors: list[list[int]] = [[] for _ in range(self.n_atoms)]
        bonded: list[list[int]] = [[] for _ in range(self.n_atoms)]
        for i, j in self.bonds.tolist():
            neighbors[i].append(j)
            neighbors[j].append(i)
            if not is_metal[[i, j]].any():
                bonded[i].append(j)
                bonded[j].append(i)
        # Atoms that differ in their surroundings, looking further each time.
        kinds = self.atoms.numbers.tolist()
        while True:
            seen = [
                (kinds[i], tuple(sorted(kinds[j] for j in bonded[i])))
                for i in range(self.n_atoms)
            ]
            number = {kind: k for k, kind in enumerate(sorted(set(seen)))}
            if len(number) == len(set(kinds)):
                break
            kinds = [number[kind] for kind in seen]
        return np.array(
            [
                i
                for i, near in enumerate(neighbors)
                if self.atoms.numbers[i] in _STABLE_CENTERS
                and len(near) == len({kinds[j] for j in near}) == 4
            ],
            dtype=int,
        )

    @property
    def is_chiral(self) -> bool:
        """bool: Whether the block differs from its mirror image."""
        if self.periodicity == 2:
            return not any(
                self.transformed(matrix).coincides_with(self)
                for matrix in sheet_symmetries(self.lattice)
                if np.linalg.det(matrix) < 0
            )

        # The axis of a rod passes through the mean of its atoms. An atom far
        # from it tells by which angle a mirror image has to be turned.
        flat = self.atoms.positions[:, :2]
        flat = flat - flat.mean(axis=0)
        radii = np.linalg.norm(flat, axis=1)
        far = np.argmax(radii)
        targets = np.flatnonzero(
            (self.atoms.numbers == self.atoms.numbers[far])
            & (radii > radii[far] - SAME_PLACE)
        )
        azimuths = np.arctan2(flat[:, 1], flat[:, 0])
        # Mirrored in the xz plane, and in the xy plane.
        for signs, start in (
            ((1, -1, 1), -azimuths[far]),
            ((1, 1, -1), azimuths[far]),
        ):
            for angle in azimuths[targets] - start:
                turned = self.transformed(np.diag(signs) @ rotation(angle))
                if turned.coincides_with(self):
                    return False
        return True

    def coincides_with(self, other: "PeriodicBlock") -> bool:
        """Return whether a block with the same lattice differs only by a shift."""
        check_type(other, PeriodicBlock, "a rod or a sheet")
        if self.atoms.numbers.tolist() != other.atoms.numbers.tolist():
            return False
        numbers = self.atoms.numbers
        kinds, counts = np.unique(numbers, return_counts=True)
        rare = np.flatnonzero(numbers == kinds[np.argmin(counts)])
        inverse = np.linalg.pinv(self.lattice)
        # A shift must match every element separately. Most turns of a
        # long rod already disagree on its few least common atoms.
        groups = [
            np.flatnonzero(numbers == kinds[i]) for i in np.argsort(counts)
        ]
        for k in rare:
            shift = other.atoms.positions[rare[0]] - self.atoms.positions[k]
            for group in groups:
                offsets = (
                    self.atoms.positions[group, np.newaxis]
                    + shift
                    - other.atoms.positions[group]
                )
                offsets -= np.rint(offsets @ inverse) @ self.lattice
                if (
                    np.linalg.norm(offsets, axis=-1).min(axis=1).max()
                    >= SAME_PLACE
                ):
                    break
            else:
                return True
        return False

    def copy(self) -> Self:
        """Return an independent copy.

        Returns
        -------
        PeriodicBlock
            A deep copy.
        """
        return copy.deepcopy(self)

    def transformed(
        self,
        matrix: NDArray[np.float64] | Sequence[Sequence[float]],
        shift: ArrayLike = (0.0, 0.0, 0.0),
    ) -> Self:
        """Return the block after a rotation or reflection and a shift.

        Parameters
        ----------
        matrix : array_like of shape (3, 3)
            Orthogonal matrix, applied to row vectors from the right.
        shift : array_like of shape (3,), optional
            Translation applied afterwards.

        Returns
        -------
        PeriodicBlock
            The transformed block, with its lattice vectors transformed
            accordingly.

        Raises
        ------
        ValueError
            If the matrix would stretch the block.
        """
        matrix = read_turn(matrix)
        block = self.copy()
        block.atoms.set_positions(
            self.atoms.positions @ matrix + np.asarray(shift)
        )
        block.atoms.set_cell(self.atoms.cell.array @ matrix)
        block.bond_vectors = self.bond_vectors @ matrix
        return block

    def fitted(
        self, repeats: Sequence[int], lattice: ArrayLike
    ) -> "PeriodicBlock":
        """Return several periods as one block, stretched to a lattice.

        Parameters
        ----------
        repeats : sequence of int
            Number of periods to join along each lattice vector.
        lattice : array_like of shape (periodicity, 3)
            New lattice vectors, which have to span the same line or plane.
            The atoms keep their fractional coordinates along them.

        Returns
        -------
        PeriodicBlock
            The larger block.
        """
        shifts = np.array(list(itertools.product(*map(range, repeats))))
        lattice = np.asarray(lattice, dtype=float)
        # Maps each old lattice vector to the new one, and what is
        # perpendicular to all of them to itself.
        old = self.lattice * np.array(repeats)[:, np.newaxis]
        strain = np.eye(3) + np.linalg.pinv(old) @ (lattice - old)

        n, copies = self.n_atoms, len(shifts)
        offsets = self.bond_vectors - (
            self.atoms.positions[self.bonds[:, 1]]
            - self.atoms.positions[self.bonds[:, 0]]
        )
        images = np.rint(offsets @ np.linalg.pinv(self.lattice)).astype(int)

        atoms = ase.Atoms(
            numbers=np.tile(self.atoms.numbers, copies),
            charges=np.tile(self.atoms.get_initial_charges(), copies),
            positions=(
                (self.atoms.positions + (shifts @ self.lattice)[:, np.newaxis])
                @ strain
            ).reshape(-1, 3),
            pbc=self.atoms.pbc,
            info=self.atoms.info,
        )
        if PARTNERS in self.atoms.arrays:
            atoms.new_array(
                PARTNERS, np.tile(self.atoms.arrays[PARTNERS], copies)
            )
        cell = np.zeros((3, 3))
        cell[self.atoms.pbc] = lattice
        atoms.set_cell(cell)

        strides = np.cumprod([1, *repeats[:0:-1]])[::-1]
        bonds = [
            np.column_stack(
                [
                    self.bonds[:, 0] + n * k,
                    self.bonds[:, 1]
                    + n * (((shift + images) % repeats) @ strides),
                ]
            )
            for k, shift in enumerate(shifts)
        ]

        block = PeriodicBlock.__new__(PeriodicBlock)
        block.name = self.name
        block.caps = self.caps and self.caps.repeated(copies)
        block.atoms = atoms
        block.connection_point_indices = np.flatnonzero(atoms.symbols == "X")
        block.bonds = np.concatenate(bonds)
        block.bond_types = self.bond_types * copies
        block.bond_vectors = np.tile(self.bond_vectors @ strain, (copies, 1))
        return block

    def write(self, filename: str | Path) -> None:
        """Write the block to a file that :class:`PeriodicBlock` reads.

        Parameters
        ----------
        filename : str or pathlib.Path
            Output path, by convention ending in ``.xyz``.
        """
        numbers = " ".join(f"{v:.6g}" for v in self.atoms.cell.array.ravel())
        pbc = " ".join("FT"[int(p)] for p in self.atoms.pbc)
        header = [f'Lattice="{numbers}" pbc="{pbc}"']
        if self.atoms.info:
            header.append(key_val_dict_to_str(self.atoms.info))
        write_building_block_xyz(
            filename, self.atoms, self.bonds, self.bond_types, " ".join(header)
        )

    def view(self, *args: Any, **kwargs: Any) -> None:
        """Open the block in the ASE viewer; arguments are passed on."""
        ase.visualize.view(self.atoms, *args, **kwargs)

    def __getattr__(self, name: str) -> NoReturn:
        """Explain why a rod or sheet lacks what a finite block has."""
        if not name.startswith("_") and hasattr(BuildingBlock, name):
            raise AttributeError(
                f"{self.name} is a periodic block and has no '{name}'; only "
                "PeriodicBuilder can build with rods and sheets"
            )
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    @override
    def __repr__(self) -> str:
        """Return the name, the kind and the number of connection points."""
        kind = {1: "rod", 2: "sheet"}[self.periodicity]
        return (
            f"PeriodicBlock: {self.name} ({kind}), "
            f"# of connection points: {self.n_connection_points}"
        )


def check_block(given: object) -> None:
    """Refuse what is no building block, such as the name of one.

    Raises
    ------
    TypeError
        If it is something else than a building block, a rod or a sheet.
    """
    check_type(
        given,
        (BuildingBlock, PeriodicBlock),
        'a building block, such as Database().get_bb("N16")',
    )


def nearest(numbers: ArrayLike) -> NDArray[np.int64]:
    """Round to the nearest integers.

    Halves are rounded down, and numbers that miss them by rounding errors,
    too. Blocks with symmetry are often half a period apart.
    """
    shifted: NDArray[np.float64] = np.asarray(numbers) - 0.5 - 1e-6
    return np.ceil(shifted).astype(int)


def rotation(angle: float) -> NDArray[np.float64]:
    """Return the matrix that turns row vectors about z by an angle."""
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]])


def sheet_symmetries(
    lattice: NDArray[np.float64],
) -> Iterator[NDArray[np.float64]]:
    """Yield all rotations and reflections that keep the lattice of a sheet.

    Parameters
    ----------
    lattice : numpy.ndarray of shape (2, 3)
        Lattice vectors in the xy plane.

    Yields
    ------
    numpy.ndarray of shape (3, 3)
        Orthogonal matrix, applied to row vectors from the right. Each comes
        with and without turning the sheet upside down.
    """
    flat = lattice[:, :2]
    metric = flat @ flat.T
    for entries in itertools.product((1, 0, -1), repeat=4):
        w = np.array(entries).reshape(2, 2)
        if np.abs(w @ metric @ w.T - metric).max() > 1e-3 * metric.max():
            continue
        # Remove the tiny strain allowed by the tolerance.
        u, _, vt = np.linalg.svd(np.linalg.inv(flat) @ w @ flat)
        for up in (1.0, -1.0):
            matrix = np.diag([0.0, 0.0, up])
            matrix[:2, :2] = u @ vt
            yield matrix


def is_periodic_file(path: str | Path) -> bool:
    """Return whether a building block file describes a rod or a sheet.

    Parameters
    ----------
    path : str or pathlib.Path
        A building block file in the XYZ format.

    Returns
    -------
    bool
        True if the header has a lattice and says that the block repeats along
        some of its vectors, but not along all.
    """
    with Path(path).open(encoding="utf-8") as file:
        next(file, "")
        line = next(file, "")
    if "Lattice=" not in line:
        return False
    _, pbc, _ = read_lattice(line, Path(path).stem)
    return tuple(pbc.tolist()) in (_ROD, _SHEET)


def _find_bonds(atoms: ase.Atoms) -> NDArray[np.int64]:
    """Return the bonded pairs of a periodic structure from its distances.

    Connection points are not bonded to each other. A pair joined through
    several images is listed once for each.
    """
    radii = covalent_radii.copy()
    radii[atomic_numbers["X"]] = 0.45
    first, second, shifts = ase.neighborlist.neighbor_list(
        "ijS", atoms, BOND_SCALE * radii[atoms.numbers]
    )
    bonds = [
        (i, j)
        for i, j, shift in zip(first, second, shifts.tolist(), strict=True)
        if (i < j or (i == j and shift > [0, 0, 0]))
        and not atoms.numbers[i] == atoms.numbers[j] == 0
    ]
    return np.array(sorted(bonds), dtype=int).reshape(-1, 2)


def _nearest_images(
    atoms: ase.Atoms, bonds: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Return the vector of every bond.

    A pair that is listed several times takes its nearest images in turn.
    """
    lattice = atoms.cell.array[atoms.pbc]
    shifts = np.array(
        list(itertools.product(range(-2, 3), repeat=len(lattice)))
    )
    offsets = shifts @ lattice
    vectors = np.zeros((len(bonds), 3))
    rank: defaultdict[tuple[int, int], int] = defaultdict(int)
    for n, (i, j) in enumerate(bonds.tolist()):
        delta = atoms.positions[j] - atoms.positions[i]
        home = nearest(delta @ np.linalg.pinv(lattice))
        images = delta - home @ lattice + offsets
        if i == j:
            # The images s and -s of an atom describe the same bond.
            images = np.array(
                [
                    offset
                    for shift, offset in zip(
                        shifts.tolist(), offsets, strict=True
                    )
                    if shift > [0] * len(lattice)
                ]
            )
        # Rounding keeps the choice between equal images free of noise.
        order = np.argsort(
            np.linalg.norm(images, axis=1).round(6), kind="stable"
        )
        pair = (min(i, j), max(i, j))
        vectors[n] = images[order[rank[pair]]]
        rank[pair] += 1
    return vectors


def find_bonds(crystal: ase.Atoms) -> list[Bond]:
    """Return the bonds of a crystal, among which ``cut_blocks`` can cut.

    Atoms are bonded if they are closer than 1.2 times the sum of their
    covalent radii. For two metal atoms the limit is 1.1 times the sum
    and at most 3.4 angstrom.

    Parameters
    ----------
    crystal : ase.Atoms
        A periodic structure with all atoms of the unit cell.

    Returns
    -------
    list of pormake.platform.cif.Bond
        Every bond once. Two atoms may be bonded through several images.
    """
    bonds = []
    for i, j, shift, vector in _neighbors(crystal):
        image = tuple(shift.tolist())
        if i < j or (i == j and image > (0, 0, 0)):
            bonds.append(Bond(i, j, float(np.linalg.norm(vector)), image))
    return bonds


def _neighbors(
    crystal: ase.Atoms,
) -> Iterator[tuple[int, int, NDArray[np.int64], NDArray[np.float64]]]:
    """Yield both atoms of each bond, the shift of the second, the vector.

    Every bond comes in both directions.
    """
    first, second, shifts, vectors = ase.neighborlist.neighbor_list(
        "ijSD", crystal, BOND_SCALE * covalent_radii[crystal.numbers]
    )
    metal = [is_metal(n) for n in crystal.numbers.tolist()]
    radii = covalent_radii[crystal.numbers]
    for i, j, shift, vector in zip(
        first.tolist(), second.tolist(), shifts, vectors, strict=True
    ):
        if metal[i] and metal[j]:
            limit = min(
                MAX_METAL_BOND, METAL_BOND_SCALE * (radii[i] + radii[j])
            )
            if np.linalg.norm(vector) > limit:
                continue
        yield i, j, shift, vector


def cut_blocks(
    crystal: ase.Atoms,
    cuts: Iterable[Iterable[int]],
    names: Sequence[str] | None = None,
) -> list[PeriodicBlock | BuildingBlock]:
    """Cut a crystal into rods, sheets and finite blocks.

    This is how a block is made from a published structure: list the bonds
    between the units, and every unit comes out with connection points at the
    middle of the bonds that were cut. Inspect the pairs with ``find_bonds``
    in this module. This distance rule does not check for bridging donors
    or use the other chemical checks of ``decompose``.

    Parameters
    ----------
    crystal : ase.Atoms
        An ordered periodic structure with all atoms of the unit cell.
    cuts : iterable of (int, int)
        Pairs of bonded atoms to separate, through every image in which they
        are bonded.
    names : sequence of str, optional
        Names of the units, in the order of their first atoms. By default
        ``"block0"``, ``"block1"`` and so on.

    Returns
    -------
    list of PeriodicBlock or BuildingBlock
        All units of the unit cell, equivalent ones included. Finite units
        are ordinary building blocks and can be used as linkers.

    Raises
    ------
    ValueError
        If a cut is not a bond, a unit repeats in all three directions, or
        ``names`` are not as many as the units.

    Examples
    --------
    The rods and linkers of MIL-53, by cutting between each carboxylate and its
    benzene ring:

    >>> import ase.io
    >>> import pormake as pm
    >>> from ase.neighborlist import neighbor_list
    >>> crystal = ase.io.read("MIL-53-Cr.cif")
    >>> carbon, _ = neighbor_list("ij", crystal, {("C", "O"): 1.5})
    >>> carboxylates = {i for i in carbon if crystal[i].symbol == "C"}
    >>> cuts = [
    ...     (i, j)
    ...     for i, j in zip(*neighbor_list("ij", crystal, {("C", "C"): 1.7}))
    ...     if i in carboxylates and j not in carboxylates
    ... ]
    >>> rod, *_, linker = pm.cut_blocks(crystal, cuts)
    >>> rod
    PeriodicBlock: block0 (rod), # of connection points: 4
    >>> linker
    BuildingBlock: block5, # of connection points: 2
    """
    check_atoms(crystal)
    neighbors = list(_neighbors(crystal))
    pairs = read_bonds([tuple(cut) for cut in cuts], len(crystal), "cuts")
    separated = {frozenset(pair) for pair in pairs.tolist()}
    bonded = {frozenset((i, j)) for i, j, _, _ in neighbors}
    if separated - bonded:
        raise ValueError(
            f"not bonded: {sorted(sorted(pair) for pair in separated - bonded)}"
        )

    kept: defaultdict[int, list[tuple[int, NDArray[np.int64]]]] = defaultdict(
        list
    )
    ends: defaultdict[int, list[NDArray[np.float64]]] = defaultdict(list)
    partners: defaultdict[int, list[int]] = defaultdict(list)
    for i, j, shift, vector in neighbors:
        if frozenset((i, j)) in separated:
            ends[i].append(vector)
            partners[i].append(j)
        else:
            kept[i].append((j, shift))

    symbols = crystal.get_chemical_symbols()
    kinds = [
        surroundings(s, (symbols[j] for j, _ in kept[i]))
        for i, s in enumerate(symbols)
    ]
    unfolded: list[tuple[dict[int, NDArray[np.int64]], NDArray[np.int64]]] = []
    seen: set[int] = set()
    for start in range(len(crystal)):
        if start not in seen:
            unfolded.append(_unfold(start, kept))
            seen |= set(unfolded[-1][0])
    if names is None:
        names = [f"block{k}" for k in range(len(unfolded))]
    if isinstance(names, str) or len(names) != len(unfolded):
        raise ValueError(
            f"names must be a list of {len(unfolded)} names, one for each "
            f"unit, not {names!r}"
        )
    units: list[PeriodicBlock | BuildingBlock] = []
    for name, (cells, periods) in zip(names, unfolded, strict=True):
        block = _unit(name, crystal, cells, periods, kept, ends)
        pairs = (
            (kinds[i], kinds[j]) for i in sorted(cells) for j in partners[i]
        )
        remember(block.atoms, ((p, a, b) for p, (a, b) in enumerate(pairs)))
        units.append(block)
    return units


def _unfold(
    start: int, bonded: Mapping[int, list[tuple[int, NDArray[np.int64]]]]
) -> tuple[dict[int, NDArray[np.int64]], NDArray[np.int64]]:
    """Collect the atoms connected to one atom, following its bonds.

    Returns
    -------
    cells : dict
        For every atom, the lattice translation of the copy that is reached
        first.
    periods : numpy.ndarray of int, shape (n, 3)
        Translations between two copies of an atom in the same unit.
    """
    cells = {start: np.zeros(3, dtype=int)}
    periods = {(0, 0, 0)}
    queue = [start]
    for i in queue:
        for j, shift in bonded[i]:
            cell = cells[i] + shift
            if j not in cells:
                cells[j] = cell
                queue.append(j)
            else:
                periods.add(tuple((cell - cells[j]).tolist()))
    return cells, np.array(sorted(periods))


def _unit(
    name: str,
    crystal: ase.Atoms,
    cells: dict[int, NDArray[np.int64]],
    periods: NDArray[np.int64],
    kept: Mapping[int, list[tuple[int, NDArray[np.int64]]]],
    ends: Mapping[int, list[NDArray[np.float64]]],
) -> PeriodicBlock | BuildingBlock:
    """Return one connected unit of a crystal with its connection points."""
    dimension = np.linalg.matrix_rank(periods)
    if dimension == 3:
        raise ValueError(
            f"{name} still repeats in all three directions; cut more bonds"
        )
    members = sorted(cells)
    place = np.array([cells[i] for i in members]) @ crystal.cell.array
    positions = crystal.positions[members] + place
    points = [
        position + vector / 2
        for i, position in zip(members, positions, strict=True)
        for vector in ends[i]
    ]
    atoms = ase.Atoms(
        [crystal[i].symbol for i in members] + ["X"] * len(points),
        positions=np.vstack([positions, *points]),
        info=dict(crystal.info),
    )
    # Keep exactly the uncut bonds. Guessing them again in a rod or sheet
    # could join nearby metals or reconnect a pair that the user cut.
    index = {i: k for k, i in enumerate(members)}
    bonds = [
        (index[i], index[j])
        for i in members
        for j, shift in kept[i]
        if i < j or (i == j and shift.tolist() > [0, 0, 0])
    ]
    owners = [index[i] for i in members for _ in ends[i]]
    bonds += zip(owners, itertools.count(len(members)), strict=False)
    if dimension == 0:
        return BuildingBlock.from_atoms(atoms, name, bonds)

    translations: NDArray[np.float64] = periods @ cell_of(crystal)
    lattice = _shortest_basis(translations, dimension)
    cell = np.zeros((3, 3))
    pbc = _ROD if dimension == 1 else _SHEET
    cell[list(pbc)] = lattice
    atoms.set_cell(cell)
    atoms.set_pbc(pbc)
    block = PeriodicBlock.from_atoms(atoms, name, sorted(bonds))
    # Put the unit at the origin, where rotations about its axis are easy.
    block.atoms.positions -= np.mean(
        block.connection_points if points else block.atoms.positions, axis=0
    )
    return block


def _shortest_basis(
    vectors: NDArray[np.float64], dimension: int | np.integer
) -> NDArray[np.float64]:
    """Return a short basis of the lattice generated by some translations."""
    while True:
        lengths = np.linalg.norm(vectors, axis=1).round(6)
        # Among equally long vectors, prefer those along +x, then +y, +z.
        order = np.lexsort([*(-vectors.round(6).T[::-1]), lengths])
        basis = np.empty((0, 3))
        for vector in vectors[order]:
            trial = np.vstack([basis, vector])
            if np.linalg.matrix_rank(trial, tol=1e-3) == len(trial):
                basis = trial
            if len(basis) == dimension:
                break
        rest = vectors - np.rint(vectors @ np.linalg.pinv(basis)) @ basis
        rest = rest[np.linalg.norm(rest, axis=1) > 1e-3]
        if len(rest) == 0:
            return basis
        # Some translations lie between the points of this lattice.
        vectors = np.vstack([basis, rest])
