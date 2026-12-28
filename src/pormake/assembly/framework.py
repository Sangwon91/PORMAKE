"""Represent and serialize the final assembled porous framework.

This module defines :class:`Framework`, the terminal product of the
PORMAKE pipeline. After :class:`~pormake.assembly.builder.Builder` has oriented,
scaled, and fused all building blocks, it hands the merged periodic
structure here. The framework couples an :class:`ase.Atoms` object (cell
plus atomic positions and partial charges) with an explicit bond list
and per-bond chemical types, and remembers the build provenance in its
``info`` dictionary. Its main job downstream is to emit a P1 CIF file --
including periodic-image symmetry codes on bonds -- that other
crystallography and simulation tools can read.
"""

import copy
import itertools
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ase.visualize
import numpy as np
from ase.geometry import find_mic
from numpy.typing import ArrayLike, NDArray

from ..platform import cif
from ..platform.ase_values import cell_of
from ..platform.input_checks import (
    check_atoms,
    check_positions,
    check_type,
    read_bond_types,
    read_bonds,
)
from .owners import find_owners

# Above this length (angstrom) a second image of a pair is no bond of its own.
MAX_BOND_LENGTH = 3.5
# Cell translations searched around the minimum image of a bonded pair.
_IMAGE_OFFSETS = list(itertools.product(range(-2, 3), repeat=3))
# Half of the last digit of a fractional coordinate in a CIF file. An atom
# this close to the upper face would be written at 1 instead of 0.
_FACE_TOLERANCE = 5e-6


def _cells(atoms: ase.Atoms) -> NDArray[np.int64]:
    """Return the unit cell in which each atom lies, shape ``(n, 3)``."""
    scaled = atoms.get_scaled_positions(wrap=False)
    cells: NDArray[np.int64] = np.floor(scaled + _FACE_TOLERANCE).astype(int)
    return cells


def _periodic_bonds(
    cell: NDArray[np.float64],
    fractional: NDArray[np.float64],
    pairs: NDArray[np.int64],
    types: Sequence[str],
) -> list[cif.Bond]:
    """Guess the lattice image of each bonded atom pair from distances.

    Needed for bonds given as atom indices only. A pair listed several
    times can be joined through different images (a net with one node per
    cell is bonded to its own copies), so the entries of a pair take the
    nearest images in turn. An image out of bonding range is not used:
    some building blocks simply list a bond twice, and such an entry
    repeats the nearest image.

    Parameters
    ----------
    cell : numpy.ndarray
        Cell vectors, shape ``(3, 3)``.
    fractional : numpy.ndarray
        Fractional coordinates that the images refer to.
    pairs : sequence of tuple of int
        Bonded atom indices.
    types : sequence of str
        Bond type of each pair.

    Returns
    -------
    list of pormake.platform.cif.Bond
        One bond per pair, in the order of ``pairs``.
    """
    entries = defaultdict(list)
    for n, (i, j) in enumerate(pairs):
        entries[min(i, j), max(i, j)].append(n)

    bonds = [cif.Bond(0, 0, 0.0)] * len(pairs)
    for (i, j), members in entries.items():
        delta = fractional[j] - fractional[i]
        if i == j:
            # An atom's own images s and -s describe the same bond.
            images = np.array([s for s in _IMAGE_OFFSETS if s > (0, 0, 0)])
        else:
            images = np.array(_IMAGE_OFFSETS) - np.rint(delta).astype(int)
        lengths = np.linalg.norm((delta + images) @ cell, axis=1)
        # Rounding keeps the choice between equal images independent of noise.
        order = np.argsort(lengths.round(6), kind="stable")
        limit = max(MAX_BOND_LENGTH, 1.2 * lengths[order[0]])

        for rank, n in enumerate(members):
            k = order[rank] if rank < len(order) else order[0]
            if lengths[k] > limit:
                k = order[0]
            a, b = (int(v) for v in pairs[n])
            x, y, z = (images[k] if a == i else -images[k]).tolist()
            bonds[n] = cif.Bond(
                a, b, float(lengths[k]), (x, y, z), types[int(n)]
            )
    return bonds


def _guess_images(
    cell: NDArray[np.float64],
    fractional: NDArray[np.float64],
    bonds: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Return the images of bonds of which only the atoms are known."""
    found = _periodic_bonds(cell, fractional, bonds, ["S"] * len(bonds))
    return np.array([bond.image for bond in found], dtype=int).reshape(-1, 3)


def _shortest_images(
    changes: NDArray[np.float64], cell: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the lattice translations that leave the least of some vectors.

    Rounding does this for all vectors that end up short. In a slanted cell, a longer
    one can be nearer to a translation than to the one that rounding leads to.

    Parameters
    ----------
    changes : numpy.ndarray of shape (n, 3)
        Vectors in fractional coordinates.
    cell : numpy.ndarray of shape (3, 3)
        Cell vectors.

    Returns
    -------
    numpy.ndarray of shape (n, 3)
        Whole numbers.
    """
    images = np.rint(changes)
    left = (changes - images) @ cell
    # No translation is shorter than the least distance between lattice planes.
    between_planes = 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    long = np.linalg.norm(left, axis=1) > between_planes.min() / 2
    if long.any():
        shortest, _ = find_mic(left[long], cell)
        images[long] += np.rint((left[long] - shortest) @ np.linalg.inv(cell))
    return images


def _checked_bonds(
    atoms: ase.Atoms, bonds: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Return the bonds of a framework, and raise an error if it cannot have them."""
    owner = "this framework"
    check_positions(atoms.positions, owner)
    cell = cell_of(atoms)
    if np.linalg.matrix_rank(cell) < 3:
        raise ValueError(
            f"{owner}: the cell has no volume, its vectors are {cell.tolist()}"
        )
    return read_bonds(
        bonds,
        len(atoms),
        owner,
        "After removing atoms, remove their entries of bonds and "
        "bond_types too, and number the atoms of the others anew.",
    )


class Framework:
    """Hold a fully assembled periodic framework and write it to CIF.

    :meth:`pormake.Builder.build` and :meth:`pormake.PeriodicBuilder.build` return
    one, and :func:`pormake.interpenetrate` and :func:`pormake.stack_layers` make
    another from it. Bundles the geometry, bonding, and build metadata produced at the
    end of an assembly run into one object so the result can be
    inspected, visualized, and serialized. Bonds are tracked explicitly
    (rather than re-derived from distances) because the builder knows
    exactly which atoms were fused when the "X" connection points were
    removed, which a distance-based guess could get wrong.

    Parameters
    ----------
    atoms : ase.Atoms
        Atoms of the assembled framework, carrying the unit cell,
        periodic boundary conditions, and per-atom partial charges.
    bonds : numpy.ndarray
        Integer array of shape ``(n_bonds, 2)`` listing bonded atom
        index pairs.
    bond_types : list of str
        Chemical bond type label for each entry in ``bonds`` (e.g.
        ``"S"`` for single).
    info : dict
        Build provenance: the (scaled) ``topology``, the list of
        ``located_bbs`` (both are needed for :attr:`atom_slots`), the chosen ``permutations``, the scaler's
        ``relax_obj`` value, and the ``max_rmsd``/``mean_rmsd`` of the
        node placements. Used when writing CIF comments.
    wrap : bool, optional
        If ``True`` (default), fold atoms into the unit cell via
        :meth:`wrap` on construction.
    bond_images : array_like of int, shape (n_bonds, 3), optional
        For each bond from atom ``i`` to atom ``j``, the lattice translation
        of the copy of ``j`` it leads to, for ``atoms`` as given. Without
        it the nearest copies are assumed when writing a CIF file, which is
        wrong for a bond stretched beyond half of the cell.

    Attributes
    ----------
    atoms : ase.Atoms
        A copy of the input atoms (possibly wrapped).
    bonds : numpy.ndarray
        A copy of the input bond pairs.
    bond_types : list of str
        A deep copy of the input bond type labels.
    info : dict
        A deep copy of the input build metadata.

    Notes
    -----
    Atoms, bonds, and bond types may be edited, for example to copy in
    coordinates from a geometry optimization. See :attr:`bond_images` for how
    bonds then resolve their periodic images.

    Examples
    --------
    >>> import pormake as pm
    >>> database = pm.Database()
    >>> framework = pm.Builder().build_by_type(
    ...     database.get_topo("tbo"),
    ...     {0: database.get_bb("N10"), 1: database.get_bb("N409")},
    ... )
    >>> framework.atoms.get_chemical_formula()
    'C288H96Cu48O192'
    >>> print(f"{framework.info['max_rmsd']:.2f}")
    0.01
    >>> framework.write_cif("HKUST-1.cif")
    """

    # The bonds and, in fractional coordinates, the vectors between their atoms
    # when the images were given, and how many atoms there were. Frameworks
    # pickled by version 0.2 lack them.
    _imaged_bonds: NDArray[np.int64] | None = None
    _bond_vectors: NDArray[np.float64] | None = None
    _n_imaged_atoms: int | None = None

    def __init__(
        self,
        atoms: ase.Atoms,
        bonds: NDArray[np.int64],
        bond_types: list[str],
        info: dict[str, Any],
        wrap: bool = True,
        bond_images: ArrayLike | None = None,
    ) -> None:
        """Store copies of the geometry, bonds, and metadata."""
        check_atoms(atoms)
        # Save data to attributes.
        self.atoms = atoms.copy()
        self.bonds = np.array(bonds)
        self.bond_types = [*bond_types]
        self.info = copy.deepcopy(info)
        self._keep_images(bond_images)

        if wrap:
            self.wrap()

    @property
    def bond_images(self) -> NDArray[np.int64] | None:
        """Lattice translations of the bonds, shape ``(n_bonds, 3)``, or None.

        They belong to the current ``atoms`` and ``bonds``. Atoms may have been
        moved, shifted together or folded into the cell by another program: each
        bond keeps the periodic image whose bond vector changed least. A bond
        added after the images were set connects to the nearest periodic image,
        as do all bonds after atoms are added or removed. Assign an array if
        that is wrong. ``None`` means that no images were given.

        Raises
        ------
        ValueError
            If ``bonds`` names an atom that does not exist, or an atom has no
            position. After removing atoms, remove their bonds as well and
            number the others anew.
        """
        if self._bond_vectors is None:
            return None
        return self._images(self.atoms.get_scaled_positions(wrap=False))

    @bond_images.setter
    def bond_images(self, images: NDArray[np.int64] | None) -> None:
        self._keep_images(images)

    def _keep_images(self, images: ArrayLike | None) -> None:
        """Remember the images of the bonds with the vectors that they make."""
        if images is None:
            self._imaged_bonds = self._bond_vectors = None
            return
        images = np.array(images)
        if not images.size:
            images = np.zeros((0, 3), dtype=int)
        if images.shape[1:] != (3,) or not np.issubdtype(
            images.dtype, np.integer
        ):
            raise ValueError(
                "bond images must be three whole numbers for each bond, not "
                f"an array of shape {images.shape} and type {images.dtype}"
            )
        if len(images) != len(self.bonds):
            raise ValueError(
                f"{len(images)} bond images were given for "
                f"{len(self.bonds)} bonds"
            )
        bonds = _checked_bonds(self.atoms, self.bonds)
        i, j = bonds.T
        if (to_itself := np.flatnonzero((i == j) & ~images.any(axis=1))).size:
            n = to_itself[0]
            raise ValueError(
                f"bond {n} joins atom {i[n]} to itself. An atom can be bonded "
                "to its copy in another cell only, so the image of this bond "
                "cannot be (0, 0, 0)"
            )
        fractional = self.atoms.get_scaled_positions(wrap=False)
        self._imaged_bonds = bonds
        self._bond_vectors = fractional[j] - fractional[i] + images
        self._n_imaged_atoms = len(self.atoms)

    def _images(self, fractional: NDArray[np.float64]) -> NDArray[np.int64]:
        """Return the images of all bonds for given fractional coordinates."""
        cell = cell_of(self.atoms)
        bonds = _checked_bonds(self.atoms, self.bonds)
        wanted = self._wanted_vectors(bonds)
        i, j = bonds.T
        images = np.zeros((len(bonds), 3), dtype=int)
        is_known = np.isfinite(wanted[:, 0])
        changes = wanted - (fractional[j] - fractional[i])
        images[is_known] = _shortest_images(changes[is_known], cell)
        if not is_known.all():
            images[~is_known] = _guess_images(
                cell, fractional, bonds[~is_known]
            )
        return images

    def _wanted_vectors(self, bonds: NDArray[np.int64]) -> NDArray[np.float64]:
        """Return the known vector of each bond, NaN for those without one.

        A pair of atoms can be bonded through several images. If the number of
        its bonds has changed, nobody knows which of them are left.
        """
        if (
            self._bond_vectors is None
            or self._imaged_bonds is None
            or len(self.atoms) != self._n_imaged_atoms
        ):
            return np.full((len(bonds), 3), np.nan)
        if np.array_equal(bonds, self._imaged_bonds):
            return self._bond_vectors

        known, asked = defaultdict(list), defaultdict(list)
        for (i, j), vector in zip(
            self._imaged_bonds.tolist(), self._bond_vectors, strict=True
        ):
            known[min(i, j), max(i, j)].append(vector if i <= j else -vector)
        for n, (i, j) in enumerate(bonds.tolist()):
            asked[min(i, j), max(i, j)].append(n)

        wanted = np.full((len(bonds), 3), np.nan)
        for pair, members in asked.items():
            if len(known[pair]) == len(members):
                wanted[members] = known[pair]
        i, j = bonds.T
        wanted[i > j] *= -1
        return wanted

    @property
    def atom_slots(self) -> NDArray[np.int64]:
        """The slot that each atom belongs to, shape ``(n_atoms,)``.

        They are slots of ``info["topology"]``, in the order of ``atoms``, so
        ``info["located_bbs"][slot]`` is the block of an atom. A framework that
        was built on a supercell has the slots of the supercell. In one made
        with :func:`~pormake.packing.packing.interpenetrate` or
        :func:`~pormake.packing.packing.stack_layers`, the net holds all copies, and
        ``info["packing"]["copy_of_atom"]`` tells them apart.

        Atoms may have been moved, relaxed or listed in another order since.

        Raises
        ------
        ValueError
            If the slots are not known: the framework was not made by a
            builder, or atoms were added, removed, or moved far away.
        """
        if any(
            self.info.get(key) is None for key in ("topology", "located_bbs")
        ):
            raise ValueError(
                "it is not known which slots the atoms belong to, because the "
                "info of this framework has no topology or no located_bbs. "
                "Frameworks that a builder returns have both"
            )
        owners = find_owners(self)
        if owners is None:
            raise ValueError(
                "it is no longer known which slots the atoms belong to. Atoms "
                "were added or removed, or moved too far from where the "
                "builder put them"
            )
        return owners.slots

    def wrap(self) -> None:
        """Fold all atoms into the unit cell.

        Atoms move by whole lattice vectors only, so no distance changes. An
        atom on a face ends up at the lower one: fractional coordinates are at
        least 0 and less than 1, except that up to 5e-6 below 0 is left alone as
        noise. Modifies ``atoms`` in place and updates ``bond_images``
        accordingly.
        """
        self.atoms.positions -= _cells(self.atoms) @ self.atoms.cell.array

    def _bonds_for_cif(self, fractional: NDArray[np.float64]) -> list[cif.Bond]:
        """Return the bonds between atoms at given fractional coordinates."""
        cell = self.atoms.cell.array
        bonds = _checked_bonds(self.atoms, self.bonds)
        types = read_bond_types(self.bond_types, len(bonds), "The framework")
        if self._bond_vectors is None:
            found = _periodic_bonds(cell, fractional, bonds, types)
            self._refuse_two_types(found)
            return found
        images = self._images(fractional)
        i, j = bonds.T
        vectors = (fractional[j] + images - fractional[i]) @ cell
        found = [
            cif.Bond(int(a), int(b), float(length), tuple(image), bond_type)
            for a, b, length, image, bond_type in zip(
                i,
                j,
                np.linalg.norm(vectors, axis=1),
                images.tolist(),
                types,
                strict=True,
            )
        ]
        self._refuse_two_types(found)
        return found

    def _refuse_two_types(self, bonds: list[cif.Bond]) -> None:
        """Raise a ``ValueError`` if the same bond is listed with two types."""
        types: dict[tuple[tuple[int, int], tuple[int, int, int]], str] = {}
        for bond in bonds:
            (i, j), (x, y, z) = (bond.i, bond.j), bond.image
            # From the other atom, the same bond goes the other way.
            key = min(((i, j), (x, y, z)), ((j, i), (-x, -y, -z)))
            if types.setdefault(key, bond.type) != bond.type:
                symbols, (i, j) = self.atoms.symbols, key[0]
                raise ValueError(
                    f"the bond between {symbols[i]}{i} and {symbols[j]}{j} is "
                    f"listed as {types[key]} and as {bond.type}"
                )

    def write_cif(self, filename: str | Path) -> None:
        """Write the framework to a P1 CIF file.

        The file records how the structure was built (topology, building
        blocks, relaxation objective and RMSD statistics) in comments,
        and every bond with the periodic image it reaches.

        Parameters
        ----------
        filename : str or pathlib.Path
            Destination path. A ``.cif`` suffix is added if absent.

        Raises
        ------
        OSError
            If the file cannot be written.
        ValueError
            If the bonds are inconsistent with the atoms, an atom has no
            position, or the cell has no volume. An existing file is left
            untouched.
        """
        path = cif.cif_path(filename)
        _checked_bonds(self.atoms, self.bonds)
        fractional = self.atoms.get_scaled_positions(wrap=False)
        fractional -= _cells(self.atoms)
        cif.write_cif(
            path,
            name=path.stem,
            cell=self.atoms.cell,
            symbols=self.atoms.get_chemical_symbols(),
            # Adding 0 turns -0.0 into 0.0.
            fractional=fractional.round(5) + 0.0,
            charges=self.atoms.get_initial_charges(),
            bonds=self._bonds_for_cif(fractional),
            comments=self._cif_comments(),
        )

    def _cif_comments(self) -> list[str]:
        """Describe the build for the comment block of the CIF file.

        A framework that did not come out of a builder lacks some or all
        entries of ``info``; what is not known is left out.
        """
        info = self.info
        comments = ["Generated by pormake."]
        if "packing" in info:
            comments.append(f"Packing: {info['packing']['summary']}")

        topology = info.get("topology")
        located_bbs = info.get("located_bbs")
        if topology is not None:
            comments.append(f"{topology}")
        if topology is not None and located_bbs is not None:
            comments.append("Building blocks:")
            for i in topology.node_indices:
                t = topology.node_types[i]
                comments.append(f"    Node {i}, Type {t}, {located_bbs[i]}")
            for i in topology.edge_indices:
                t = tuple(topology.edge_types[i].tolist())
                comments.append(f"    Edge {i}, Type {t}, {located_bbs[i]}")

        for key, name in (
            ("relax_obj", "Relax obj value"),
            ("max_rmsd", "Max RMSD"),
            ("mean_rmsd", "Mean RMSD"),
        ):
            if info.get(key) is not None:
                comments.append(f"{name}: {info[key]:.3f}")
        return comments

    def view(self, *args: Any, **kwargs: Any) -> None:
        """Open the framework atoms in an ASE viewer.

        Thin convenience wrapper around :func:`ase.visualize.view` for
        quick visual inspection of the assembled structure. Positional
        and keyword arguments are forwarded unchanged to ASE.
        """
        ase.visualize.view(self.atoms, *args, **kwargs)


def bond_images_of(framework: Framework) -> NDArray[np.int64]:
    """Return the images of all bonds, guessed if none were given."""
    images = framework.bond_images
    if images is not None:
        return images
    fractional = framework.atoms.get_scaled_positions(wrap=False)
    bonds = _checked_bonds(framework.atoms, framework.bonds)
    return _guess_images(cell_of(framework.atoms), fractional, bonds)


def check_framework(framework: Framework) -> None:
    """Refuse what is no framework, or one whose bonds do not suit its atoms.

    Raises
    ------
    TypeError
        If it is something else, such as the name of a net.
    ValueError
        If a bond names an atom that does not exist, an atom has no position,
        or the cell has no volume.
    """
    check_type(
        framework, Framework, "a Framework, as Builder.build() returns it"
    )
    _checked_bonds(framework.atoms, framework.bonds)
