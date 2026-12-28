"""Molecular building blocks placed onto topology slots.

This module defines :class:`BuildingBlock`, the chemical "piece" that
PORMAKE positions at the nodes and edges of an abstract net. Each block
carries connection points (``X`` atoms) that mark where it bonds to its
neighbours; the :class:`~pormake.assembly.locator.Locator` aligns those points to
a slot's local structure and the :class:`~pormake.assembly.builder.Builder` fuses
the placed blocks into a periodic framework.
"""

import copy
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self, override

import ase
import ase.visualize
import numpy as np
from ase.data import covalent_radii
from ase.neighborlist import natural_cutoffs
from numpy.typing import ArrayLike, NDArray

from ..platform.cif import write_molecule_cif
from ..platform.input_checks import (
    check_atoms,
    read_bond_types,
    read_bonds,
    read_turn,
)
from ..platform.local_structure import LocalStructure, Normalization
from ..platform.log import logger
from .block_file import (
    JOINT_BONDS,
    read_building_block_xyz,
    write_building_block_xyz,
)
from .block_symmetry import MAX_SHIFT, PointGroup, find_point_group
from .metals import METAL_LIKE

# A block has not been moved if its connection points are within this
# (angstrom) of where they were.
SAME_PLACE = 1e-6

# Two atoms closer than this (angstrom) have no direction between them.
MIN_DISTANCE = 1e-3

# Two atoms are equally far from a connection point if their distances, in units of
# the covalent radii, differ by less than this. Then the first bond counts.
SAME_DISTANCE = 1e-3


class BuildingBlock:
    """Represent a molecular fragment placed onto a topology slot.

    A building block is one of the two raw ingredients PORMAKE
    assembles into a framework (the other being the abstract
    ``Topology``). It is read from an ``.xyz`` file in which a few
    atoms carry the special symbol ``"X"``; these *connection points*
    mark where the fragment bonds to its neighbours. The geometric
    arrangement of those connection points around their centroid is
    the building block's ``LocalStructure``, the quantity the
    ``Locator`` rotates and permutes to match a topology slot's local
    structure with minimal RMSD.

    Building blocks come in two flavours determined purely by how many
    connection points they have. A 2-connected fragment is an *edge*
    (a linker that sits on a topology edge-center); anything with three
    or more connection points is a *node* that fills a vertex slot.
    Whether the block contains a metal further distinguishes inorganic
    nodes from organic linkers when reconstructing a MOF.

    A connection point that no atom of the block is bonded to is an *open end*:
    the block touches its neighbor there, and no bond is made. A block may
    consist of open ends only. As a linker it acts as a fixed-length spacer; as
    a node it acts as a vacancy.

    Parameters
    ----------
    bb_file : str
        Path to the building block ``.xyz`` file. The file's comment
        line is parsed for the block name, connection-point indices,
        and any pre-recorded bond list / bond types.
    local_structure_func : callable, optional
        Custom normalization applied to the connection points when
        building the ``LocalStructure``. When ``None`` the default
        unit-direction normalization of ``LocalStructure`` is used.
        Supplying a different function lets callers experiment with
        alternative ways of describing slot geometry.

    Attributes
    ----------
    atoms : ase.Atoms
        All atoms of the fragment, including the ``"X"`` connection
        points.
    name : str
        Identifier of the building block, taken from the ``.xyz``
        comment line.
    connection_point_indices : numpy.ndarray
        Indices into ``atoms`` of the ``"X"`` connection points.
    caps : Caps or None
        The caps, if :mod:`pormake.assembly.capping` made this block to close
        open ends. All its atoms belong to these caps, one cap after the other.
    local_structure_func : callable or None
        The normalization function forwarded to ``LocalStructure``.
    """

    # Atoms of each connection point, if one of them stands for several bonds.
    _holders: list[list[int]] | None = None

    def __init__(
        self,
        bb_file: str | Path,
        local_structure_func: Normalization | None = None,
    ) -> None:
        """Read a building block from an ``.xyz`` file."""
        self._set_up(read_building_block_xyz(bb_file), local_structure_func)

    @classmethod
    def from_atoms(
        cls,
        atoms: ase.Atoms,
        name: str,
        bonds: ArrayLike | None = None,
        bond_types: Sequence[str] | None = None,
        *,
        joint_bonds: bool = False,
    ) -> Self:
        """Make a building block without a file.

        Parameters
        ----------
        atoms : ase.Atoms
            Atoms of the block. Atoms with symbol ``"X"`` are its connection
            points, preserving their order in ``atoms``.
        name : str
            Name of the block.
        bonds : array_like of int, shape (n_bonds, 2), optional
            Pairs of bonded atom indices. By default, bonds are inferred from
            interatomic distances.
        bond_types : sequence of str, optional
            One word per bond, by default ``"S"`` for a single bond. ``"D"``
            is a double, ``"T"`` a triple and ``"A"`` an aromatic one. They
            are only written to files.
        joint_bonds : bool, optional
            Use every listed bond to an X atom, see :attr:`holders`.

        Returns
        -------
        BuildingBlock
            The block. It holds copies of everything that was given.

        Examples
        --------
        Ethyne as a linker. Each ``X`` is in the middle of the bond that will
        join the block to the next one:

        >>> import ase
        >>> import pormake as pm
        >>> atoms = ase.Atoms(
        ...     "XC2X", [(0, 0, -1.3), (0, 0, -0.6), (0, 0, 0.6), (0, 0, 1.3)]
        ... )
        >>> pm.BuildingBlock.from_atoms(
        ...     atoms, "ethyne", [(0, 1), (1, 2), (2, 3)], ["S", "T", "S"]
        ... )
        BuildingBlock: ethyne, # of connection points: 2
        """
        check_atoms(atoms)
        atoms = atoms.copy()
        if joint_bonds and bonds is None:
            raise ValueError("joint_bonds needs an explicit list of bonds")
        if bond_types is not None and bonds is None:
            raise ValueError("bond_types needs an explicit list of bonds")
        if bonds is not None:
            bonds = read_bonds(bonds, len(atoms), name)
            bond_types = read_bond_types(bond_types, len(bonds), name)
        atoms.info = {
            "name": name,
            "cpi": np.flatnonzero(atoms.symbols == "X"),
            "bonds": bonds,
            "bond_types": bond_types,
            **({"joint_bonds": True} if joint_bonds else {}),
        }
        block = cls.__new__(cls)
        block._set_up(atoms, None)
        return block

    def _set_up(
        self, atoms: ase.Atoms, local_structure_func: Normalization | None
    ) -> None:
        """Take over atoms whose ``info`` holds what a file says."""
        self.atoms = atoms
        self.name: str = self.atoms.info["name"]
        self.connection_point_indices: NDArray[np.int64] = np.array(
            self.atoms.info["cpi"]
        )
        self._bonds: NDArray[np.int64] | None = self.atoms.info["bonds"]
        self._bond_types: list[str] | None = self.atoms.info["bond_types"]
        self._has_metal: bool | None = None
        self.local_structure_func = local_structure_func
        self._replaces: BuildingBlock | None = None
        self.caps: Caps | None = None

        self.check_bonds()
        if atoms.info.get("joint_bonds"):
            self._holders = self._listed_holders()

    def copy(self) -> Self:
        """Return an independent deep copy of this building block.

        Used whenever the assembly pipeline needs to place several
        instances of the same fragment onto different slots without
        the per-slot rotations/translations leaking back into the
        shared template.

        Returns
        -------
        BuildingBlock
            A deep copy whose ``atoms`` can be mutated freely.
        """
        return copy.deepcopy(self)

    def make_chiral_building_block(self) -> Self:
        """Return the mirror image of this building block.

        Inverts every atomic position through the origin, producing
        the opposite-handed enantiomer. This gives the ``Locator`` a
        second candidate to try when a fragment's connection points
        cannot be aligned onto a slot by rotation alone (some slots
        require a reflected building block to reach a low RMSD).

        Returns
        -------
        BuildingBlock
            A copy with all positions negated.
        """
        _bb = self.copy()
        _bb.atoms.set_positions(-_bb.atoms.get_positions())
        if self.replaces is not None:
            _bb.replaces = self.replaces.make_chiral_building_block()
        if self.caps is not None:
            _bb.caps = self.caps.mirrored()
        return _bb

    def find_symmetry(self, max_shift: float = MAX_SHIFT) -> PointGroup:
        """Find the point group that this block has within a tolerance.

        Blocks cut from crystals are seldom exactly symmetric. This method finds
        the point group that they approximate, and :meth:`symmetrized` enforces
        it. Elements, bonds, hydrogen atoms and connection points all count.

        Parameters
        ----------
        max_shift : float, optional
            Largest distance (angstrom) between an atom and its position in the
            exactly symmetric block, 0.5 at most.

        Returns
        -------
        PointGroup
            Its ``symbol``, such as ``"D4h"``, the ``order``, the
            ``largest_shift`` of an atom, and the averaged ``positions``.

        Raises
        ------
        ValueError
            If ``max_shift`` is negative or above 0.5.
        """
        return find_point_group(
            self.atoms.numbers, self.atoms.positions, self.bonds, max_shift
        )

    def symmetrized(self, max_shift: float = MAX_SHIFT) -> Self:
        """Return an exactly symmetric copy.

        Every atom moves to the mean of its symmetry images under the operations
        found by :meth:`find_symmetry` with the same ``max_shift``, which also
        reports the largest atomic shift. The original block is not modified.
        Partial charges and bond types are ignored and left unchanged.

        A cap or vacancy that :attr:`replaces` another block must match the
        geometry of the replaced block, so it is returned unchanged. Symmetrize
        the original block before removing it.

        Parameters
        ----------
        max_shift : float, optional
            How far (angstrom) an atom may move at most, up to 0.5. If one
            would move farther, fewer operations are used.

        Returns
        -------
        BuildingBlock
            The copy. Its atoms have the same order and bonds.
        """
        block = self.copy()
        positions = self.find_symmetry(max_shift).positions
        if self.replaces is None:
            block.atoms.set_positions(positions)
        return block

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
        BuildingBlock
            The moved block.

        Raises
        ------
        ValueError
            If the matrix would stretch the block.
        """
        block = self.copy()
        block.atoms.set_positions(
            self.atoms.positions @ read_turn(matrix) + np.asarray(shift)
        )
        return block

    def local_structure(self) -> LocalStructure:
        """Build the ``LocalStructure`` of the connection points.

        Wraps the connection-point positions in a ``LocalStructure``,
        i.e. the normalized set of unit direction vectors from their
        centroid. This is the geometric "currency" the ``Locator``
        aligns against a topology slot's local structure to decide
        how the fragment should be oriented.

        Returns
        -------
        LocalStructure
            Local structure of the ``"X"`` connection points, carrying
            their original indices and using
            ``local_structure_func`` for normalization when provided.
        """
        return LocalStructure(
            self.connection_points,
            self.connection_point_indices,
            normalization_func=self.local_structure_func,
        )

    def set_centroid(self, centroid: ArrayLike) -> None:
        """Rigidly translate the fragment to a new centroid.

        Shifts every atom so that the centroid of the connection
        points lands exactly on ``centroid``, leaving the internal
        geometry and orientation untouched. The ``Builder`` calls this
        to drop an already-oriented building block onto the location of
        its target topology slot.

        Parameters
        ----------
        centroid : array_like of shape (3,)
            The Cartesian position the connection-point centroid
            should be moved to.
        """
        positions = self.atoms.positions
        # Move centroid to zero.
        positions = positions - self.centroid
        # Recentroid by given value.
        positions = positions + np.asarray(centroid)
        self.atoms.set_positions(positions)

    @property
    def centroid(self) -> NDArray[np.float64]:
        """Geometric anchor of the building block.

        The mean of the connection-point positions. This is the point
        the ``Builder`` aligns with a topology slot's location when
        translating a located fragment into place, and the origin
        about which ``Locator`` rotations are applied. It is *not* the
        centroid of all atoms, only of the ``"X"`` connection points.

        Returns
        -------
        numpy.ndarray of shape (3,)
            Mean position of the connection points.
        """
        centroid = np.mean(self.connection_points, axis=0)
        return centroid

    @property
    def connection_points(self) -> NDArray[np.float64]:
        """Cartesian positions of the ``"X"`` connection points.

        These are the atoms that bond to neighbouring building blocks;
        their layout defines the slot the fragment can fill and feeds
        both ``centroid`` and ``local_structure``.

        Returns
        -------
        numpy.ndarray of shape (n_connection_points, 3)
            Positions of the connection-point atoms.
        """
        points: NDArray[np.float64]
        points = self.atoms.positions[self.connection_point_indices]
        return points

    @property
    def attached_atoms(self) -> NDArray[np.int64]:
        """Atoms that the ``"X"`` connection points are attached to.

        These are bonded to the neighboring blocks in place of the
        connection points. See :attr:`anchors` for blocks with open ends.

        Returns
        -------
        numpy.ndarray of int, shape (n_connection_points,)
            Indices into ``atoms``, in the order of
            ``connection_point_indices``.

        Raises
        ------
        ValueError
            If a connection point is an open end.
        """
        anchors = self.anchors
        if (anchors < 0).any():
            point = self.connection_point_indices[np.argmin(anchors)]
            raise ValueError(
                f"X atom {point} of {self.name} has no bond, so it is an "
                "open end"
            )
        return anchors

    @property
    def anchors(self) -> NDArray[np.int64]:
        """Atom bonded to each connection point, or -1 for open ends.

        If a connection point is listed as bonded to several atoms, it is
        assigned to the atom with the smallest distance divided by its covalent
        radius (so a nearby hydrogen on a carbon atom is not chosen even if it
        is slightly closer in absolute distance).

        Returns
        -------
        numpy.ndarray of int, shape (n_connection_points,)
            Indices into ``atoms``, in the order of
            ``connection_point_indices``. Test for -1 before you use them:
            as an index it would mean the last atom.
        """
        pairs = np.reshape(self.bonds, (-1, 2))
        points, others = np.concatenate([pairs, pairs[:, ::-1]]).T
        real = self.atoms.numbers[others] > 0
        points, others = points[real], others[real]

        anchors = np.full(self.n_connection_points, -1)
        for k, point in enumerate(self.connection_point_indices):
            near = others[points == point]
            if len(near) > 1:
                steps = self.atoms.positions[near] - self.atoms.positions[point]
                distances = np.linalg.norm(steps, axis=1)
                distances /= covalent_radii[self.atoms.numbers[near]]
                # Rounding decides which of two equal distances is shorter.
                near = near[distances < distances.min() + SAME_DISTANCE]
            if len(near):
                anchors[k] = near[0]
        return anchors

    @property
    def holders(self) -> Sequence[Sequence[int]]:
        """Atoms bonded to the neighboring block at each connection point.

        By default, each connection point has a single atom (from
        :attr:`anchors`), unless overridden. A connection point listed as bonded
        to several atoms is not treated as multi-bonded automatically, because
        distance-based bond inference can create extra bonds to X by accident.

        Assign a list of atom indices for each connection point to indicate that
        the neighbor bonds to all of them, such as a metal atom coordinated to
        both oxygen atoms of a catecholate. The connection point is the mean of
        the points where these bonds are cut. If both blocks at a joint list
        several atoms, entries are paired one-to-one; an atom bonded to two
        different partners appears twice.

        Returns
        -------
        list of list of int
            Indices into ``atoms``, in the order of ``connection_point_indices``.
            Empty at an open end.
        """
        if self._holders is None:
            return [
                [atom] if atom >= 0 else [] for atom in self.anchors.tolist()
            ]
        return [list(atoms) for atoms in self._holders]

    @holders.setter
    def holders(self, holders: Sequence[Sequence[int]]) -> None:
        """Set the atoms, to which the connection points must have bonds."""
        given = [[int(atom) for atom in atoms] for atoms in holders]
        if len(given) != self.n_connection_points:
            raise ValueError(
                f"{self.name} has {self.n_connection_points} connection points, "
                f"but atoms were given for {len(given)}"
            )
        listed = self._listed_holders()
        for point, atoms, actual in zip(
            self.connection_point_indices, given, listed, strict=True
        ):
            if sorted(atoms) != actual:
                raise ValueError(
                    f"X atom {point} of {self.name} must use all its listed "
                    f"bonds to {actual}, got {atoms}"
                )
        self._holders = listed

    def _listed_holders(self) -> list[list[int]]:
        """Collect the atoms of each point, once per bond."""
        ends: dict[int, list[int]] = {
            p: [] for p in self.connection_point_indices.tolist()
        }
        for i, j in self.bonds.tolist():
            if j in ends:
                i, j = j, i
            if i in ends:
                if j in ends or not 0 <= j < self.n_atoms:
                    raise ValueError(
                        f"X atom {i} must be bonded to a real atom, got {j}"
                    )
                ends[i].append(j)
        return [sorted(atoms) for atoms in ends.values()]

    @property
    def has_several_bonds(self) -> bool:
        """bool: Whether any connection point represents more than one bond."""
        return self._holders is not None and any(
            len(atoms) > 1 for atoms in self._holders
        )

    @property
    def open_ends(self) -> NDArray[np.int64]:
        """Connection points with no attached atom, where no bond is formed.

        Returns
        -------
        numpy.ndarray of int
            Indices into ``connection_points``, from 0 to
            ``n_connection_points - 1``, in ascending order.
        """
        return np.flatnonzero(self.anchors < 0)

    @property
    def replaces(self) -> "BuildingBlock | None":
        """The block whose place this one takes, if any.

        It has the same connection points in the same places. The functions of
        :mod:`pormake.assembly.capping` set it, and the builder arranges a framework as
        if that block were there.

        Returns
        -------
        BuildingBlock or None
            Also ``None`` if this block has been moved since, because the
            relative orientation of the two blocks is no longer known.
        """
        if self._replaces is None:
            return None
        moves = self._replaces.connection_points - self.connection_points
        return self._replaces if np.abs(moves).max() < SAME_PLACE else None

    @replaces.setter
    def replaces(self, bb: "BuildingBlock | None") -> None:
        """Set the block, which must lie in the same place."""
        self._replaces = bb

    @property
    def parts(self) -> NDArray[np.int64]:
        """Number of the cap that each atom belongs to.

        The atoms of a block belong together, even if they are close without a
        bond. Caps do not: each of them was made on its own.

        Returns
        -------
        numpy.ndarray of int, shape (n_atoms,)
            The number of the cap that an atom belongs to, or 0 in a block that
            does not consist of caps. Connection points have 0, too.
        """
        return number_caps(self.atoms.numbers, self.caps)

    @property
    def periodicity(self) -> int:
        """int: 0, as a finite block does not repeat. A rod has 1, a sheet 2."""
        return 0

    @property
    def lattice(self) -> NDArray[np.float64]:
        """numpy.ndarray of shape (0, 3): No vectors, as nothing repeats."""
        return np.zeros((0, 3))

    @property
    def n_connection_points(self) -> int:
        """Number of connection points (the fragment's coordination).

        This count must equal the coordination number of any topology
        slot the fragment is placed on, and it decides whether the
        fragment is treated as an edge or a node.

        Returns
        -------
        int
            Count of ``"X"`` connection points.
        """
        return len(self.connection_point_indices)

    @property
    def lengths(self) -> NDArray[np.float64]:
        """Distances from the centroid to each connection point.

        These radii feed the ``Scaler``, which rescales the topology
        unit cell so node-to-node distances match the real sizes of
        the chosen building blocks.

        Returns
        -------
        numpy.ndarray of shape (n_connection_points,)
            Euclidean distance of each connection point from
            ``centroid``.
        """
        dists = self.connection_points - self.centroid
        norms = np.linalg.norm(dists, axis=1)
        return norms

    @property
    def has_metal(self) -> bool:
        """Whether the fragment contains a metal-like element.

        Distinguishes inorganic nodes from organic linkers, which the
        pipeline (and the inverse decomposer) needs when classifying
        building blocks. If a value has been explicitly assigned via
        the setter that cached value is returned; otherwise membership
        is computed against ``METAL_LIKE``.

        Returns
        -------
        bool
            ``True`` if any atom symbol is in ``METAL_LIKE`` (or the
            cached override is truthy).
        """
        if self._has_metal is None:
            inter = set(self.atoms.symbols) & set(METAL_LIKE)
            return len(inter) != 0
        else:
            logger.debug("has_metal returns self._has_metal.")
            return self._has_metal

    # The setter also takes None, with which the property is computed again.
    @has_metal.setter
    def has_metal(self, v: bool | None) -> None:  # pyright: ignore[reportPropertyTypeMismatch]
        """Override the cached metal-presence flag.

        Lets callers force the classification (e.g. when the automatic
        ``METAL_LIKE`` membership test is wrong for an unusual
        fragment). Passing ``None`` clears the override so the
        property falls back to automatic detection.

        Parameters
        ----------
        v : bool or None
            The forced value, or ``None`` to restore auto-detection.

        Raises
        ------
        TypeError
            If ``v`` is neither a ``bool`` nor ``None``.
        """
        # A script without a type checker can give anything.
        if type(v) not in (bool, type(None)):
            raise TypeError(f"has_metal must be a bool or None, not {v!r}.")
        logger.debug("New value is assigned for self._has_metal.")
        self._has_metal = v

    @property
    def is_edge(self) -> bool:
        """Whether this fragment is an edge linker.

        A 2-connected building block is placed on a topology
        edge-center, acting as a linker between two nodes.

        Returns
        -------
        bool
            ``True`` if there are exactly two connection points.
        """
        return self.n_connection_points == 2

    @property
    def is_node(self) -> bool:
        """Whether this fragment fills a topology node (vertex) slot.

        Any building block that is not an edge (i.e. not 2-connected)
        is treated as a node occupying a vertex of the net.

        Returns
        -------
        bool
            ``True`` if the number of connection points is not two.
        """
        return not self.is_edge

    @property
    def bonds(self) -> NDArray[np.int64]:
        """Atom-index pairs describing the fragment's bonds.

        Used when writing the assembled framework so that bond
        connectivity is preserved in the output CIF. The bond list is
        computed lazily from interatomic distances if it was not
        supplied in the source ``.xyz`` file.

        Returns
        -------
        numpy.ndarray of shape (n_bonds, 2)
            Pairs ``(i, j)`` of bonded atom indices.
        """
        if self._bonds is None:
            self.calculate_bonds()
        # The line above has set them if they were missing.
        assert self._bonds is not None

        return self._bonds

    @property
    def bond_types(self) -> list[str]:
        """Bond-order label for each entry in ``bonds``.

        Parallel to ``bonds``; entries are single-bond markers
        (``"S"``) when bonds are auto-computed. Carried through to the
        output CIF alongside the bond list.

        Returns
        -------
        list of str
            One bond-type string per bond.
        """
        if self._bond_types is None:
            self.calculate_bonds()
        # The line above has set them if they were missing.
        assert self._bond_types is not None

        return self._bond_types

    @property
    def n_atoms(self) -> int:
        """Total number of atoms, including connection points.

        Returns
        -------
        int
            Length of the underlying ``ase.Atoms`` object.
        """
        return len(self.atoms)

    def check_bonds(self) -> None:
        """Warn about atoms that participate in no bond.

        Run at construction time as a sanity check: every atom in a well-formed
        fragment should appear in at least one bond. Any dangling atoms are
        logged as a warning (this commonly flags a malformed ``.xyz``).
        Connection points without a bond are treated as open ends and not
        reported, unless the bonds were only inferred from interatomic
        distances.
        """
        guessed = self._bonds is None
        if guessed:
            self.calculate_bonds()

        # Check whether all atoms has bond or not.
        indices = set(np.array(self._bonds).reshape(-1))
        points = set(self.connection_point_indices.tolist())
        atom_indices = set(range(self.n_atoms))

        sub = sorted(atom_indices - indices - points)

        if len(sub) != 0:
            pair = [(i, self.atoms.symbols[i]) for i in sub]
            logger.warning(
                "There are unbonded atoms: %s, %s.",
                self.name,
                pair,
            )

        if guessed and len(points) < self.n_atoms and self.open_ends.size:
            logger.warning(
                "The X atoms %s of %s are too far from all other atoms for a "
                "bond, so they are open ends: nothing will be bonded there. "
                "List the bonds in the file if that is wrong.",
                self.connection_point_indices[self.open_ends].tolist(),
                self.name,
            )

    def calculate_bonds(self) -> None:
        """Infer bonds from interatomic distances.

        Populates ``_bonds`` and ``_bond_types`` when the source file
        carried no explicit connectivity. A pair of atoms is bonded
        when their separation is below 1.2 times the sum of their
        natural covalent cutoffs; every inferred bond is labelled a
        single bond (``"S"``). Each unordered pair is recorded once
        (with ``i < j``). Two connection points are never bonded.
        """
        logger.debug("Start calculating bonds.")

        r = self.atoms.positions
        c = 1.2 * np.array(natural_cutoffs(self.atoms))

        diff = r[np.newaxis, :, :] - r[:, np.newaxis, :]
        norms = np.linalg.norm(diff, axis=-1)
        cutoffs = c[np.newaxis, :] + c[:, np.newaxis]

        real = self.atoms.numbers > 0
        close = (norms < cutoffs) & (real | real[:, np.newaxis])
        self._bonds = np.argwhere(np.triu(close, k=1))
        self._bond_types = ["S" for _ in self.bonds]

    def view(self, *args: Any, **kwargs: Any) -> None:
        """Open the fragment in an interactive ASE viewer.

        Convenience wrapper for visual inspection of the atoms (e.g.
        to confirm connection-point placement) during interactive
        work.

        Parameters
        ----------
        *args, **kwargs
            Forwarded verbatim to ``ase.visualize.view``.
        """
        ase.visualize.view(self.atoms, *args, **kwargs)

    @override
    def __repr__(self) -> str:
        """Return a one-line summary for debugging.

        Returns
        -------
        str
            The building block name and its number of connection
            points.
        """
        msg = f"BuildingBlock: {self.name}, # of connection points: {self.n_connection_points}"
        return msg

    def write(self, filename: str | Path) -> None:
        """Write the block to a file that :class:`BuildingBlock` reads.

        The file holds atoms, bonds and, if there are any, partial charges. The
        name of the file becomes the name of the block when it is read again.

        Parameters
        ----------
        filename : str or pathlib.Path
            Output path, by convention ending in ``.xyz``.

        Notes
        -----
        The marker ``pormake=joint-bonds`` on the second line means that all
        bonds to each X count, even when several lead to the same point.
        """
        comment = self.name
        if self.has_several_bonds:
            comment += " " + JOINT_BONDS
        write_building_block_xyz(
            filename, self.atoms, self.bonds, self.bond_types, comment
        )

    def write_cif(self, filename: str | Path) -> None:
        """Write the fragment to a CIF file.

        Exports the atoms together with their bond list and bond
        types, so a single building block can be inspected on its own
        outside an assembled framework.

        Parameters
        ----------
        filename : str
            Destination path for the CIF file.
        """
        write_molecule_cif(filename, self.atoms, self.bonds, self.bond_types)


def find_defect(block: BuildingBlock) -> str:
    """Return why nothing can be built with a block, or an empty string.

    A block is placed by the directions from the center of its connection
    points to each of them, and turned by those of its bonds. None of these
    lines may have the length zero.
    """
    positions, bonds = block.atoms.positions, block.bonds.reshape(-1, 2)
    if not np.isfinite(positions).all():
        return "a coordinate is not a finite number."
    if ((bonds < 0) | (bonds >= block.n_atoms)).any():
        return f"a bond names an atom outside 0 to {block.n_atoms - 1}."
    if block.n_connection_points > 1 and (block.lengths < MIN_DISTANCE).any():
        return "a connection point lies at the center of all connection points."
    first, second = positions[bonds.T]
    short = np.linalg.norm(first - second, axis=1) < MIN_DISTANCE
    if not short.any():
        return ""
    # Connection points are atoms of the element 0.
    point, atom = sorted(
        bonds[short.argmax()].tolist(), key=lambda k: block.atoms.numbers[k]
    )
    if block.atoms.numbers[point] == 0:
        return (
            f"connection point {point} lies on atom {atom}. Move it to the "
            "middle of the bond to the next block."
        )
    return f"the bonded atoms {point} and {atom} are at the same position."


def refuse_defects(blocks: Iterable[BuildingBlock | None]) -> None:
    """Raise a ``ValueError`` if nothing can be built with one of the blocks."""
    # A block is usually on many slots.
    distinct = {id(block): block for block in blocks if block is not None}
    for block in distinct.values():
        if defect := find_defect(block):
            raise ValueError(f"{block.name} cannot be used: {defect}")


@dataclass(frozen=True, eq=False)
class Caps:
    """The caps that a block consists of.

    All atoms of the block belong to copies of these two, one after the other in the
    order of its connection points. Open ends have none.

    Attributes
    ----------
    usual : BuildingBlock
        The cap for all ends but those at metal atoms.
    metal : BuildingBlock or None
        The one for ends at metal atoms, ``None`` if ``usual`` is used there as well.
    on_metal : tuple of bool
        For every cap whether it is a copy of ``metal``.
    """

    usual: BuildingBlock
    metal: BuildingBlock | None
    on_metal: tuple[bool, ...]

    @property
    def each(self) -> list[BuildingBlock]:
        """list of BuildingBlock: The cap on every end that has one."""
        return [
            self.metal if at_metal and self.metal is not None else self.usual
            for at_metal in self.on_metal
        ]

    def mirrored(self) -> "Caps":
        """Return the mirror images of the caps."""
        return replace(
            self,
            usual=self.usual.make_chiral_building_block(),
            metal=self.metal and self.metal.make_chiral_building_block(),
        )

    def repeated(self, copies: int) -> "Caps":
        """Return the caps of several copies of the block as one."""
        return replace(self, on_metal=self.on_metal * copies)


def number_caps(
    numbers: NDArray[np.int64], caps: Caps | None
) -> NDArray[np.int64]:
    """Return the number of the cap that every atom of a block belongs to.

    Parameters
    ----------
    numbers : numpy.ndarray of int, shape (n_atoms,)
        The atomic numbers of the block, 0 for its connection points.
    caps : Caps or None
        ``None`` for a block that does not consist of caps.

    Returns
    -------
    numpy.ndarray of int, shape (n_atoms,)
        Connection points have 0, and all atoms of a block without caps, too.
    """
    parts = np.zeros(len(numbers), dtype=int)
    if caps is not None:
        sizes = [np.count_nonzero(cap.atoms.numbers) for cap in caps.each]
        parts[numbers > 0] = np.repeat(np.arange(len(sizes)), sizes)
    return parts
