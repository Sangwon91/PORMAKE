"""Represent and serialize the final assembled porous framework.

This module defines :class:`Framework`, the terminal product of the
PORMAKE pipeline. After :class:`~pormake.builder.Builder` has oriented,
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

import ase.visualize
import numpy as np

from . import cif

# Above this length (angstrom) a second image of a pair is no bond of its own.
MAX_BOND_LENGTH = 3.5
# Cell translations searched around the minimum image of a bonded pair.
_IMAGE_OFFSETS = list(itertools.product(range(-2, 3), repeat=3))
# Half of the last digit of a fractional coordinate in a CIF file. An atom
# this close to the upper face would be written at 1 instead of 0.
_FACE_TOLERANCE = 5e-6


def _cells(atoms):
    """Return the unit cell in which each atom lies, shape ``(n, 3)``."""
    scaled = atoms.get_scaled_positions(wrap=False)
    return np.floor(scaled + _FACE_TOLERANCE).astype(int)


def _periodic_bonds(cell, fractional, pairs, types):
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
    list of pormake.cif.Bond
        One bond per pair, in the order of ``pairs``.
    """
    entries = defaultdict(list)
    for n, (i, j) in enumerate(pairs):
        entries[min(i, j), max(i, j)].append(n)

    bonds = [None] * len(pairs)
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
            image = images[k] if a == i else -images[k]
            bonds[n] = cif.Bond(
                a, b, float(lengths[k]), tuple(image.tolist()), types[n]
            )
    return bonds


class Framework:
    """Hold a fully assembled periodic framework and write it to CIF.

    Bundles the geometry, bonding, and build metadata produced at the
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
        ``located_bbs``, the chosen ``permutations``, the scaler's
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
    bond_images : numpy.ndarray or None
        Lattice translations of the bonds for the current ``atoms``. Fold
        atoms with :meth:`wrap`, which keeps them up to date.
    """

    def __init__(
        self, atoms, bonds, bond_types, info, wrap=True, bond_images=None
    ):
        """Store copies of the geometry, bonds, and metadata."""
        # Save data to attributes.
        self.atoms = atoms.copy()
        self.bonds = bonds.copy()
        self.bond_types = copy.deepcopy(bond_types)
        self.info = copy.deepcopy(info)
        self.bond_images = None
        if bond_images is not None:
            self.bond_images = np.array(bond_images, dtype=int).reshape(-1, 3)
            if len(self.bond_images) != len(self.bonds):
                raise ValueError(
                    f"{len(self.bond_images)} bond images were given for "
                    f"{len(self.bonds)} bonds"
                )

        if wrap:
            self.wrap()

    def wrap(self):
        """Fold all atoms into the unit cell.

        Atoms move by whole lattice vectors only, so no distance changes.
        An atom on a face ends up at the lower one: fractional coordinates
        are at least 0 and less than 1, except that up to 5e-6 below 0 is
        left alone as noise. Modifies ``atoms`` and ``bond_images``.
        """
        cells = _cells(self.atoms)
        self.atoms.positions -= cells @ self.atoms.cell.array
        self.bond_images = self._shifted_images(cells)

    def _shifted_images(self, cells):
        """Return the bond images after moving atoms by ``-cells``."""
        if self.bond_images is None:
            return None
        i, j = self.bonds.T
        return self.bond_images + cells[j] - cells[i]

    def _bonds_for_cif(self, fractional, cells):
        """Return the bonds between atoms folded by ``-cells``."""
        cell = self.atoms.cell.array
        images = self._shifted_images(cells)
        if images is None:
            return _periodic_bonds(
                cell, fractional, self.bonds, self.bond_types
            )
        i, j = self.bonds.T
        vectors = (fractional[j] + images - fractional[i]) @ cell
        return [
            cif.Bond(int(a), int(b), float(length), tuple(image), bond_type)
            for a, b, length, image, bond_type in zip(
                i,
                j,
                np.linalg.norm(vectors, axis=1),
                images.tolist(),
                self.bond_types,
                strict=True,
            )
        ]

    def write_cif(self, filename):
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
            If the bonds are inconsistent with the atoms. An existing file
            is left untouched.
        """
        path = cif.cif_path(filename)
        cells = _cells(self.atoms)
        fractional = self.atoms.get_scaled_positions(wrap=False) - cells
        cif.write_cif(
            path,
            name=path.stem,
            cell=self.atoms.cell,
            symbols=self.atoms.get_chemical_symbols(),
            # Adding 0 turns -0.0 into 0.0.
            fractional=fractional.round(5) + 0.0,
            charges=self.atoms.get_initial_charges(),
            bonds=self._bonds_for_cif(fractional, cells),
            comments=self._cif_comments(),
        )

    def _cif_comments(self):
        """Describe the build for the comment block of the CIF file."""
        topology = self.info["topology"]
        located_bbs = self.info["located_bbs"]

        comments = ["Generated by pormake.", f"{topology}", "Building blocks:"]
        for i in topology.node_indices:
            t = topology.node_types[i]
            comments.append(f"    Node {i}, Type {t}, {located_bbs[i]}")
        for i in topology.edge_indices:
            t = tuple(topology.edge_types[i])
            comments.append(f"    Edge {i}, Type {t}, {located_bbs[i]}")
        comments += [
            f"Relax obj value: {self.info['relax_obj']:.3f}",
            f"Max RMSD: {self.info['max_rmsd']:.3f}",
            f"Mean RMSD: {self.info['mean_rmsd']:.3f}",
        ]
        return comments

    def view(self, *args, **kwargs):
        """Open the framework atoms in an ASE viewer.

        Thin convenience wrapper around :func:`ase.visualize.view` for
        quick visual inspection of the assembled structure. Positional
        and keyword arguments are forwarded unchanged to ASE.
        """
        ase.visualize.view(self.atoms, *args, **kwargs)
