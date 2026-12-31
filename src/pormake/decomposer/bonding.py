"""Find the bonds of a crystal from the distances between its atoms.

The usual bond limit is 1.2 times the sum of the covalent radii. For Cl–Cl,
Br–Br and I–I it is narrower to separate molecules and neighboring halides.
Bonds from metals to donors such as oxygen are softer and may be a little
longer. For large metal atoms this limit is so wide
that it includes the atoms behind the ones they are bonded to, and hydrogen atoms
may come close to more than one atom. Metal ions that share an oxygen atom can be as
close as bonded ones. Such pairs are taken out again.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from ase.data import covalent_radii
from numpy.typing import NDArray

from ..assembly.bond_lengths import METAL_RANGE, SOUND_RANGE
from ..assembly.contacts import touching_pairs
from ..blocks.metals import MAX_METAL_BOND, METAL_BOND_SCALE
from .elements import (
    CARBON,
    HALOGEN_BOND_SCALE,
    HEAVY_HALOGENS,
    HYDROGEN,
    OXYGEN,
    PHOSPHORUS,
    is_metal,
)
from .graph import Bond, Cell, Copy, add, subtract

# Atoms closer than this multiple of the sum of their radii are bonded.
BOND_SCALE = 1.2

# Metal ions that share an N, O or F atom are often as close without a bond, such as
# two sodium ions between the same oxygen atoms. Real bonds are much shorter there.
BRIDGED_BOND_SCALE = 0.9
MAX_BRIDGED_BOND = 3.0

# The distances between metal atoms and N or O in the bundled building blocks have
# a gap from 1.28 to 1.36 times the radii. The second oxygen atom of a carboxylate
# on Cd is just below it. For the largest metal atoms the radii are so generous
# that the wider limit holds only up to a distance (angstrom).
DONOR_BOND_SCALE = 1.28
MAX_LONG_BOND = 2.8

# Contacts up to this multiple are reported, those between two metal atoms up to
# BOND_SCALE. No two carbon atoms of different molecules are as close as that (2.05
# angstrom).
CONTACT_SCALE = 1.35

# For unlike donors or an extended contact the farther one is behind the
# nearer one when their relative distances differ by more than this factor.
_BEHIND = 1.05
# Adjacent carbons held side by side have similar metal–carbon distances.
_SIDE_ON = 1.10
# As for a rigid C–C bond in forms.py, in units of the radius sum.
_SHORT_CC = 0.93

# The donors that bring two metal ions close to each other: N, O and F.
_SMALL_DONORS = frozenset({7, 8, 9})
# Elements that donate electrons to metal atoms.
_DONORS = frozenset({7, 8, 9, PHOSPHORUS, 16, 17, 34, 35, 53})


# A pair of atoms that are a little too far apart for a bond: both, the image of the
# second one, and the distance (angstrom).
type Contact = tuple[int, int, Cell, float]
# An omitted metal–carbon contact and the retained carbon, relative to the metal.
type _SideOnContact = tuple[Contact, Copy]
# For every atom the atoms bonded to it with their images, and how long the bonds are in
# units of the sum of the radii.
type _Near = Mapping[int, dict[Copy, float]]


@dataclass(frozen=True)
class OxygenChoice:
    """Evidence needed if the file changes the inferred bonds.

    The oxygen and competing carbons are relative to the metal. The
    supporting carbons lie in the cells seen from the oxygen.
    """

    bond: Bond
    carbon: int
    screened: list[Copy]
    anchors: list[Copy]


@dataclass(frozen=True)
class Bonds:
    """Bonded pairs of atoms with the image of the second one.

    Attributes
    ----------
    ends : numpy.ndarray of int, shape (m, 2)
        The two atoms.
    images : numpy.ndarray of int, shape (m, 3)
        Cell of the second atom relative to the first.
    contacts : list of (int, int, tuple, float)
        Pairs of atoms except hydrogen that are a little too far apart for a
        bond, with the image of the second atom and the distance. Metal atoms
        count together with donors and with each other.
    competing : list of OxygenChoice
        Metal, oxygen and carbon indices where the oxygen has an independent
        ligand bond but a questionable metal–carbon contact lies closer.
    side_on : list
        Short contacts to the second carbon of a possible side-on pair.
    """

    ends: NDArray[np.int64]
    images: NDArray[np.int64]
    contacts: list[Contact]
    competing: list[OxygenChoice]
    side_on: list[_SideOnContact]

    def competition_warnings(
        self, labels: Sequence[str], *, added: set[Bond] | None = None
    ) -> list[str]:
        """Warn about uncertain contacts only where distances decided."""
        choices = [
            (item.bond[0], item.bond[1], item.carbon)
            for item in self.competing
            if added is None or item.bond in added
        ]
        warnings = []
        if choices:
            i, o, c = min(choices)
            warnings.append(
                f"The inferred {labels[i]}–{labels[o]} bond has a competing "
                f"contact with {labels[c]}. Check the carbon positions and "
                "metal coordination against the original structure."
            )
        # A typed bond list decides which carbon contacts to include.
        if added is not None:
            return warnings
        contacts = {
            f"Bond inference omitted the short {labels[i]}–{labels[b]} "
            f"contact ({distance:.3f} Å) because {labels[i]} is closer "
            f"to {labels[a]}. Check whether the metal coordinates both "
            f"ends of {labels[a]}–{labels[b]} in the original structure."
            for (i, b, _, distance), (a, _) in self.side_on
        }
        return warnings + sorted(contacts)


def find_bonds(
    numbers: NDArray[np.integer],
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    *,
    excluded: set[Bond] | None = None,
) -> Bonds:
    """Return the bonds of a periodic structure.

    Parameters
    ----------
    numbers : numpy.ndarray of int
        Atomic numbers.
    positions : numpy.ndarray of shape (n, 3)
        Cartesian coordinates in angstrom, in any unit cell.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    excluded : set of bonds, optional
        Inferred metal–oxygen bonds whose support the file contradicts.

    Returns
    -------
    Bonds
        Every bond once, in the order of the atoms. Longer contacts between
        heavy halogens are recorded separately like other close contacts.
    """
    numbers = np.asarray(numbers)
    radii = covalent_radii[numbers]
    first, second, distances, images = touching_pairs(
        np.asarray(positions, dtype=float), cell, CONTACT_SCALE * radii
    )
    # A cell translation must not move an anchor across a shell boundary.
    ratios = np.round(distances / (radii[first] + radii[second]), 12)
    near: defaultdict[int, dict[Copy, float]] = defaultdict(dict)
    contacts: list[Contact] = []
    metal = [is_metal(n) for n in numbers.tolist()]
    for i, j, image, distance, ratio in zip(
        first.tolist(),
        second.tolist(),
        images.tolist(),
        distances.tolist(),
        ratios.tolist(),
        strict=True,
    ):
        image = tuple(image)
        both = metal[i] and metal[j]
        to_donor = (metal[i] and numbers[j] in _DONORS) or (
            metal[j] and numbers[i] in _DONORS
        )
        if both:
            is_bond = ratio <= METAL_BOND_SCALE and distance <= MAX_METAL_BOND
        elif numbers[i] == numbers[j] and numbers[i] in HEAVY_HALOGENS:
            is_bond = ratio <= HALOGEN_BOND_SCALE
        else:
            is_bond = ratio <= BOND_SCALE or (
                to_donor
                and ratio <= DONOR_BOND_SCALE
                and distance <= MAX_LONG_BOND
            )
        if is_bond:
            near[i][j, image] = ratio
        elif (i, (0, 0, 0)) < (j, image) and (
            to_donor
            or (both and ratio <= BOND_SCALE)
            or not (metal[i] or metal[j] or HYDROGEN in numbers[[i, j]])
        ):
            contacts.append((i, j, image, distance))

    _keep_one_bond_per_hydrogen(numbers, near, metal)
    _part_bridged_phosphorus(numbers, near, metal)
    competing, side_on = _drop_atoms_behind_others(numbers, near, metal)
    if excluded:
        for entry in competing:
            if entry.bond in excluded:
                _remove(near, *entry.bond)
        competing = [entry for entry in competing if entry.bond not in excluded]
    _part_bridged_metals(numbers, near, metal)
    bonds = sorted(
        (i, j, image)
        for i, around in near.items()
        for j, image in around
        if i < j or (i == j and image > (0, 0, 0))
    )
    contacts = [
        contact
        for contact in contacts
        if not _shares_neighbor(near, *contact[:3])
    ]
    return Bonds(
        np.array([bond[:2] for bond in bonds], dtype=int).reshape(-1, 2),
        np.array([bond[2] for bond in bonds], dtype=int).reshape(-1, 3),
        contacts,
        competing,
        side_on,
    )


def _remove(near: _Near, i: int, j: int, image: Cell) -> None:
    """Take out a bond in both directions."""
    near[i].pop((j, image), None)
    near[j].pop((i, subtract((0, 0, 0), image)), None)


def _keep_one_bond_per_hydrogen(
    numbers: NDArray[np.integer], near: _Near, metal: Sequence[bool]
) -> None:
    """Leave every hydrogen atom the bond that is shortest for its partner.

    Metal atoms and other hydrogen atoms count only without anything else. A
    hydrogen atom that has only metal atoms around it may bridge them.
    """
    for i in np.flatnonzero(numbers == HYDROGEN).tolist():
        heavy = {
            key: ratio
            for key, ratio in near[i].items()
            if not metal[key[0]] and numbers[key[0]] != HYDROGEN
        }
        metals = {key: r for key, r in near[i].items() if metal[key[0]]}
        if heavy:
            kept = {min(heavy, key=lambda key: (round(heavy[key], 4), key))}
        elif metals:
            kept = set(metals)
        else:
            continue
        for j, image in list(near[i]):
            if (j, image) not in kept:
                _remove(near, i, j, image)


def _part_bridged_phosphorus(
    numbers: NDArray[np.integer], near: _Near, metal: Sequence[bool]
) -> None:
    """A metal binds a phosphate or phosphonate through the oxygen it shares.

    For large ions, even phosphorus can be within reach. Remove that diagonal
    before comparing distances so it cannot displace a real metal–oxygen bond.
    """
    for p in np.flatnonzero(numbers == PHOSPHORUS).tolist():
        neighbors = sorted(numbers[j] for j, _ in near[p] if not metal[j])
        if neighbors not in ([CARBON, OXYGEN, OXYGEN, OXYGEN], [OXYGEN] * 4):
            continue
        bridged = {
            (i, add(cell, step))
            for o, cell in near[p]
            if numbers[o] == OXYGEN
            for i, step in near[o]
            if metal[i]
        }
        for i, image in bridged.intersection(near[p]):
            _remove(near, p, i, image)


def _drop_atoms_behind_others(
    numbers: NDArray[np.integer], near: _Near, metal: Sequence[bool]
) -> tuple[list[OxygenChoice], list[_SideOnContact]]:
    """Remove screened neighbors in both directions after testing each metal.

    For two like donors in ordinary bonding range, a metal above their bond
    can bind both even when it lies nearer one end. Carbon also needs similar
    distances to rule out the diagonal of a metallacycle. Return oxygen
    choices and possible side-on carbon contacts for the warnings.
    """
    competing = []
    side_on = []
    for i in [i for i in near if metal[i]]:
        behind: dict[Copy, list[Copy]] = defaultdict(list)
        for (b, cell_b), far in near[i].items():
            if metal[b]:
                continue
            for (a, step), between in near[b].items():
                if metal[a]:
                    continue
                close = near[i].get((a, add(cell_b, step)))
                if close is None:
                    continue
                if numbers[a] == numbers[b] and (
                    numbers[a] == CARBON
                    or (numbers[a] in _DONORS and far <= BOND_SCALE)
                ):
                    # An obtuse angle at a puts the projection beyond a.
                    radius = covalent_radii[numbers[a]]
                    scale = covalent_radii[numbers[i]] + radius
                    hidden = (far**2 - close**2) * scale**2 > (
                        2 * radius * between
                    ) ** 2 or (numbers[a] == CARBON and far > close * _SIDE_ON)
                else:
                    # A carbon atom holds no metal atom beside its own donor.
                    has_donor = numbers[b] == CARBON and numbers[a] in _DONORS
                    hidden = far > close * (1.0 if has_donor else _BEHIND)
                if hidden:
                    behind[b, cell_b].append((a, add(cell_b, step)))

        # Evaluate all competing sites before removing anything. A discarded
        # carbon cannot in turn decide which ligand oxygen the metal loses.
        side_on.extend(_possible_side_on(numbers, near, i, behind))
        remove = []
        for key in behind:
            choice = _oxygen_choice(numbers, near, i, key, behind)
            if choice is None:
                remove.append(key)
            else:
                competing.append(choice)
        for key in remove:
            _remove(near, i, *key)
    return competing, side_on


def _possible_side_on(
    numbers: NDArray[np.integer],
    near: _Near,
    metal: int,
    behind: Mapping[Copy, list[Copy]],
) -> list[_SideOnContact]:
    """Find short M–C contacts lost only because the distances differ.

    A metal can project onto a short C–C bond even if it lies much closer
    to one end. Keep the inferred graph. Flag the uncertainty only if the
    nearer carbon survives as the sole screen, both have three nonmetal
    neighbors and both M–C distances are within the radii.
    """
    contacts = []
    radius = covalent_radii[CARBON]
    scale = covalent_radii[numbers[metal]] + radius
    shell = near[metal]
    for (b, shift), screens in behind.items():
        if numbers[b] != CARBON or len(screens) != 1 or screens[0] in behind:
            continue
        a, image = screens[0]
        close, far = shell[a, image], shell[b, shift]
        if numbers[a] != CARBON or not METAL_RANGE[0] <= close < far <= 1:
            continue
        cc = near[b][a, subtract(image, shift)]
        if not SOUND_RANGE[0] <= cc < _SHORT_CC:
            continue
        if (far**2 - close**2) * scale**2 > (2 * radius * cc) ** 2:
            continue
        if all(
            sum(not is_metal(int(numbers[j])) for j, _ in near[c]) == 3
            for c in (a, b)
        ):
            contacts.append(((metal, b, shift, float(far * scale)), (a, image)))
    return contacts


def _oxygen_choice(
    numbers: NDArray[np.integer],
    near: _Near,
    metal: int,
    oxygen: Copy,
    behind: Mapping[Copy, list[Copy]],
) -> OxygenChoice | None:
    """Keep an ordinary metal–O bond to a separately attached ligand.

    Every screening atom must be a carbon that was itself screened or
    lies closer than the lower limit for a normal metal–carbon joint.
    """
    o, cell = oxygen
    shell = near[metal]
    if (
        numbers[o] != OXYGEN
        or not METAL_RANGE[0] <= shell[oxygen] <= BOND_SCALE
    ):
        return None
    screened = []
    for key in behind[oxygen]:
        if numbers[key[0]] != CARBON:
            return None
        if shell[key] >= METAL_RANGE[0]:
            if key not in behind:
                return None
            screened.append(key)
    anchors = [
        (c, step)
        for (c, step), ratio in near[o].items()
        if numbers[c] == CARBON
        and SOUND_RANGE[0] <= ratio <= SOUND_RANGE[1]
        and (c, add(cell, step)) not in shell
    ]
    if not anchors:
        return None
    return OxygenChoice(
        (metal, o, cell), min(behind[oxygen])[0], screened, anchors
    )


def _part_bridged_metals(
    numbers: NDArray[np.integer], near: _Near, metal: Sequence[bool]
) -> None:
    """Take out bonds between metal atoms that only a small donor holds together."""
    for i in [i for i in near if metal[i]]:
        if not any(metal[j] for j, _ in near[i]):
            continue
        donors = [key for key in near[i] if numbers[key[0]] in _SMALL_DONORS]
        bridged = {
            (j, add(cell, step))
            for (b, cell) in donors
            for (j, step) in near[b]
            if metal[j]
        }
        for (j, image), ratio in list(near[i].items()):
            if not metal[j] or (j, image) not in bridged:
                continue
            distance = ratio * (
                covalent_radii[numbers[i]] + covalent_radii[numbers[j]]
            )
            if ratio > BRIDGED_BOND_SCALE or distance > MAX_BRIDGED_BOND:
                _remove(near, i, j, image)


def _shares_neighbor(near: _Near, i: int, j: int, image: Cell) -> bool:
    """Return whether two atoms are already joined through a third one.

    This is so for the second oxygen atom of a carboxylate that holds a metal
    atom with the first, whose distance has no meaning of its own.
    """
    around = {(k, add(image, step)) for k, step in near[j]}
    return any(
        (b, add(cell, step)) in around
        for (a, cell) in near[i]
        for (b, step) in near[a]
    ) or bool(around & set(near[i]))
