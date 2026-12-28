"""Tell which rods, sheets and linkers have atoms that cannot be.

Files of crystals have mistakes, and a program that cuts blocks from them takes the
mistakes along: two positions of one disordered atom, an element that was mixed up,
hydrogen that nobody wrote down. add_periodic_blocks.py asks this module about every block.

A block is wrong here if it has other atoms or other bonds than the material. One whose atoms
are all there but lie a little off is not: a carboxylate with C-O of 1.10 angstrom still is
one. With 1.00 it is not, because no error of a good crystal is so large: two places of an
atom are mixed there. Two things are not judged, because the file does not tell: hydrogen on
oxygen, and solvent on metal atoms.
"""

import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import ase
import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.neighborlist import neighbor_list
from numpy.typing import NDArray

from pormake.blocks.building_block import BuildingBlock
from pormake.blocks.metals import METAL_LIKE
from pormake.blocks.periodic_block import PeriodicBlock

Block = PeriodicBlock | BuildingBlock
Vector = NDArray[np.float64]

# Boron, silicon and arsenic form covalent bonds here, as in the decomposer.
METALS = frozenset(METAL_LIKE) - {"B", "Si", "As"}

# Atoms are nearer than any bond between them below this share of the sum of their covalent
# radii. The shortest bonds of light atoms are C-O in carbon monoxide, 1.13 angstrom or 0.79 of
# the sum, and N-N in nitrogen, 1.10 or 0.77. The rest is for the errors of crystals.
NEAREST = 0.70
# The same for a metal atom and another atom, and for two metal atoms: two sodium or
# potassium ions so near are one ion at two places. Not for metals that form double or
# triple bonds to oxygen or to each other. The shortest single bonds are those of Ce(IV)
# to the oxygen atoms of its clusters, 2.15 angstrom or 0.80 of the sum.
NEAREST_TO_METAL = 0.79
NEAREST_METALS = 0.72
MULTIPLE = frozenset(
    (
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Rh",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pa",
        "U",
        "Np",
        "Pu",
        "Am",
    )
)
# Oxygen and fluorine atoms on one atom are at least 2.1 angstrom apart, and they do not bond
# each other. A peroxide does, at 1.45, but looks like a water molecule at two places,
# and none of the first 2,237 blocks had one: it is refused as well.
NEAREST_OXYGEN = 1.7

# Neighbours that an atom has at most. Those that are metal atoms do not count.
MOST = {"H": 1, "B": 4, "C": 4, "N": 4, "O": 2, "Si": 4, "P": 4, "S": 4}
MOST |= {"Cl": 4, "As": 4}
# Of a list of bonds, only those up to this multiple of the covalent radii count for it. The
# two phosphorus atoms in a ring of P2N2 are 2.55 angstrom apart and not bonded.
BONDED = 1.15
# The smallest angle between two bonds (degrees), unless they are in a ring of three.
NARROWEST = 75.0

# Next to a metal atom, carbon with one other neighbour has a triple bond to it: cyanide,
# carbon monoxide, acetylide. The longest of these (angstrom). With nitrogen it can only be a
# cyanide, whatever its length. The other atom has at most one more neighbour.
LONGEST_TRIPLE = 1.26
# C-C is 1.20 angstrom in an acetylide and C-N 1.15 in a cyanide. Below this length, a pair of
# carbon atoms between two metal atoms is a cyanide. Acetylide has three or more on each end.
LONGEST_CYANIDE = 1.185
# Metals to which an aromatic carbon atom bonds in crystals of this kind. On another metal,
# such a carbon atom is a nitrogen atom, whose place in a ring is the same.
ON_RINGS = frozenset(
    ("Ni", "Cu", "Ru", "Rh", "Pd", "Ag", "Sn", "Os", "Ir", "Pt", "Au", "Hg")
)

# The bonds of a carboxylate are 1.25 angstrom long, with an angle of 125 degrees. Below the
# first length, a bond is shorter than in carbon monoxide (1.13) by more than the error of a
# crystal. The second is that of C-O in an alcohol (1.43) with the same error.
CARBOXYLATE, WIDEST = (1.08, 1.48), 150.0

# The shape of carbon: how far it lies above the plane of three neighbours (angstrom), and the
# angle from which on two bonds count as straight (degrees).
FLAT, STRAIGHT = 0.25, 160.0
# A tetrahedral atom that lacks hydrogen: all its bonds are at least as long as the first
# number and one is as long as the second (angstrom), and the angles are in this range.
SINGLE = {"C": (1.42, 1.47), "N": (1.42, 1.45), "O": (1.38, 1.40)}
SINGLE |= {"P": (1.70, 1.70), "S": (1.70, 1.70)}
LONGEST_SINGLE = {"C": 1.62, "N": 1.60, "O": 1.55, "P": 1.95, "S": 1.95}
TETRAHEDRAL = (99.0, 121.0)
# The bonds in an aromatic ring (angstrom), and how far its atoms are from a plane.
AROMATIC, OUT_OF_RING = (1.25, 1.49), 0.15

# Bonds to hydrogen as long as in the other bundled blocks, which are from X-rays (angstrom).
RING_CH = 0.95
BOND_TO_HYDROGEN = {"C": 0.97, "N": 0.90, "P": 1.32}
# An added hydrogen atom is at least this far from the atoms that are not next to it.
ROOM = 1.5


@dataclass(frozen=True, eq=False)
class Neighbour:
    """An atom next to another one, and the way to it."""

    atom: int
    symbol: str
    vector: Vector

    @property
    def length(self) -> float:
        """float: The length of the bond (angstrom)."""
        return float(np.linalg.norm(self.vector))


@dataclass(frozen=True, eq=False)
class Lack:
    """Hydrogen atoms that an atom should have.

    ``places`` has the vector to each. It is None if the shape does not say where they
    are, as in a methyl group, which can turn.
    """

    atom: int
    symbol: str
    count: int
    places: Vector | None = None


class Judge:
    """What is wrong with one block.

    Attributes
    ----------
    faults : list of str
        Why its atoms or bonds cannot be, empty if nothing speaks against them.
    lacks : list of Lack
        The hydrogen atoms that are missing on carbon, phosphorus and amines.
    """

    def __init__(self, block: Block) -> None:
        """Look at every atom of a block."""
        self.block = block
        self.symbols: list[str] = block.atoms.get_chemical_symbols()
        self.near: list[list[Neighbour]] = [[] for _ in self.symbols]
        for (i, j), vector in zip(
            block.bonds.tolist(), _bond_vectors(block), strict=True
        ):
            self.near[i].append(Neighbour(j, self.symbols[j], vector))
            self.near[j].append(Neighbour(i, self.symbols[i], -vector))
        self.lacks: list[Lack] = []
        found = [*self._too_near()]
        for i, symbol in enumerate(self.symbols):
            if symbol == "X" or symbol in METALS:
                continue
            found += self._too_many(i)
            found += self._too_odd(i)
            for one in self._lacking(i):
                if isinstance(one, Lack):
                    self.lacks.append(one)
                else:
                    found.append(one)
        self.faults = list(dict.fromkeys(found))

    def _light(self, atom: int) -> list[Neighbour]:
        """Return the neighbours that are not metal atoms."""
        return [n for n in self.near[atom] if n.symbol not in METALS]

    def _too_near(self) -> Iterator[str]:
        """Yield pairs of atoms that lie on each other, bonded or not."""
        atoms = self.block.atoms[[s not in ("X", "H") for s in self.symbols]]
        reach = np.maximum(
            NEAREST_TO_METAL * covalent_radii[atoms.numbers],
            NEAREST_OXYGEN / 2 * np.isin(atoms.symbols, ("O", "F")),
        )
        symbols = atoms.get_chemical_symbols()
        for i, j, distance in zip(
            *neighbor_list("ijd", atoms, reach), strict=True
        ):
            pair = sorted((symbols[i], symbols[j]))
            if distance < _nearest(*pair):
                yield f"{'-'.join(pair)} of {distance:.2f} Å"

    def _too_many(self, atom: int) -> Iterator[str]:
        """Yield why an atom has too many neighbours, or too narrow angles."""
        symbol, light = self.symbols[atom], self._light(atom)
        if symbol == "O":
            # A metal atom can be behind a connection point.
            light = [n for n in light if n.symbol != "X"]
        most = MOST.get(symbol, len(light))
        if symbol != "H" and any(n.symbol == "F" for n in light):
            most = max(most, 6)  # SiF6, PF6
        if symbol == "N" and len(light) < len(self.near[atom]):
            most = 3
        if symbol == "B" and any(n.symbol == "B" for n in light):
            most = 6  # a cage like that of carborane
        light = [n for n in light if n.symbol in "XH" or self._is_near(atom, n)]
        if len(light) > most:
            kinds = "".join(sorted(n.symbol for n in light))
            yield f"{symbol} with too many neighbours ({kinds})"
        for a, b in itertools.combinations(light, 2):
            if a.symbol == b.symbol == "H":
                continue  # X-rays hardly see them.
            angle = _angle(a.vector, b.vector)
            if angle < NARROWEST and all(
                n.atom != b.atom for n in self.near[a.atom]
            ):
                yield f"{a.symbol}-{symbol}-{b.symbol} of {angle:.0f}°"

    def _too_odd(self, atom: int) -> Iterator[str]:
        """Yield what a carbon atom has where two places of its neighbours mix."""
        light = self._light(atom)
        if self.symbols[atom] != "C":
            return
        # Rings of three have single bonds, as in cyclopropane and epoxides.
        heavy = [n for n in light if n.symbol in SINGLE]
        for a, b in itertools.combinations(heavy, 2):
            shortest = min(a.length, b.length)
            if shortest < SINGLE["O"][0] and any(
                n.atom == b.atom and np.allclose(a.vector + n.vector, b.vector)
                for n in self.near[a.atom]
            ):
                ring = "C, {} and {}".format(*sorted((a.symbol, b.symbol)))
                yield f"ring of {ring} with a bond of {shortest:.2f} Å"
        oxygen = [n for n in light if n.symbol == "O"]
        if len(light) == 3 and len(oxygen) == 2:
            least, most = CARBOXYLATE
            for n in oxygen:
                if not least < n.length < most:
                    yield f"C-O of {n.length:.2f} Å"
            angle = _angle(oxygen[0].vector, oxygen[1].vector)
            if angle > WIDEST:
                yield f"O-C-O of {angle:.0f}°"

    def _is_near(self, atom: int, other: Neighbour) -> bool:
        """Return whether a listed bond is as short as a bond."""
        pair = (self.symbols[atom], other.symbol)
        radii = sum(covalent_radii[atomic_numbers[s]] for s in pair)
        return bool(other.length < BONDED * radii)

    def _lacking(self, atom: int) -> Iterator[Lack | str]:
        """Yield the hydrogen that an atom lacks, or what is wrong instead."""
        look = {"C": self._look_at_carbon, "N": self._look_at_nitrogen}
        symbol = self.symbols[atom]
        if symbol in look:
            yield from look[symbol](atom)
        elif symbol == "P" and [n.symbol for n in self.near[atom]] == ["O"] * 3:
            yield self._opposite(atom)

    def _look_at_carbon(self, atom: int) -> Iterator[Lack | str]:
        light = self._light(atom)
        if not light:
            yield "C with metal atoms only"
        elif len(light) < len(self.near[atom]):
            yield from self._look_at_carbon_on_metal(atom, light)
        elif len(light) == 1:
            yield Lack(atom, "C", 3)
        elif len(light) == 2 and (
            _angle(light[0].vector, light[1].vector) < STRAIGHT
        ):
            if self._is_in_ring(atom):
                yield self._opposite(atom, RING_CH)
            elif self._is_tetrahedral(atom):
                yield self._across(atom)
            else:
                # Also carbon with two oxygen atoms. It need not be formate: R447 had
                # lost the CF3 group that the same rod has in another crystal.
                yield "C with two neighbours that suits no group"
        elif len(light) == 3 and _height(light) > FLAT:
            symbols = [n.symbol for n in light]
            shortest = min(n.length for n in light if n.symbol not in "XH")
            # A carboxylate should be flat, but has the right atoms.
            if symbols.count("O") == 2:
                return
            if symbols.count("H") == 1 and shortest < SINGLE["C"][0]:
                yield "CH next to a double bond that is not flat"
                return
            if self._is_tetrahedral(atom):
                yield self._opposite(atom)
            else:
                yield "C with three neighbours that suits no group"

    def _look_at_carbon_on_metal(
        self, atom: int, light: Sequence[Neighbour]
    ) -> Iterator[str]:
        metals = {n.symbol for n in self.near[atom]} & METALS
        shortest = min(n.length for n in light)
        if len(light) == 2 and not metals & ON_RINGS and shortest > AROMATIC[0]:
            yield "C in the place of N in a ring"
        if len(light) > 1 or light[0].symbol == "X":
            return
        (other,) = light
        is_flat = len(self._light(other.atom)) > 2
        if other.symbol != "N" and (is_flat or other.length > LONGEST_TRIPLE):
            yield f"C on a metal atom, {other.length:.2f} Å from {other.symbol}"
        elif (
            other.symbol == "C"
            and other.length < LONGEST_CYANIDE
            and len(self._light(other.atom)) == 1
            and all(1 < len(self.near[i]) < 4 for i in (atom, other.atom))
        ):
            yield "C in the place of N in a cyanide"

    def _look_at_nitrogen(self, atom: int) -> Iterator[Lack | str]:
        near, light = self.near[atom], self._light(atom)
        carbon = [n for n in light if n.symbol == "C"]
        if not light:
            # Manganese and its neighbours form nitrides, with a bond of 1.5.
            if not {n.symbol for n in near} <= MULTIPLE:
                yield "N with metal atoms only"
        elif len(near) < 4 and all(n.symbol in "CHX" for n in light):
            if not carbon or not all(
                n.length >= SINGLE["C"][0] and self._is_saturated(n.atom)
                for n in carbon
            ):
                return
            missing = 4 - len(near)
            if len(light) == len(near) and "X" not in {n.symbol for n in near}:
                # Without a metal atom, a lone pair takes one of the four places.
                if missing > 1:
                    yield Lack(atom, "N", missing - 1)
            elif missing == 1:
                yield self._opposite(atom)
            elif missing == 2:
                yield self._across(atom)
            else:
                yield Lack(atom, "N", missing)
        elif [n.symbol for n in light] == ["O"] and light[0].length > SINGLE[
            "O"
        ][0]:
            yield Lack(atom, "N", 2)

    def _is_saturated(self, atom: int) -> bool:
        """Return whether carbon has four neighbours, or lacks only hydrogen."""
        return len(self.near[atom]) == 4 or (
            len(self.near[atom]) > 1 and self._is_tetrahedral(atom)
        )

    def _is_tetrahedral(self, atom: int) -> bool:
        """Return whether all bonds of an atom are single bonds."""
        near = self.near[atom]
        heavy = [n for n in near if n.symbol not in ("X", "H")]
        if any(n.symbol not in SINGLE for n in heavy):
            return False
        least, most = TETRAHEDRAL
        return (
            all(
                SINGLE[n.symbol][0] <= n.length <= LONGEST_SINGLE[n.symbol]
                for n in heavy
            )
            and any(n.length >= SINGLE[n.symbol][1] for n in heavy)
            and all(
                least < _angle(a.vector, b.vector) < most
                for a, b in itertools.combinations(near, 2)
            )
        )

    def _is_in_ring(self, atom: int) -> bool:
        """Return whether an atom is in a flat ring of five or six atoms."""

        def close(atoms: list[int], places: list[Vector]) -> bool:
            for n in self.near[atoms[-1]]:
                shortest, longest = AROMATIC
                if n.symbol in ("O", "S"):
                    longest = 1.80
                elif n.symbol not in ("C", "N"):
                    continue
                if not shortest < n.length < longest:
                    continue
                place = places[-1] + n.vector
                if n.atom == atom:
                    if (
                        len(atoms) > 4
                        and np.linalg.norm(place) < 0.01
                        and _roughness(places) < OUT_OF_RING
                    ):
                        return True
                elif (
                    n.atom not in atoms
                    and len(atoms) < 6
                    and close([*atoms, n.atom], [*places, place])
                ):
                    return True
            return False

        return close([atom], [np.zeros(3)])

    def _opposite(self, atom: int, length: float | None = None) -> Lack:
        """Return one hydrogen atom that points away from all neighbours."""
        symbol = self.symbols[atom]
        away = -sum(_unit(n.vector) for n in self.near[atom])
        length = length or BOND_TO_HYDROGEN[symbol]
        return Lack(atom, symbol, 1, length * _unit(away)[np.newaxis])

    def _across(self, atom: int) -> Lack:
        """Return the two hydrogen atoms of a CH2 or NH2 group."""
        symbol = self.symbols[atom]
        a, b = (_unit(n.vector) for n in self.near[atom])
        half = np.radians(109.47 / 2)
        up = np.sin(half) * _unit(np.cross(a, b))
        away = -np.cos(half) * _unit(a + b)
        places = BOND_TO_HYDROGEN[symbol] * np.array([away + up, away - up])
        return Lack(atom, symbol, 2, places)


def complete(block: Block, lacks: Sequence[Lack]) -> Block | None:
    """Return a block with the hydrogen atoms that it lacks.

    They and their bonds follow the other atoms, whose numbers stay the same. The
    result is None if a place is not certain or not free, or if the block is wrong then.
    """
    atoms, bonds = block.atoms.copy(), block.bonds.tolist()
    for lack in lacks:
        if lack.places is None:
            return None
        for place in lack.places:
            bonds.append([lack.atom, len(atoms)])
            atoms += ase.Atoms(
                "H", positions=[block.atoms.positions[lack.atom] + place]
            )
    types = [*block.bond_types, *["S"] * (len(bonds) - len(block.bonds))]
    full: Block
    if isinstance(block, PeriodicBlock):
        full = PeriodicBlock.from_atoms(atoms, block.name, bonds, types)
    else:
        full = BuildingBlock.from_atoms(atoms, block.name, bonds, types)
    judge = Judge(full)
    if judge.faults or judge.lacks or not _has_room(judge, len(block.atoms)):
        return None
    return full


def _has_room(judge: Judge, first: int) -> bool:
    """Return whether no atom is in the way of those from ``first`` on."""
    atoms = judge.block.atoms
    rows = zip(*neighbor_list("ijd", atoms, ROOM), strict=True)
    for i, j, _ in rows:
        if i < first or judge.symbols[j] == "X":
            continue
        (owner,) = judge.near[i]
        if j != owner.atom and all(n.atom != j for n in judge.near[owner.atom]):
            return False
    return True


def _bond_vectors(block: Block) -> Vector:
    """Return the vector from the first to the second atom of each bond."""
    if isinstance(block, PeriodicBlock):
        return block.bond_vectors
    first, second = np.reshape(block.bonds, (-1, 2)).T
    vectors: Vector = (
        block.atoms.positions[second] - block.atoms.positions[first]
    )
    return vectors


def _nearest(a: str, b: str) -> float:
    """Return the distance below which two atoms are at one place."""
    radii = (
        covalent_radii[atomic_numbers[a]] + covalent_radii[atomic_numbers[b]]
    )
    n_metals = (a in METALS) + (b in METALS)
    if {a, b} <= {"O", "F"}:
        return NEAREST_OXYGEN
    if n_metals and {a, b} & METALS <= MULTIPLE:
        return 0.0
    return float((NEAREST, NEAREST_TO_METAL, NEAREST_METALS)[n_metals] * radii)


def _unit(vector: Vector) -> Vector:
    """Return a vector of length 1."""
    unit: Vector = vector / np.linalg.norm(vector)
    return unit


def _angle(a: Vector, b: Vector) -> float:
    """Return the angle between two vectors in degrees."""
    return float(np.degrees(np.arccos(np.clip(_unit(a) @ _unit(b), -1, 1))))


def _height(near: Sequence[Neighbour]) -> float:
    """Return how far an atom lies above the plane of its three neighbours."""
    a, b, c = (n.vector for n in near)
    normal = np.cross(b - a, c - a)
    return float(abs(a @ normal) / np.linalg.norm(normal))


def _roughness(places: Sequence[Vector]) -> float:
    """Return how far points are from their common plane on average."""
    centred = np.array(places) - np.mean(places, axis=0)
    return float(np.linalg.svd(centred)[1][-1] / len(places) ** 0.5)
