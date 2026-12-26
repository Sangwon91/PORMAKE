"""Find rods and sheets that differ only by hydrogen, and tell which one is complete.

X-rays hardly see hydrogen. The same rod of iron, oxygen and carboxylates is in some files
with hydrogen on the oxygen atoms between the metal atoms and in others without. The charge
tells which is right: without hydrogen, the iron would have to be Fe(IV).

- The charge gives each element a usual oxidation state: ``complete``.
- The metal atoms would need a higher charge than they have, and a twin is complete:
  ``incomplete``. Without such a twin, ions in the pores could be the reason, too.
- Anything else: ``unknown``.

If an element has several usual states, one twin that is unknown makes all of them unknown:
cobalt atoms can be Co(II) and Co(III) side by side. The rod of V(IV) oxide in MIL-47 and that
of V(III) hydroxide are both complete.
"""

import itertools
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from functools import reduce

import numpy as np

from pormake.blocks.metals import METAL_LIKE
from pormake.blocks.periodic_block import PeriodicBlock
from pormake.decomposer.matching import Colors
from pormake.decomposer.recognition import shape_of_block
from pormake.decomposer.units import Shape, lay_on
from pormake.decomposer.valence import formal_charge

COMPLETE, INCOMPLETE, UNKNOWN = "complete", "incomplete", "unknown"

# Twins are equal if no other atom is farther from its counterpart (angstrom).
SAME_BLOCK = 1.0

# Oxidation states of metals that are usual between carboxylates, oxide and azolates.
_BY_STATES = {
    (1,): "Li Na K Rb Cs Ag Tl",
    (2,): "Be Mg Ca Sr Ba Ni Zn Cd Hg Pd Pt Pb",
    (3,): "Al Ga In Sc Y La Pr Nd Sm Gd Tb Dy Ho Er Tm Yb Lu Cr Bi",
    (4,): "Ti Zr Hf Th",
    (1, 2): "Cu",
    (2, 3): "Mn Fe Co Eu Ru Rh",
    (3, 4): "Ce",
    (3, 4, 5): "V",
    (4, 5, 6): "U Np",
}
USUAL = {
    symbol: states
    for states, symbols in _BY_STATES.items()
    for symbol in symbols.split()
}
METALS = frozenset(METAL_LIKE) - {"B", "Si", "As"}


def find_twins(blocks: Mapping[str, PeriodicBlock]) -> list[list[str]]:
    """Return groups of blocks with the same atoms, apart from hydrogen.

    One period of a block can be several of its twin.
    """
    alike = defaultdict(list)
    for name, block in blocks.items():
        counts = Counter(block.atoms.numbers.tolist())
        counts.pop(1, None)
        n = reduce(math.gcd, counts.values())
        key = tuple(sorted((k, v // n) for k, v in counts.items()))
        alike[block.periodicity, key].append((n, name))
    group = {name: [name] for name in blocks}
    for found in alike.values():
        for (n, a), (m, b) in itertools.combinations(sorted(found), 2):
            if (
                group[a] is not group[b]
                and m % n == 0
                and _has_other_hydrogen(blocks[a], blocks[b], m // n)
                and are_twins(blocks[a], blocks[b], m // n)
            ):
                group[a] += group[b]
                for name in group[b]:
                    group[name] = group[a]
    return [
        names
        for first, names in group.items()
        if names[1:] and names[0] == first
    ]


def are_twins(a: PeriodicBlock, b: PeriodicBlock, n: int = 1) -> bool:
    """Return whether ``n`` periods of a block are another one without hydrogen."""
    colors = Colors()
    target = colors.paint(_without_hydrogen(b))
    for i in range(1, n + 1):
        if n % i or (a.periodicity == 1 and i < n):
            continue
        repeats = (i, n // i)[: a.periodicity]
        long = a.fitted(repeats, np.array(repeats)[:, None] * a.lattice)
        shape = colors.paint(_without_hydrogen(long))
        if lay_on(shape, target, SAME_BLOCK) is not None:
            return True
    return False


def judge_hydrogen(twins: Sequence[PeriodicBlock]) -> list[str]:
    """Return which of the blocks of a group have all their hydrogen."""
    found = []
    for block in twins:
        charge = _charge_of_metals(block)
        metals = Counter(
            s for s in block.atoms.get_chemical_symbols() if s in METALS
        )
        if charge is None or not set(metals) <= set(USUAL):
            return [UNKNOWN] * len(twins)
        usual = {
            sum(
                n * state
                for n, state in zip(metals.values(), each, strict=True)
            )
            for each in itertools.product(*(USUAL[s] for s in metals))
        }
        if charge > max(usual):
            found.append(INCOMPLETE)
        else:
            found.append(COMPLETE if charge in usual else UNKNOWN)
        several = len(usual) > 1
    if COMPLETE not in found or (several and UNKNOWN in found):
        return [UNKNOWN] * len(twins)
    return found


def _has_other_hydrogen(a: PeriodicBlock, b: PeriodicBlock, n: int) -> bool:
    """Return whether ``n`` periods of a block have more or less hydrogen."""
    counts = [int(np.sum(block.atoms.numbers == 1)) for block in (a, b)]
    return n * counts[0] != counts[1]


def _without_hydrogen(block: PeriodicBlock) -> Shape:
    """Return the shape of a block without its hydrogen atoms."""
    keep = block.atoms.numbers != 1
    new = np.cumsum(keep) - 1
    bonds = [(new[i], new[j]) for i, j in block.bonds if keep[i] and keep[j]]
    return shape_of_block(
        PeriodicBlock.from_atoms(block.name, block.atoms[keep], bonds)
    )


def _charge_of_metals(block: PeriodicBlock) -> int | None:
    """Return the charge that the metal atoms need for a neutral block, or None.

    A connection point counts as hydrogen, which has as many bonds. On a metal
    atom, it is a ligand without charge.
    """
    symbols = block.atoms.get_chemical_symbols()
    near = defaultdict(list)
    for i, j in block.bonds.tolist():
        near[i].append(j)
        near[j].append(i)
    done = {i for i, s in enumerate(symbols) if s in METALS}
    done |= {
        i for i, s in enumerate(symbols) if s == "X" and set(near[i]) <= done
    }
    total = 0
    for first in range(len(symbols)):
        if first in done:
            continue
        ligand = [first]
        done.add(first)
        for i in ligand:
            new = [j for j in dict.fromkeys(near[i]) if j not in done]
            done.update(new)
            ligand += new
        place = {i: n for n, i in enumerate(ligand)}
        charge = formal_charge(
            [int(block.atoms.numbers[i]) or 1 for i in ligand],
            [
                (place[i], place[j])
                for i, j in block.bonds.tolist()
                if i in place and j in place
            ],
        )
        if charge is None:
            return None
        total -= charge.value
    return total
