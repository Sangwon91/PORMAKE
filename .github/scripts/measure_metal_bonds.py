"""Measure how long the bonds of metal atoms to linkers are, for nodes of one atom.

It prints the table of src/pormake/blocks/metal_bonds.py from the CIF files of a folder:

    uv run python .github/scripts/measure_metal_bonds.py core-mof-2019-asr \\
        --leave-out tests/data/samples/*.txt | uv run ruff format -

A bond counts if the metal atom has only nitrogen and oxygen atoms around it, in about one of
the coordinations of pormake.single_atom, and if the nitrogen or oxygen atom belongs to a
linker, which means that it is bonded to carbon, nitrogen, phosphorus or sulfur, too. So
oxides, hydroxides and water do not count, as the first two are much closer to the metal. Crystals
of one family, whose names begin with the same six letters, count once: otherwise materials that
were measured often would decide. Each value is the median over the families, as some crystals have
wrong elements or disorder.
"""

import argparse
import statistics
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.io.cif import parse_cif

from pormake.blocks.metals import is_metal
from pormake.blocks.single_atoms import GEOMETRIES

# Fewer families than this say too little.
MIN_FAMILIES = 3

# How far the angles may be from the ideal ones (degrees, root mean square).
MAX_ANGLE_ERROR = 10.0

# A neighbor is not farther than this many times the sum of the radii, and than
# this many times the distance of the closest one.
REACH, SPREAD = 1.3, 1.25

# Atoms of a linker are bonded if they are closer than this (angstrom).
IN_LINKER = 1.95

DONORS = ("N", "O")
IMAGES = np.array(list(product((-1, 0, 1), repeat=3)))

Bond = tuple[str, str, str, float]


def _angles(directions: np.ndarray) -> np.ndarray:
    """Return all angles between some directions, the smallest first."""
    units = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    cosines = (units @ units.T)[np.triu_indices(len(units), 1)]
    return np.sort(np.degrees(np.arccos(np.clip(cosines, -1, 1))))


@cache
def _ideal_angles() -> dict[str, np.ndarray]:
    return {
        name: _angles(np.array(points, dtype=float))
        for name, points in GEOMETRIES.items()
    }


def recognize(directions: np.ndarray) -> str | None:
    """Return the coordination that some directions are closest to, if any."""
    angles = _angles(directions)
    errors = {
        name: np.sqrt(np.mean((angles - ideal) ** 2))
        for name, ideal in _ideal_angles().items()
        if len(ideal) == len(angles)
    }
    best = min(errors, key=errors.__getitem__, default=None)
    return best if best and errors[best] <= MAX_ANGLE_ERROR else None


def bonds_of(path: Path) -> list[Bond]:
    """Return element, coordination, donor and mean length for each metal atom."""
    # Files of this set list all atoms, so there is no symmetry to apply.
    with path.open() as file:
        atoms = next(parse_cif(file)).get_unsymmetrized_structure()
    symbols = np.array(atoms.symbols)
    metal = np.array([is_metal(number) for number in atoms.numbers])
    heavy = np.flatnonzero(symbols != "H")
    owner = np.repeat(heavy, len(IMAGES))
    places = atoms.positions[heavy][:, np.newaxis] + IMAGES @ atoms.cell.array
    places = places.reshape(-1, 3)
    radii, elements = covalent_radii[atoms.numbers], symbols[owner]
    linker = np.isin(elements, ["C", "N", "P", "S"])

    def neighbors(i: int) -> Iterator[int]:
        """Yield the atoms around a metal atom, or nothing if in doubt."""
        far = np.linalg.norm(places - atoms.positions[i], axis=1)
        far[far < 0.5] = np.inf
        near = (far < REACH * (radii[owner] + radii[i])) & ~metal[owner]
        near &= elements != "C"
        if not near.any():
            return
        near &= far < SPREAD * far[near].min()
        # Something else in between, as in an organometallic compound.
        closer = (far <= far[near].max()) & ~metal[owner]
        if np.isin(elements[closer], DONORS).all():
            yield from np.flatnonzero(near)

    found = []
    for i in np.flatnonzero(metal):
        around = list(neighbors(i))
        directions = places[around] - atoms.positions[i]
        if len(around) < 2 or (shape := recognize(directions)) is None:
            continue
        lengths = defaultdict(list)
        for k, length in zip(
            around, np.linalg.norm(directions, axis=1), strict=True
        ):
            gaps = np.linalg.norm(places - places[k], axis=1)
            if (linker & (gaps > 0.5) & (gaps < IN_LINKER)).any():
                lengths[elements[k]].append(length)
        found += [
            (str(symbols[i]), shape, str(donor), float(np.mean(values)))
            for donor, values in lengths.items()
        ]
    return found


def main() -> None:
    """Print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--leave-out", type=Path, nargs="*", default=[])
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    unwanted = {
        name for path in args.leave_out for name in path.read_text().split()
    }
    paths = sorted(
        path for path in args.folder.rglob("*.cif") if path.name not in unwanted
    )
    families = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor(args.processes) as pool:
        found = pool.map(bonds_of, paths, chunksize=20)
        for path, bonds in zip(paths, found, strict=True):
            for symbol, shape, donor, length in bonds:
                families[symbol, shape, donor][path.name[:6]].append(length)

    table = defaultdict(lambda: defaultdict(lambda: [None, None]))
    for (symbol, shape, donor), lengths in families.items():
        if len(lengths) >= MIN_FAMILIES:
            median = statistics.median(map(statistics.mean, lengths.values()))
            table[symbol][shape][DONORS.index(donor)] = round(median, 2)

    print("BONDS: dict[str, dict[str, tuple[float | None, float | None]]] = {")
    for symbol in sorted(table, key=atomic_numbers.__getitem__):
        shapes = sorted(table[symbol].items(), key=lambda x: _place(x[0]))
        values = ", ".join(f'"{name}": {tuple(row)}' for name, row in shapes)
        print(f'    "{symbol}": {{{values}}},')
    print("}")


def _place(shape: str) -> int:
    """Return the place of a coordination among all of them."""
    return list(GEOMETRIES).index(shape)


if __name__ == "__main__":
    main()
