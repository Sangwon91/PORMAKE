"""Find building blocks of the installed PORMAKE by what they are.

python find_blocks.py --arms 4 --has Cu       nodes with four arms and copper
python find_blocks.py --formula C10H6         every block with exactly these atoms
python find_blocks.py --ends N --arms 2       linkers that are joined at nitrogen
python find_blocks.py --show E11              all atoms and bonds of one block

It lists what `Database().bb_list` holds: no single metal atoms, rods and sheets.
A block with two arms is a linker. `ends` are the atoms at which it is joined, and
`span` is the distance between the middles of its two outer bonds, which tells
isomers of a linker apart.
"""

import argparse
import re
from collections import Counter

from ase.data import chemical_symbols

import pormake as pm


def parse_formula(formula):
    """Return how many atoms of each element a formula such as C10H6 has."""
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not parts or "".join(s + n for s, n in parts) != formula:
        raise argparse.ArgumentTypeError(
            f"{formula!r} is no formula such as C10H6"
        )
    atoms = Counter()
    for symbol, number in parts:
        atoms[parse_element(symbol)] += int(number or 1)
    return atoms


def parse_element(symbol):
    """Return the symbol of an element if there is one."""
    if symbol not in chemical_symbols[1:]:
        raise argparse.ArgumentTypeError(f"{symbol!r} is no element")
    return symbol


def count_atoms(block):
    """Return how many atoms of each element a block has."""
    return Counter(s for s in block.atoms.symbols if s != "X")


def write_formula(atoms):
    """Return the formula with carbon and hydrogen first."""
    order = sorted(
        atoms, key=lambda s: (s != "C", s != "H" or "C" not in atoms, s)
    )
    return "".join(f"{s}{atoms[s] if atoms[s] > 1 else ''}" for s in order)


def list_ends(block):
    """Return the elements at which a block is joined."""
    return sorted(set(block.atoms.symbols[block.attached_atoms]))


def show(name, block):
    """Print the atoms of a block and what each is bonded to."""
    print(
        f"{name}: {write_formula(count_atoms(block))}, "
        f"{block.n_connection_points} arms, joined at "
        f"{', '.join(list_ends(block))}"
    )
    symbols = block.atoms.get_chemical_symbols()
    joined = [[] for _ in symbols]
    for (i, j), kind in zip(block.bonds, block.bond_types, strict=True):
        joined[i].append(f"{symbols[j]}{j}({kind})")
        joined[j].append(f"{symbols[i]}{i}({kind})")
    for i, atom in enumerate(block.atoms):
        place = " ".join(f"{x:7.2f}" for x in atom.position)
        print(f"{atom.symbol}{i:<4} {place}  bonded to {', '.join(joined[i])}")


def fits(block, wanted):
    """Tell whether a block is what the options ask for."""
    atoms = count_atoms(block)
    return (
        wanted.arms in (None, block.n_connection_points)
        and set(wanted.has) <= set(atoms)
        and wanted.formula in (None, atoms)
        and (not wanted.ends or list_ends(block) == sorted(set(wanted.ends)))
    )


def main():
    """Print the blocks that fit the options."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--arms", type=int)
    parser.add_argument(
        "--has", nargs="+", default=[], type=parse_element, metavar="ELEMENT"
    )
    parser.add_argument(
        "--formula", type=parse_formula, help="without the connection points"
    )
    parser.add_argument(
        "--ends", nargs="+", type=parse_element, metavar="ELEMENT"
    )
    parser.add_argument("--show", metavar="NAME")
    parser.add_argument("--most", type=int, default=40, help="how many to list")
    wanted = parser.parse_args()
    database = pm.Database()
    if wanted.show:
        show(wanted.show, database.get_bb(wanted.show))
        return
    found = [
        (name, block)
        for name in database.bb_list
        if fits(block := database.get_bb(name), wanted)
    ]
    found.sort(key=lambda pair: (pair[1].n_atoms, pair[0]))
    for name, block in found[: wanted.most]:
        span = ""
        if block.is_edge:
            one, other = block.connection_points
            span = f"  span {((one - other) ** 2).sum() ** 0.5:.2f} angstrom"
        print(
            f"{name:26} {block.n_connection_points:2} arms  "
            f"{write_formula(count_atoms(block)):20} "
            f"ends {','.join(list_ends(block))}{span}"
        )
    more = len(found) - wanted.most
    print(
        f"{len(found)} blocks found"
        + (f", the {wanted.most} smallest listed" if more > 0 else "")
    )


if __name__ == "__main__":
    main()
