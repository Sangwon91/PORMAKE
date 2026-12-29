import ase
import numpy as np
import pytest
from ase.build import molecule
from ase.data import atomic_numbers

from pormake.decomposer.crystal import read_crystal
from pormake.decomposer.valence import (
    _rings_of_carbon,
    find_missing_hydrogen,
    formal_charge,
)


def graph(text):
    """Return elements and bonds, written like ``"C O O; 0-1 0-2"``."""
    symbols, _, bonds = text.partition(";")
    return (
        [atomic_numbers[symbol] for symbol in symbols.split()],
        [tuple(map(int, bond.split("-"))) for bond in bonds.split()],
    )


RING = "0-1 1-2 2-3 3-4 4-5 5-0"


@pytest.mark.parametrize(
    ("symbols", "open_bonds", "benzene"),
    [("C6", [1] * 6, True), ("C6", [0] * 6, False), ("C5N", [1] * 6, False)],
)
def test_only_benzene_has_six_unsaturated_carbons(symbols, open_bonds, benzene):
    """Exclude cyclohexane and pyridine from the benzene rule."""
    near = [[(i - 1) % 6, (i + 1) % 6] for i in range(6)]
    rings = _rings_of_carbon(ase.Atoms(symbols).numbers, near, open_bonds)
    assert rings == ([tuple(range(6))] if benzene else [])


def missing_hydrogen(crystal):
    """Return what the carbon atoms of a crystal lack."""
    return find_missing_hydrogen(
        crystal.atoms.numbers, crystal.bonds, crystal.bond_vectors
    )


@pytest.mark.parametrize(
    "name, text, charge",
    [
        ("water", "O H H; 0-1 0-2", 0),
        ("hydroxide", "O H; 0-1", -1),
        ("oxide", "O;", -2),
        ("chloride", "Cl;", -1),
        ("formate", "C O O H; 0-1 0-2 0-3", -1),
        ("nitrate", "N O O O; 0-1 0-2 0-3", -1),
        ("sulfate", "S O O O O; 0-1 0-2 0-3 0-4", -2),
        ("sulfite", "S O O O; 0-1 0-2 0-3", -2),
        ("perchlorate", "Cl O O O O; 0-1 0-2 0-3 0-4", -1),
        ("phosphate", "P O O O O; 0-1 0-2 0-3 0-4", -3),
        ("tetrafluoroborate", "B F F F F; 0-1 0-2 0-3 0-4", -1),
        ("hexafluorosilicate", "Si F F F F F F; 0-1 0-2 0-3 0-4 0-5 0-6", -2),
        ("hexafluorophosphate", "P F F F F F F; 0-1 0-2 0-3 0-4 0-5 0-6", -1),
        ("ammonium", "N H H H H; 0-1 0-2 0-3 0-4", 1),
        ("cyanide", "C N; 0-1", -1),
        ("thiocyanate", "S C N; 0-1 1-2", -1),
        ("azide", "N N N; 0-1 1-2", -1),
        ("carbon monoxide", "C O; 0-1", 0),
        ("dinitrogen", "N N; 0-1", 0),
        ("carbon dioxide", "C O O; 0-1 0-2", 0),
        (
            "benzene",
            f"C C C C C C H H H H H H; {RING} 0-6 1-7 2-8 3-9 4-10 5-11",
            0,
        ),
        ("pyridine", f"N C C C C C H H H H H; {RING} 1-6 2-7 3-8 4-9 5-10", 0),
        ("imidazolate", "N C N C C H H H; 0-1 1-2 2-3 3-4 4-0 1-5 3-6 4-7", -1),
        (
            "imidazole",
            "N C N C C H H H H; 0-1 1-2 2-3 3-4 4-0 1-5 3-6 4-7 0-8",
            0,
        ),
        ("triazolate", "N N C N C H H; 0-1 1-2 2-3 3-4 4-0 2-5 4-6", -1),
        ("tetrazolate", "C N N N N H; 0-1 1-2 2-3 3-4 4-0 0-5", -1),
        ("pyrazine", f"N C C N C C H H H H; {RING} 1-6 2-7 4-8 5-9", 0),
        (
            "benzobistriazolate",
            f"C C C C C C {'N ' * 6} H H; {RING} 0-6 6-7 7-8 8-1 "
            "3-9 9-10 10-11 11-4 2-12 5-13",
            -2,
        ),
    ],
)
def test_charges(name, text, charge):
    result = formal_charge(*graph(text))
    assert result.value == charge, name
    assert result.n_open_carbon == (1 if name == "cyanide" else 0)


@pytest.mark.parametrize(
    "name, expected",
    [("CH3NO2", 0), ("C5H8", 0), ("CH3CONH2", 0), ("C2H6SO", 0), ("CH3CN", 0)],
)
def test_charges_of_molecules(name, expected):
    atoms = molecule(name, cell=[15] * 3, pbc=True)
    crystal = read_crystal(atoms)
    assert (
        formal_charge(atoms.numbers, crystal.bonds.tolist()).value == expected
    )


def test_lengths_tell_a_phenolate_from_a_quinone():
    text = f"C C C C C C O O H H H H; {RING} 0-6 3-7 1-8 2-9 4-10 5-11"
    numbers, bonds = graph(text)
    for c_o, charge in ((1.22, 0), (1.35, -2)):
        lengths = [c_o if (6 in b or 7 in b) else 1.4 for b in bonds]
        assert formal_charge(numbers, bonds, lengths).value == charge
    # A coordinated carboxylate has no choice.
    assert formal_charge(*graph("C O O H; 0-1 0-2 0-3"), [1.3] * 3).value == -1


def test_highest_charge_counts_hydrogen_that_may_be_missing():
    amine = graph("C C N; 0-2 1-2")
    amine = (amine[0] + [1] * 6, amine[1] + [(k // 3, k + 3) for k in range(6)])
    result = formal_charge(*amine, bound=())
    # Dimethylamide does not exist, amine or ammonium does.
    assert (result.value, result.highest, result.n_open_nitrogen) == (-1, 1, 1)
    assert formal_charge(*amine, bound={2}).highest == -1

    acetate = graph("C C O O H H H; 0-1 1-2 1-3 0-4 0-5 0-6")
    # One oxygen atom on a metal atom carries the charge, the other is a ketone.
    assert formal_charge(*acetate, bound={3}).highest == -1
    assert formal_charge(*acetate, bound=()).highest == 0
    # Dicyanamide and nitrate are anions of strong acids.
    for text in ("N C C N N; 0-1 0-2 1-3 2-4", "N O O O; 0-1 0-2 0-3"):
        result = formal_charge(*graph(text), bound=())
        assert (result.value, result.highest) == (-1, -1)


def test_highest_charge_is_that_of_the_quinone():
    text = f"C C C C C C N N H H H H H H; {RING} 0-6 1-7 6-8 7-9 2-10 3-11 4-12 5-13"
    result = formal_charge(*graph(text), bound={6, 7})
    assert (result.value, result.highest) == (-2, 0)


def test_missing_hydrogen_leaves_open_carbon():
    numbers, bonds = graph(
        f"C C C C C C H H H H H; {RING} 0-6 1-7 2-8 3-9 4-10"
    )
    result = formal_charge(numbers, bonds)
    assert result.n_open_carbon == 1


def test_no_statement_about_unusual_atoms():
    assert formal_charge(*graph("Fe O; 0-1")) is None
    assert formal_charge(*graph("C H H H H H; 0-1 0-2 0-3 0-4 0-5")) is None


@pytest.mark.parametrize(
    "name, defined",
    [
        ("C6H6", True),
        ("C2H4", False),
        ("C2H2", True),
        ("C3H8", None),
        ("isobutane", None),
        ("cyclobutane", True),
        ("CH3CONH2", False),
        ("C5H5N", True),
        ("CH3OCH3", False),
        ("C4H4O", True),
        ("C4H4S", True),
    ],
)
def test_hydrogen_of_molecules_is_found_again(name, defined):
    """Remove hydrogen from molecules of known geometry and count it."""
    whole = molecule(name, cell=[15] * 3, pbc=True)
    crystal = read_crystal(whole)
    on_carbon = {}
    for i, j in crystal.bonds.tolist():
        for a, h in ((i, j), (j, i)):
            if whole.numbers[a] == 6 and whole.numbers[h] == 1:
                on_carbon.setdefault(a, []).append(h)
    gone = {h for bonded in on_carbon.values() for h in bonded}
    kept = [i for i in range(len(whole)) if i not in gone]
    found = missing_hydrogen(read_crystal(whole[kept]))
    assert {kept[m.atom]: m.count for m in found} == {
        a: len(bonded) for a, bonded in on_carbon.items()
    }
    if defined is not None:
        assert all((m.directions is not None) == defined for m in found)
    for m in found:
        if m.directions is None:
            continue
        center = whole.positions[kept[m.atom]]
        real = whole.positions[on_carbon[kept[m.atom]]] - center
        real /= np.linalg.norm(real, axis=1, keepdims=True)
        assert (m.directions @ real.T).max(axis=1).min() > np.cos(
            np.radians(10)
        )


def test_complete_molecules_lack_nothing():
    for name in ("C6H6", "C3H8", "CH3CN", "CO", "CO2", "CH3CONH2"):
        atoms = molecule(name, cell=[15] * 3, pbc=True)
        assert missing_hydrogen(read_crystal(atoms)) == []


def test_metal_carbonyls_and_cyanides_lack_nothing():
    atoms = ase.Atoms(
        "NiCO", [[0, 0, 0], [0, 0, 1.82], [0, 0, 2.97]], cell=[12] * 3, pbc=True
    )
    assert missing_hydrogen(read_crystal(atoms)) == []


def test_a_distorted_terephthalate_has_four_ring_hydrogens():
    # Ring and two carboxyl carbons of UFENAW, relative to C81. At C92
    # the angle is 114.4 degrees and both C-C distances exceed 1.42 Å.
    atoms = ase.Atoms(
        "C8",
        [
            [0, 0, 0],
            [1.15134, -0.06609, -0.85111],
            [0.99395, 0.62104, -2.14066],
            [-0.11297, 1.25764, -2.48147],
            [-1.23014, 1.14879, -1.72984],
            [-1.20561, 0.67255, -0.44950],
            [-0.00563, -0.77946, 1.30798],
            [-0.18994, 1.96421, -3.84103],
        ],
        cell=[12] * 3,
        pbc=True,
    )
    atoms.wrap()
    ring = {
        m.atom: m for m in missing_hydrogen(read_crystal(atoms)) if m.atom < 6
    }
    assert {i: m.count for i, m in ring.items()} == {1: 1, 2: 1, 4: 1, 5: 1}
    arms = atoms.get_distances(1, [0, 2], mic=True, vector=True)
    outward = -(arms / np.linalg.norm(arms, axis=1)[:, None]).sum(axis=0)
    np.testing.assert_allclose(
        ring[1].directions[0], outward / np.linalg.norm(outward)
    )


def test_a_saturated_ring_keeps_both_hydrogens_on_each_carbon():
    # Chair conformation, with six C-C bonds of 1.53 Å.
    angles = np.arange(6) * np.pi / 3
    xyz = np.column_stack(
        (1.44 * np.cos(angles), 1.44 * np.sin(angles), [0.26, -0.26] * 3)
    )
    atoms = ase.Atoms("C6", xyz, cell=[12] * 3, pbc=True)
    assert [m.count for m in missing_hydrogen(read_crystal(atoms))] == [2] * 6


def test_a_puckered_ring_with_short_bonds_can_have_a_methylene_group():
    # The atom above the ring has two long single bonds. The short bonds
    # across the ring bring the mean below 1.42 Å.
    angles = np.arange(6) * np.pi / 3
    xyz = np.column_stack(
        (1.4 * np.cos(angles), 1.4 * np.sin(angles), [0.48, 0, 0, 0, 0, 0])
    )
    xyz[3, 0] += 0.16
    atoms = ase.Atoms("C6", xyz, cell=[12] * 3, pbc=True)
    assert missing_hydrogen(read_crystal(atoms))[0].count == 2


def test_a_zigzag_chain_can_return_to_the_same_label_in_another_cell():
    # Each end of the repeat has the same long bond. The first atom
    # has an angle of 112 degrees and should carry two hydrogens.
    lengths = np.array([1.48, 1.32, 1.39, 1.39, 1.32, 1.48])
    angles = np.radians([34, -34] * 3)
    steps = lengths[:, None] * np.column_stack(
        (np.cos(angles), np.sin(angles), np.zeros(6))
    )
    bonds = np.array(graph(f"C C C C C C; {RING}")[1])
    missing = find_missing_hydrogen(np.full(6, 6), bonds, steps)
    assert [m.count for m in missing] == [2, 1, 1, 1, 1, 1]
