"""Everything in a crystal besides its framework is found and named."""

import ase
import ase.build
import numpy as np
import pytest

import pormake as pm

OH = 0.96


def build(net, nodes, linkers=None, **options):
    database = pm.Database(**options)
    return (
        pm.Builder()
        .build_by_type(
            database.get_topo(net),
            {t: database.get_bb(name) for t, name in nodes.items()},
            {t: database.get_bb(name) for t, name in (linkers or {}).items()},
            max_enlarged_atoms=0,
        )
        .atoms
    )


@pytest.fixture(scope="module")
def hkust1():
    return build("tbo", {0: "N10", 1: "N409"})


@pytest.fixture(scope="module")
def mof5():
    atoms = build("pcu", {0: "N16"}, {(0, 0): "E14"})
    atoms.info.clear()
    return atoms


def with_water(atoms):
    """Return HKUST-1 with a water molecule on every copper atom."""
    symbols, positions = [], []
    copper = np.flatnonzero(atoms.numbers == 29)
    vectors = atoms.get_all_distances(mic=True, vector=True)
    for i in copper:
        j = min(
            (k for k in copper if k != i),
            key=lambda k: np.linalg.norm(vectors[i, k]),
        )
        axis = -vectors[i, j] / np.linalg.norm(vectors[i, j])
        side = np.cross(axis, [0.3, 0.5, 0.8])
        side /= np.linalg.norm(side)
        oxygen = atoms.positions[i] + 2.17 * axis
        symbols.append("O")
        positions.append(oxygen)
        for sign in (1, -1):
            symbols.append("H")
            positions.append(oxygen + OH * (0.6 * axis + sign * 0.8 * side))
    return atoms + ase.Atoms(symbols, positions)


def kinds(parts):
    """Return kind, name or formula, count and charge of all contents."""
    return {
        (c.kind, c.name or c.formula, c.count, c.charge)
        for c in parts.contents
        if c.kind != "framework"
    }


def in_pore(atoms, molecule, at=(0.5, 0.5, 0.5)):
    """Return the crystal with a molecule at some place."""
    molecule = molecule.copy()
    molecule.positions += np.array(at) @ atoms.cell - molecule.positions.mean(0)
    return atoms + molecule


def test_solvent_on_metal_atoms_is_kept_or_removed(hkust1):
    wet = with_water(hkust1)
    kept = pm.decompose(wet)
    assert ("ligand", "water", 48, 0) in kinds(kept)
    (node,) = (unit for unit in kept.units if unit.has_metal)
    assert node.formula == "C4H4Cu2O10"
    dry = pm.decompose(wet, solvent="remove")
    assert {unit.known_as for unit in dry.units} == {"N409", "N10"}
    (left_out,) = (c for c in dry.contents if c.kind == "left out")
    assert left_out.formula == "H96 O48"
    assert left_out.note == "removed from the metal atoms"
    assert dry.verify().is_reproduced
    assert not dry.warnings
    # The molecules are turned differently, which makes no other unit.
    assert node.spread > 0.1
    assert not kept.warnings


def test_water_without_hydrogen_is_solvent_with_a_warning():
    # The block N17 is N409 with two water molecules. Its older file has only
    # their oxygen atoms.
    atoms = build("tbo", {0: "N10", 1: "N17"}, repaired=False)
    parts = pm.decompose(atoms)
    (node,) = (unit for unit in parts.units if unit.has_metal)
    assert node.known_as is None
    assert node.remark == "N17 with 4 hydrogen atoms less"
    (ligand,) = (c for c in parts.contents if c.kind == "ligand")
    assert "water or hydroxide" in ligand.note
    assert any("48 oxygen atoms" in warning for warning in parts.warnings)
    dry = pm.decompose(atoms, solvent="remove")
    assert {unit.known_as for unit in dry.units} == {"N409", "N10"}


def test_guests_and_ions_are_named(mof5):
    ammonium = ase.Atoms(
        "NH4",
        [[0, 0, 0], *(np.array(TETRAHEDRON) * 1.02 / 3**0.5)],
    )
    benzene = ase.build.molecule("C6H6")
    atoms = in_pore(in_pore(mof5, benzene), ammonium, (0.5, 0.5, 0.05))
    parts = pm.decompose(atoms)
    assert kinds(parts) == {
        ("guest", "benzene", 1, 0),
        ("ion", "ammonium", 1, 1),
    }
    # The framework is neutral, so the charge of the cation is left over.
    (warning,) = (w for w in parts.warnings if "do not balance" in w)
    assert "a net charge of +1 remains in the unit cell. Anions" in warning
    assert {unit.known_as for unit in parts.units} == {"N16", "E14"}


def test_an_amine_without_its_hydrogen_atoms_has_no_charge(mof5):
    amine = ase.build.molecule("H3CNH2")
    nitrogen = amine.symbols.search("N")[0]
    away = amine.get_distances(nitrogen, range(len(amine)))
    amine = amine[(away > 1.2) | (amine.symbols == "N")]
    parts = pm.decompose(in_pore(mof5, amine))
    (guest,) = (c for c in parts.contents if c.kind == "guest")
    assert guest.formula == "CH3N"
    assert guest.charge is None
    assert "hydrogen" in guest.note
    # It can be neutral or a cation, so nothing is said about the balance.
    assert not any("do not balance" in w for w in parts.warnings)


TETRAHEDRON = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def test_neutral_framework_has_no_warning(mof5):
    assert pm.decompose(mof5).warnings == []


def test_missing_hydrogen_is_reported_and_added(mof5):
    bare = mof5[mof5.numbers != 1]
    parts = pm.decompose(bare)
    assert any(
        "12 hydrogen atoms are missing" in warning for warning in parts.warnings
    )
    (linker,) = parts.linkers
    assert linker.known_as is None
    assert linker.remark == "E14 with 4 hydrogen atoms less"
    full = pm.decompose(bare, hydrogen="add")
    assert {unit.known_as for unit in full.units} == {"N16", "E14"}
    assert not any("missing" in warning for warning in full.warnings)
    # They are where the block has them.
    assert full.linkers[0].spread < 0.05
    old = np.sort(mof5.get_all_distances(mic=True)[mof5.numbers == 1].min(0))
    new = full.crystal.atoms
    new = np.sort(new.get_all_distances(mic=True)[new.numbers == 1].min(0))
    np.testing.assert_allclose(new, old, atol=0.05)


def test_deuterium_counts_as_hydrogen(mof5, tmp_path):
    cell = mof5.cell.cellpar()
    lines = ["data_x"]
    names = ("length_a", "length_b", "length_c")
    names += ("angle_alpha", "angle_beta", "angle_gamma")
    lines += [
        f"_cell_{name} {value:.5f}"
        for name, value in zip(names, cell, strict=True)
    ]
    lines += ["_symmetry_space_group_name_H-M 'P 1'", "loop_"]
    lines += ["_atom_site_label", "_atom_site_type_symbol"]
    lines += [f"_atom_site_fract_{x}" for x in "xyz"]
    for k, (symbol, scaled) in enumerate(
        zip(mof5.symbols, mof5.get_scaled_positions(), strict=True)
    ):
        symbol = "D" if symbol == "H" else symbol
        x, y, z = scaled
        lines.append(f"{symbol}{k} {symbol} {x:.5f} {y:.5f} {z:.5f}")
    path = tmp_path / "x.cif"
    path.write_text("\n".join(lines) + "\n")
    parts = pm.decompose(path)
    assert {unit.known_as for unit in parts.units} == {"N16", "E14"}


def test_every_atom_belongs_to_one_entry(hkust1):
    atoms = in_pore(with_water(hkust1), ase.build.molecule("CH3OH"))
    parts = pm.decompose(atoms)
    counted = [
        i
        for content in parts.contents
        if content.kind != "ligand"
        for i in content.atoms
    ]
    assert sorted(counted) == list(range(len(atoms)))
    assert ("guest", "methanol", 1, 0) in kinds(parts)


@pytest.fixture(scope="module")
def two_nets():
    """Return a cell that holds MOF-5 in eight cells and HKUST-1 between them."""
    first = build("pcu", {0: "N16"}, {(0, 0): "E14"}).repeat(2)
    second = build("tbo", {0: "N10", 1: "N17"})
    length = 26.0
    for atoms in (first, second):
        atoms.set_cell(np.eye(3) * length, scale_atoms=True)
    second.positions += np.array([0.0, 0.0, 0.5]) * length
    return first, second


def test_two_different_nets_in_one_cell(two_nets):
    first, second = two_nets
    parts = pm.decompose(first + second)

    assert sorted(net.name for net in parts.frameworks) == ["pcu", "tbo"]
    proof = parts.verify()
    assert proof.is_complete
    assert proof.without_twist < 0.5


def test_a_framework_that_falls_apart_beside_another_one_is_mentioned():
    atoms = build("pcu", {0: "N16"}, {(0, 0): "E34"})
    broken = atoms.copy()
    # Every linker is moved along its axis until it hangs at one end only.
    for member in pm.decompose(atoms).linkers[0].members:
        first = member.atoms[0]
        gaps = atoms.get_distances(first, member.atoms, mic=True, vector=True)
        broken.positions[member.atoms, np.ptp(gaps, axis=0).argmax()] += 0.36
    broken.positions += atoms.cell.array.sum(axis=0) / 2
    parts = pm.decompose(atoms + broken)

    assert parts.n_frameworks == 1
    (warning,) = (w for w in parts.warnings if "another framework" in w)
    assert "1.8" in warning
    assert not any(
        "another framework" in w for w in pm.decompose(atoms).warnings
    )
