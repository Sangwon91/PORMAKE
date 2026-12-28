"""Bonds between blocks that no crystal has are named."""

from pormake.assembly.bond_lengths import describe_odd_lengths, is_sound


def test_usual_bonds_are_sound():
    # A double bond is, but a triple bond is none between blocks.
    assert is_sound(30, 7, 2.08)
    assert is_sound(15, 6, 1.80)
    assert is_sound(6, 6, 1.33)
    assert not is_sound(6, 6, 1.20)
    assert not is_sound(6, 6, 1.85)


def test_double_bonds_of_metal_atoms_to_oxygen_are_sound():
    # Uranyl, tungstate and vanadyl. Lanthanides have no such bonds.
    assert is_sound(92, 8, 1.77)
    assert is_sound(8, 74, 1.72)
    assert is_sound(23, 8, 1.59)
    assert not is_sound(66, 8, 1.77)
    assert not is_sound(92, 7, 1.77)


def test_the_shortest_and_the_longest_bond_of_two_elements_are_named():
    joints = [
        ("C", "C", 1.5),
        ("C", "C", 2.1),
        ("C", "C", 2.55),
        ("O", "Zn", 1.95),
        ("Zn", "N", 3.0),
        ("Zn", "N", 1.1),
        ("Zn", "N", 1.2),
    ]
    carbon, long, short = describe_odd_lengths(joints)
    assert "C-C measures 2.55 angstrom" in carbon
    assert "about 1.52" in carbon
    assert "N-Zn measures 3.00 angstrom" in long
    # Two atoms almost in one place are another fault than a gap.
    assert "N-Zn measures 1.10 angstrom" in short
