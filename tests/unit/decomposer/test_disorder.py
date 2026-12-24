"""One arrangement is chosen where atoms have several positions."""

import numpy as np

from pormake.decomposer.crystal import read_crystal


def ring(turn, start=(1.4, 0.0, 0.0), axis_only=False):
    """Return a benzene ring about x, turned about its 1,4 axis."""
    angles = np.radians([0, 60, 120, 180, 240, 300])
    flat = 1.39 * np.column_stack([np.cos(angles), np.sin(angles)])
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    points = [(x, c * y, s * y) for x, y in flat]
    if axis_only:
        points = [points[0], points[3]]
    return np.array(points) + start


def write(path, rows, columns, size=12.0):
    """Write atoms as (label, symbol, position, *columns) to a P1 file."""
    lines = ["data_x"]
    lines += [f"_cell_length_{x} {size}" for x in "abc"]
    lines += [f"_cell_angle_{x} 90" for x in ("alpha", "beta", "gamma")]
    lines += ["loop_", "_symmetry_equiv_pos_as_xyz", "x,y,z", "loop_"]
    tags = ["label", "type_symbol", "fract_x", "fract_y", "fract_z", *columns]
    lines += [f"_atom_site_{tag}" for tag in tags]
    for label, symbol, position, *rest in rows:
        x, y, z = np.asarray(position) / size + 0.4
        lines.append(
            f"{label} {symbol} {x:.5f} {y:.5f} {z:.5f} "
            + " ".join(map(str, rest))
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def disordered_ring(turn, share, labelled):
    """Return a ring of which four atoms have two positions."""
    rows = []
    for k, p in enumerate(ring(0, axis_only=True)):
        rows.append((f"C{k}", "C", p, 1, "."))
    for name, angle, occupancy, group in (
        ("A", 0, share, 1),
        ("B", turn, round(1 - share, 2), 2),
    ):
        for k, p in enumerate(ring(angle)):
            if k not in (0, 3):
                tag = group if labelled else "."
                rows.append((f"C{k}{name}", "C", p, occupancy, tag))
    return rows


def is_ring(crystal):
    """Return whether the atoms make up one ring of six."""
    degrees = np.bincount(crystal.bonds.ravel(), minlength=len(crystal.atoms))
    return len(crystal.graph.whole) == 1 and degrees.tolist() == [2] * 6


def test_groups_of_the_file_decide(tmp_path):
    columns = ["occupancy", "disorder_group"]
    for share, kept in ((0.7, "A"), (0.4, "B")):
        rows = disordered_ring(35, share, labelled=True)
        crystal = read_crystal(write(tmp_path / "a.cif", rows, columns))

        assert is_ring(crystal)
        assert {n[-1] for n in crystal.labels[2:]} == {kept}
        assert sum(entry.count for entry in crystal.set_aside) == 4
        assert not crystal.conflicts


def test_turned_ring_without_groups(tmp_path):
    columns = ["occupancy", "disorder_group"]
    for turn in (25, 40, 60, 75, 90):
        for share in (0.5, 0.7):
            rows = disordered_ring(turn, share, labelled=False)
            crystal = read_crystal(write(tmp_path / "a.cif", rows, columns))

            assert is_ring(crystal), (turn, share)
            assert len({n[-1] for n in crystal.labels[2:]}) == 1, (turn, share)
            assert not crystal.conflicts


def test_equal_groups_are_named(tmp_path):
    rows = disordered_ring(50, 0.5, labelled=True)
    columns = ["occupancy", "disorder_group"]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, columns))

    assert "equally frequent" in crystal.warnings[0]


def test_mixed_metal_site_goes_to_the_more_frequent_one(tmp_path):
    rows = [("Co1", "Co", (0, 0, 0), 0.3), ("Zn1", "Zn", (0, 0, 0), 0.7)]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert crystal.labels == ["Zn1"]
    assert "share one place" in crystal.warnings[0]


def test_atom_listed_twice_is_dropped(tmp_path):
    rows = [("Zn1", "Zn", (0, 0, 0)), ("Zn2", "Zn", (0.02, 0, 0))]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.labels == ["Zn1"]
    assert crystal.set_aside[0].reason == "at the same place as Zn1"


def test_hydrogen_goes_with_its_carrier(tmp_path):
    rows = [
        ("C1", "C", (0, 0, 0), 1),
        ("O1A", "O", (1.4, 0, 0), 0.6),
        ("H1A", "H", (1.7, 0.8, 0), 0.6),
        ("O1B", "O", (0, 1.4, 0), 0.4),
        ("H1B", "H", (-0.8, 1.7, 0), 0.4),
        ("O1C", "O", (1.0, 1.0, 0), 0.1),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert crystal.labels[:3] == ["C1", "O1A", "H1A"]
    assert "H1B" not in crystal.labels or "O1B" in crystal.labels


def test_positions_that_match_no_occupancy_are_a_conflict(tmp_path):
    # Four places around an atom, each taken in three of four unit cells, but
    # neighboring ones are too close for two atoms.
    places = [(1.2, 0, 0), (0, 1.2, 0), (-1.2, 0, 0), (0, -1.2, 0)]
    rows = [("C1", "C", (0, 0, 0), 1)]
    rows += [(f"F{k}", "F", p, 0.75) for k, p in enumerate(places)]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert len(crystal.atoms) == 3
    ((atoms, text),) = crystal.conflicts
    assert {crystal.atoms.symbols[i] for i in atoms} == {"F"}
    assert "2 F instead of 3.0" in text
