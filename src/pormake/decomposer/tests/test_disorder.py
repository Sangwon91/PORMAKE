"""One arrangement is chosen where atoms have several positions."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

import pormake as pm
from pormake.decomposer import DecompositionError, disorder
from pormake.decomposer.crystal import read_crystal
from pormake.decomposer.selection import select


def ring(turn, start=(1.4, 0.0, 0.0), axis_only=False):
    """Return a benzene ring about x, turned about its 1,4 axis."""
    angles = np.radians([0, 60, 120, 180, 240, 300])
    flat = 1.39 * np.column_stack([np.cos(angles), np.sin(angles)])
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    points = [(x, c * y, s * y) for x, y in flat]
    if axis_only:
        points = [points[0], points[3]]
    return np.array(points) + start


def write(path, rows, columns, size=12.0, mirror=False):
    """Write atoms as (label, symbol, position, *columns) to a P1 file.

    With `mirror`, there is a second copy of everything with the opposite y.
    """
    lines = ["data_x"]
    lines += [f"_cell_length_{x} {size}" for x in "abc"]
    lines += [f"_cell_angle_{x} 90" for x in ("alpha", "beta", "gamma")]
    lines += ["loop_", "_symmetry_equiv_pos_as_xyz", "x,y,z"]
    if mirror:
        lines.append("x,4/5-y,z")
    lines.append("loop_")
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


@pytest.mark.parametrize("columns", [["occupancy", "disorder_group"], []])
def test_search_that_was_given_up_is_mentioned(tmp_path, monkeypatch, columns):
    rows = [
        row if columns else row[:3] for row in disordered_ring(40, 0.6, False)
    ]
    path = write(tmp_path / "a.cif", rows, columns)
    before = read_crystal(path)
    monkeypatch.setattr(
        disorder, "select", lambda problem: (select(problem)[0], False)
    )
    crystal = read_crystal(path)

    assert not any(
        "stopped after a fixed amount" in text for text in before.warnings
    )
    assert len(crystal.atoms) == len(before.atoms)
    (warning,) = [w for w in crystal.warnings if w not in before.warnings]
    assert "stopped after a fixed amount" in warning
    assert "C1A" in warning


def test_equal_groups_are_named(tmp_path):
    rows = disordered_ring(50, 0.5, labelled=True)
    columns = ["occupancy", "disorder_group"]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, columns))

    assert "have equal occupancies" in crystal.warnings[0]


def test_mixed_metal_site_goes_to_the_more_frequent_one(tmp_path):
    rows = [("Co1", "Co", (0, 0, 0), 0.3), ("Zn1", "Zn", (0, 0, 0), 0.7)]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert crystal.labels == ["Zn1"]
    assert "share a site" in crystal.warnings[0]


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

    assert crystal.labels[:3] == ["C1", "H1A", "O1A"]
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


def test_copies_of_a_negative_group_exclude_each_other(tmp_path):
    # A methoxy group on a mirror plane, next to its image. The two carbon atoms
    # are as far apart as if they were bonded.
    rows = [
        ("Zn1", "Zn", (0, 0, 0), 1, "."),
        ("O1", "O", (1.9, 0, 0), 1, "."),
        ("C1", "C", (2.5, 0.75, 1.0), 0.5, -1),
    ]
    columns = ["occupancy", "disorder_group"]
    path = write(tmp_path / "a.cif", rows, columns, mirror=True)

    crystal = read_crystal(path)

    assert sorted(crystal.labels) == ["C1", "O1", "Zn1"]
    assert not crystal.conflicts


def test_three_positions_that_share_their_neighbors(tmp_path):
    # A ring that turns about its axis in steps of 60 degrees, on symmetry
    # elements, so that all positions have the same label.
    rows = [(f"C{k}", "C", p, 1) for k, p in enumerate(ring(0, axis_only=True))]
    for angle in (0, 60, 120):
        rows += [
            ("C9", "C", p, 0.333)
            for k, p in enumerate(ring(angle))
            if k not in (0, 3)
        ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert is_ring(crystal)
    assert not crystal.conflicts
    assert not crystal.warnings


def test_cluster_in_two_orientations(tmp_path):
    # Two tetrahedra of metal atoms that make up a cube.
    corners = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, 8).T
    rows = [("Zn1", "Zn", 2.2 * corner, 0.5) for corner in corners]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    distances = crystal.atoms.get_all_distances()
    assert len(crystal.atoms) == 4
    assert distances[~np.eye(4, dtype=bool)].min() > 3.0
    assert not crystal.conflicts


def test_both_positions_listed_as_if_they_were_always_there(tmp_path):
    rows = [(f"C{k}", "C", p) for k, p in enumerate(ring(0, axis_only=True))]
    for name, angle in (("A", 0), ("B", 40)):
        rows += [
            (f"C{k}{name}", "C", p)
            for k, p in enumerate(ring(angle))
            if k not in (0, 3)
        ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert is_ring(crystal)
    assert not crystal.conflicts
    (warning,) = crystal.warnings
    assert "4 atoms are only 0.82 to 0.82" in warning


CRYSTALS = Path(__file__).parents[4] / "tests/data/core_mof_2019"


def test_a_linker_in_two_positions_stays_whole():
    # Some of its atoms are 0.55 angstrom from their second position and some 0.97,
    # which is far enough for a short bond.
    parts = pm.decompose(CRYSTALS / "KINMUR.cif")

    # Copper and TCNQF4, C12F4N4, on the net of tetrahedra and squares.
    formula = parts.crystal.atoms.symbols.formula.count()
    assert formula == {"Cu": 2, "C": 24, "F": 8, "N": 8}
    assert parts.net.names[0] == "pts"
    assert not parts.doubts


def test_rings_in_two_positions_stay_closed():
    # Next to a position that is in doubt, atoms seem to have all their neighbors.
    crystal = pm.decompose(CRYSTALS / "QUQQOJ.cif", ambiguous="accept").crystal

    around = defaultdict(list)
    for i, j in crystal.bonds[:, :2]:
        around[i].append(crystal.atoms.symbols[j])
        around[j].append(crystal.atoms.symbols[i])
    beside_nitrogen = [
        sorted(around[i])
        for i in np.flatnonzero(crystal.atoms.symbols == "C")
        if around[i].count("N") == 1 and "H" in around[i]
    ]
    assert beside_nitrogen == [["C", "H", "N"]] * 16


def cage(name, turn, twist, symbols="CCCCCC"):
    """Return three bridges of two atoms between two nitrogen atoms."""
    rows = []
    for k, symbol in enumerate(symbols):
        side = 1 - 2 * (k % 2)
        angle = np.radians(120 * (k // 2) + turn + side * twist)
        place = 1.39 * np.cos(angle), 1.39 * np.sin(angle), 0.77 * side
        rows.append((f"{symbol}{k}{name}", symbol, place))
    return rows


def test_equal_parts_that_do_not_match_atom_by_atom(tmp_path):
    # The cage is twisted to the left in one half of the crystal and to the
    # right in the other. The atoms that are close have different neighbors.
    rows = [("N1", "N", (0, 0, 1.28)), ("N2", "N", (0, 0, -1.28))]
    rows += cage("A", 0, 15) + cage("B", 60, -15)
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.atoms.symbols.formula.count() == {"N": 2, "C": 6}
    degrees = np.bincount(crystal.bonds.ravel()).tolist()
    assert degrees == [2, 2, 2, 2, 2, 2, 3, 3]
    assert not crystal.conflicts
    (warning,) = crystal.warnings
    assert "6 atoms are only 0.72 to 0.72" in warning


def test_parts_with_other_elements_are_a_conflict(tmp_path):
    rows = [("N1", "N", (0, 0, 1.28)), ("N2", "N", (0, 0, -1.28))]
    rows += cage("A", 0, 15) + cage("B", 60, -15, "OCCCCC")
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert len(crystal.conflicts) == 1


def test_parts_are_told_apart_without_their_hashes(tmp_path, equal_hashes):
    test_parts_with_other_elements_are_a_conflict(tmp_path)


def test_positions_that_seem_to_be_bonded_are_found(tmp_path):
    # Two positions of a ring are as far from each other as bonded atoms, but
    # then the atoms on its axis have five neighbors.
    ends = ring(0, axis_only=True)
    rows = [("C1", "C", ends[0]), ("C2", "C", ends[1])]
    rows += [
        ("N1", "N", ends[0] + (1.4, 0, 0)),
        ("N2", "N", ends[1] - (1.4, 0, 0)),
    ]
    for name, angle in (("A", 0), ("B", 70)):
        rows += [
            (f"C{k}{name}", "C", p)
            for k, p in enumerate(ring(angle))
            if k not in (0, 3)
        ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.atoms.symbols.formula.count() == {"C": 6, "N": 2}
    assert np.bincount(crystal.bonds.ravel()).max() == 3
    assert not crystal.conflicts
    (warning,) = crystal.warnings
    assert "4 atoms are only 1.38 to 1.38" in warning


def test_both_positions_of_a_group_at_one_atom(tmp_path):
    # The carbon atom between them has no second position.
    angles = np.radians(np.arange(0, 360, 60))
    rows = [("C1", "C", (0, 0, 0)), ("C2", "C", (0, 0, -1.5))]
    rows += [
        (f"F{k}", "F", (1.25 * np.cos(a), 1.25 * np.sin(a), 0.45))
        for k, a in enumerate(angles)
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.atoms.symbols.formula.count() == {"C": 2, "F": 3}
    assert not crystal.conflicts


def test_too_many_neighbors_are_a_conflict_and_stay(tmp_path):
    places = 1.45 * np.array(
        [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]
    )
    rows = [("C1", "C", (0, 0, 0))]
    rows += [
        (f"{symbol}2", symbol, place)
        for symbol, place in zip(
            ["C", "N", "O", "F", "Si"], places, strict=True
        )
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert len(crystal.atoms) == 6
    ((atoms, text),) = crystal.conflicts
    assert atoms == [0]
    assert text.startswith("C1 has 5 neighbors, more than C can have.")


def test_an_atom_on_either_side_of_another_one_is_there_once(tmp_path):
    rows = [("Fe1", "Fe", (0, 0, 0), 1)]
    rows += [
        (f"N{k}", "N", p, 1)
        for k, p in enumerate([(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0)])
    ]
    ends = [("Cl1", "Cl", (0, 0, 2.2)), ("Cl2", "Cl", (0, 0, -2.2))]
    path = tmp_path / "a.cif"
    half = [(*end, 0.5) for end in ends]
    crystal = read_crystal(write(path, rows + half, ["occupancy"]))
    assert crystal.atoms.symbols.count("Cl") == 1
    assert not crystal.conflicts

    # Two that are missing now and then are both there in the others.
    most = [(*end, 0.8) for end in ends]
    crystal = read_crystal(write(path, rows + most, ["occupancy"]))
    assert crystal.atoms.symbols.count("Cl") == 2


def test_two_elements_at_one_place_are_a_conflict(tmp_path):
    rows = [
        ("C1", "C", (0, 0, 0)),
        ("N1", "N", (1.35, 0, 0)),
        ("O1", "O", (1.2, 0.5, 0)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert len(crystal.atoms) == 2
    assert len(crystal.conflicts) == 1


def test_equal_conflicts_are_described_once(tmp_path):
    rows = []
    for k in range(3):
        rows += [
            (f"C{k}", "C", (0, 0, 3 * k)),
            (f"N{k}", "N", (1.35, 0, 3 * k)),
            (f"O{k}", "O", (1.2, 0.5, 3 * k)),
        ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    ((atoms, text),) = crystal.conflicts
    assert Counter(crystal.atoms.symbols[i] for i in atoms).total() == 3
    assert "3 such places" in text


@pytest.mark.parametrize("turn", [40, 90])
def test_the_order_of_the_lines_does_not_decide(tmp_path, turn):
    rows = disordered_ring(turn, 0.5, labelled=False)
    columns = ["occupancy", "disorder_group"]
    found = []
    for seed in range(6):
        order = np.random.default_rng(seed).permutation(len(rows))
        path = write(tmp_path / "a.cif", [rows[i] for i in order], columns)
        crystal = read_crystal(path)
        found.append((crystal.labels, crystal.atoms.positions.tolist()))

    assert found == found[:1] * len(found)


@pytest.mark.parametrize("neighbor", ["O", "H", "partial"])
def test_a_split_position_still_links_the_metals(tmp_path, neighbor):
    # A chain of zinc atoms and N≡C–C–C–C≡N. Only C2 reaches C3. The
    # alternative C5 avoids a close contact, but would break every chain.
    rows = [
        ("Zn1", "Zn", (0, 0, 0)),
        ("N1", "N", (2, 0, 0)),
        ("C1", "C", (3.14, 0, 0)),
        ("C2", "C", (4.59, 0, 0)),
        ("C3", "C", (6.1, 0, 0)),
        ("C4", "C", (7.6, 0, 0)),
        ("N2", "N", (8.74, 0, 0)),
        ("C5", "C", (4.0, 0.6, 0)),
    ]
    columns = []
    match neighbor:
        case "O":
            rows.append(("O1", "O", (4.59, -1.96, 0)))
        case "H":
            # Too far away to be bonded to C2, too close to stay with it.
            rows += [
                ("H1", "H", (4.59, -1.36, 0)),
                ("C6", "C", (4.59, -2.4, 0)),
            ]
        case "partial":
            # The two alternatives add up to one. The more frequent one
            # would break the chain without leaving a count discrepancy.
            columns = ["occupancy"]
            shares = {"C2": 0.4, "C5": 0.6}
            rows = [(*row, shares.get(row[0], 1.0)) for row in rows]
    path = write(tmp_path / "chain.cif", rows, columns, size=10.74)

    parts = pm.decompose(path, ambiguous="accept")

    assert parts.net.periodicity == 1
    assert "C2" in parts.crystal.labels
    assert "C5" not in parts.crystal.labels
    assert "H1" not in parts.crystal.labels
    assert parts.doubts
    with pytest.raises(DecompositionError, match="does not tell which atoms"):
        pm.decompose(path)


def test_a_molecule_across_a_cell_face_stays_a_molecule(tmp_path):
    # Neither of two oxygen positions can reach the next copy of zinc.
    rows = [
        ("Zn1", "Zn", (0, 0, 0)),
        ("O1", "O", (-1.9, 0, 0)),
        ("N1", "N", (-2, 0.4, 0)),
    ]
    path = write(tmp_path / "finite.cif", rows, [], size=8)

    with pytest.raises(DecompositionError, match="consists of molecules"):
        pm.decompose(path, ambiguous="accept")


@pytest.mark.parametrize("shared_count", [False, True])
def test_when_an_expanded_region_can_share_its_solution(
    monkeypatch, shared_count
):
    # Two positions of each end of a bond. The second pair is just far
    # enough apart to look like another bond. Both positions of the first
    # end then close a triangle, so the choice must include all four.
    first = np.array(
        [(-0.35, 0, 0), (0.35, 0, 0), (-0.55, 1.25, 0), (0.55, 1.25, 0)]
    )
    second = first[::-1] + np.array([5, 0, 0])
    positions = np.vstack((first, second))
    if shared_count:
        # Each fixed atom has both positions of the first end as neighbors.
        # A count for its neighbors does not tell the rest of its surroundings.
        positions = np.vstack((positions, (0, -1.4, 0), (5, -1.4, 0)))
    n = len(positions)
    sizes = []

    def limited(problem):
        sizes.append(len(problem.value))
        return select(problem)[0], False

    monkeypatch.setattr(disorder, "select", limited)
    choice = disorder.choose_arrangement(
        [6] * n,
        (positions / 10) % 1,
        10 * np.eye(3),
        np.ones(n),
        [None] * n,
        [f"C{i}" for i in range(n)],
    )

    assert sizes == ([2, 2, 4, 4] if shared_count else [2, 2, 4])
    assert choice.kept[:4].sum() == 2
    if not shared_count:
        assert np.array_equal(choice.kept[:4], choice.kept[4:][::-1])
