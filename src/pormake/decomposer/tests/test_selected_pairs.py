"""A group that wins a split-site choice can contain a short C–N bond."""

from itertools import product

import numpy as np
import pytest

from pormake.decomposer.crystal import read_crystal


def fragment(rows, mirror=False, wrap=False, reverse=False):
    """Encode synthetic fragments with either one or two symmetry copies."""
    lines = ["data_split"]
    lines += [f"_cell_length_{x} 18" for x in "abc"]
    lines += [f"_cell_angle_{x} 90" for x in ("alpha", "beta", "gamma")]
    lines += ["loop_", "_symmetry_equiv_pos_as_xyz", "x,y,z"]
    if mirror:
        lines.append("-x,-y,-z")
    lines += ["loop_"]
    lines += [
        "_atom_site_" + x
        for x in (
            "label",
            "type_symbol",
            "fract_x",
            "fract_y",
            "fract_z",
            "occupancy",
            "disorder_assembly",
            "disorder_group",
        )
    ]
    offset = np.array([17.45 if wrap else 6, 5, 5])
    for label, pos, occ, assembly, group in rows[::-1] if reverse else rows:
        xyz = (np.asarray(pos) + offset) % 18 / 18
        lines.append(
            " ".join(
                [
                    label,
                    label[:-1],
                    *(f"{x:.10f}" for x in xyz),
                    str(occ),
                    assembly,
                    str(group),
                ]
            )
        )
    return "\n".join(lines) + "\n"


def ligand(length=1.19, model="paired", assembly="X"):
    """Place a short bent C–N bond next to a pair of competing carbon sites."""
    positions = {
        "C1": (0, 0, 0),
        "N1": (length, 0, 0),
        "C2": (-0.725, 1.256, 0),
        "C4": (length + 0.75, -1.299, 0),
        "H1": (-0.48, -0.831, 0),
        "Cu1": (length + 1.045, 1.81, 0),
        "C5": (-2.11, 1.19, 0.31),
        "C6": (-2.11, 1.19, -0.31),
        "C7": (-1.55, 2.45, 0),
    }
    primary = {"C1", "H1", "C2", "C5"}
    if model != "apart":
        primary.update(["N1", "C4", "Cu1"])
    rows = []
    for atom, pos in positions.items():
        g = 1 if atom in primary else 2
        share = 0.6 if g == 1 else 0.4
        if model == "negative":
            g = -g
        if model == "unsettled":
            share *= 0.9
        rows.append((atom, pos, share, assembly, g))
    return rows


def bonds(path, text, left, right):
    """Orient each bond from left to right and return its actual cell image."""
    path.write_text(text)
    c = read_crystal(path)
    images = []
    for (i, j), step in zip(c.bonds, c.bond_images, strict=True):
        if (c.labels[i], c.labels[j]) == (right, left):
            i, j, step = j, i, -step
        if (c.labels[i], c.labels[j]) == (left, right):
            images.append(tuple(step))
    return c, sorted(images)


@pytest.mark.parametrize(
    "mirror,wrap,reverse", list(product([False, True], repeat=3))
)
@pytest.mark.parametrize("assembly", ["X", "."])
def test_short_bond_stays_in_selected_group(
    tmp_path, mirror, wrap, reverse, assembly
):
    """Positive local group membership establishes co-occupation in each copy."""
    text = fragment(ligand(assembly=assembly), mirror, wrap, reverse)
    c, images = bonds(tmp_path / "pair.cif", text, "C1", "N1")
    expected = [(int(wrap), 0, 0)]
    if mirror:
        expected.insert(0, (-int(wrap), 0, 0))
    assert images == expected
    assert not c.conflicts
    assert "C6" not in c.labels


@pytest.mark.parametrize(
    "length,model",
    [
        (1.19, "apart"),
        (1.19, "negative"),
        (1.19, "unsettled"),
        (1.06, "paired"),
    ],
)
def test_incompatible_pair_stays_excluded(tmp_path, length, model):
    """Separate, unresolved or physically overlapping positions remain ineligible."""
    text = fragment(ligand(length, model), True, True, True)
    _, images = bonds(tmp_path / "pair.cif", text, "C1", "N1")
    assert not images


def remove_tags(rows):
    """Construct the all-full, ungrouped version of precisely these rows."""
    return [(atom, pos, 1, ".", ".") for atom, pos, *_ in rows]


def donor(swapped):
    """An equally plausible ligand can face either of two nearby metal positions."""
    rows = []
    for n, d in enumerate([-0.38, 0.38], 1):
        for sym, xyz in [
            ("Cd", (0, d, 0)),
            ("O", (2.17, d, 0)),
            ("C", (2.94, d + 1.0, 0)),
        ]:
            g = 3 - n if swapped and sym != "Cd" else n
            rows.append((sym + str(n), xyz, 0.6 if g == 1 else 0.4, "M", g))
    return rows


@pytest.mark.parametrize(
    "mirror,wrap,reverse", list(product([False, True], repeat=3))
)
def test_stripping_destroys_the_choice(tmp_path, mirror, wrap, reverse):
    """Opposite metal and C–N answers can yield byte-identical stripped CIFs."""
    for left, right, paired, separate in [
        ("Cd1", "O1", donor(False), donor(True)),
        ("C1", "N1", ligand(), ligand(model="apart")),
    ]:

        def encode(rows):
            return fragment(rows, mirror, wrap, reverse)

        assert encode(remove_tags(paired)) == encode(remove_tags(separate))
        _, present = bonds(tmp_path / "pair.cif", encode(paired), left, right)
        _, absent = bonds(tmp_path / "pair.cif", encode(separate), left, right)
        assert len(present) == 1 + int(mirror)
        assert not absent


@pytest.mark.parametrize(
    "model",
    [
        "different_assembly",
        "disjoint_copy",
        "half_only",
        "stripped",
        "unresolved_shares",
        "short_CO",
    ],
)
def test_unrelated_contacts_are_not_new_bonds(tmp_path, model):
    """A matching number alone, or overlap across copies, cannot settle the pair."""
    rows = ligand()
    if model == "different_assembly":
        rows = [
            (k, x, q, "Y" if k in {"N1", "C4", "Cu1"} else a, g)
            for k, x, q, a, g in rows
        ]
    if model == "disjoint_copy":
        # For the second fragment, put the other symmetry mate in the asymmetric unit.
        rows = [
            (
                k,
                (-np.asarray(x) - 2 * np.array([6, 5, 5]))
                if k in {"N1", "C4", "Cu1"}
                else x,
                q,
                a,
                g,
            )
            for k, x, q, a, g in rows
        ]
    if model == "half_only":
        rows = [(k, x, 0.5, a, g) for k, x, q, a, g in rows if g == 1]
    if model == "stripped":
        rows = remove_tags(rows)
    if model == "unresolved_shares":
        rows = [
            (k, x, 0.56 if k == "N1" else q, a, g) for k, x, q, a, g in rows
        ]
    if model == "short_CO":
        rows = [
            ("O1" if k == "N1" else k, x, q, a, g)
            for k, x, q, a, g in ligand(1.14)
        ]
    _, images = bonds(
        tmp_path / "pair.cif",
        fragment(rows, True),
        "C1",
        "O1" if model == "short_CO" else "N1",
    )
    assert not images


@pytest.mark.parametrize("length,n", [(1.10249, 0), (1.1025, 2), (1.10251, 2)])
def test_equivalent_selected_pairs_share_a_lower_bound(tmp_path, length, n):
    """At the shortest admitted length both copies still agree."""
    for wrap in (True, False):
        text = fragment(ligand(length), True, wrap)
        _, images = bonds(tmp_path / "pair.cif", text, "C1", "N1")
        assert len(images) == n
