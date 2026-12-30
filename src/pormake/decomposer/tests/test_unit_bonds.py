"""A hand-drawn square net with alternating paddlewheels and linear linkers."""

import logging
from collections import Counter
from itertools import pairwise, product

import numpy as np
import pytest
from ase import Atoms

import pormake as pm
from pormake.decomposer.crystal import Crystal
from pormake.decomposer.cutting import Cuts
from pormake.decomposer.matching import Colors, Shape
from pormake.decomposer.units import _same_graph, find_units, lay_on, take_apart


def sheet(gaps, metal_edges, reverse=False, pillars=False):
    """Join paddlewheels in the plane and optionally along z to give pcu."""
    spacing = 9.24
    cell = np.diag([len(gaps) * spacing, spacing, 13.90 if pillars else 16.0])
    names, xyz, edges = [], [], []

    def site(symbol, r):
        names.append(symbol)
        xyz.append(r)
        return len(xyz) - 1

    def join(i, j, step=(0, 0, 0)):
        edges.append((i, j, step))

    x, y, z = np.eye(3)
    ends = {}
    for k, (d, bonded) in enumerate(zip(gaps, metal_edges, strict=True)):
        center = spacing * k * x
        a, b = [site("Co", center + s * z * d / 2) for s in (-1, 1)]
        if bonded:
            join(a, b)
        if pillars:
            chain = [b] + [
                site(sym, center + h * z)
                for sym, h in zip(
                    "OCCCCO", (3.44, 4.89, 6.34, 7.56, 9.01, 10.46), strict=True
                )
            ]
            for i, j in pairwise(chain):
                join(i, j)
            join(chain[-1], a, (0, 0, 1))
        for t, axis in enumerate((x, y)):
            for sign in (-1, 1):
                v = axis * sign
                c = site("C", center + 2.56 * v)
                ends[k, t, sign] = c
                for side, m in ((-1, a), (1, b)):
                    o = site("O", center + 1.98 * v + side * 1.10 * z)
                    join(m, o)
                    join(o, c)
    for k in range(len(gaps)):
        for t, axis in enumerate((x, y)):
            a, b = [site("C", spacing * k * x + h * axis) for h in (4.01, 5.23)]
            join(ends[k, t, 1], a)
            join(a, b)
            nxt = (k + 1) % len(gaps) if t == 0 else k
            join(b, ends[nxt, t, -1], (int(t == 0 and nxt == 0), t, 0))
    atoms = Atoms(names, positions=xyz, cell=cell, pbc=True)
    if reverse:
        atoms = atoms[::-1]
        edges = [
            (len(atoms) - 1 - j, len(atoms) - 1 - i, tuple(-np.array(s)))
            for i, j, s in reversed(edges)
        ]
    return pm.Framework(
        atoms,
        np.array([(i, j) for i, j, s in edges]),
        ["S"] * len(edges),
        {},
        bond_images=np.array([s for i, j, s in edges]),
    )


def directed_bonds(framework):
    """Identify each end by element and place, and its partner by the bond vector."""
    atoms = framework.atoms
    places = atoms.get_scaled_positions().round(7) % 1
    counts = Counter()
    for (i, j), image in zip(
        framework.bonds, framework.bond_images, strict=True
    ):
        vector = (
            atoms.positions[j] - atoms.positions[i] + image @ atoms.cell.array
        )
        for a, step in ((i, vector), (j, -vector)):
            counts[
                atoms.numbers[a], tuple(places[a]), tuple(step.round(6))
            ] += 1
    return counts


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "gaps, bonds, infer",
    [
        ((2.65, 2.90), (True, False), False),
        ((2.70, 2.70), (True, False), False),
        ((2.65, 2.65, 2.90), (True, True, False), False),
        ((2.65, 2.65, 2.90), (True, True, False), True),
        ((2.65, 2.90), (True, True), False),
        ((2.65, 2.90), (False, False), False),
    ],
)
def test_every_copy_keeps_its_bonds(gaps, bonds, infer, reverse):
    source = sheet(gaps, bonds, reverse)
    parts = pm.decompose(source.atoms if infer else source)
    assert directed_bonds(parts.crystal) == directed_bonds(source)
    assert directed_bonds(parts.build()) == directed_bonds(source)
    assert len(parts.nodes) == len(set(bonds))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("bonds", [(True, False), (True, True), (False, False)])
def test_one_pcu_type_cannot_replace_two_graphs(bonds, reverse):
    parts = pm.decompose(sheet((2.65, 2.90), bonds, reverse, pillars=True))
    assert parts.net.name == "pcu"
    choice = parts.net.blocks_by_type
    built = pm.Builder().build_by_type(
        choice.topology, choice.node_bbs, choice.edge_bbs
    )
    cobalt = built.atoms.numbers == 27
    assert cobalt.any()
    assert (
        cobalt[built.bonds].all(axis=1).sum() * 4 == sum(bonds) * cobalt.sum()
    )
    assert choice.is_own == (len(set(bonds)) > 1)


def test_a_name_stays_with_its_bonds_when_atoms_are_reordered():
    """Roundoff in the size of identical paddlewheels cannot choose node1."""
    src = sheet((2.7, 2.7), (True, False))
    for seed in range(6):
        order = np.random.default_rng(seed).permutation(len(src.atoms))
        shuffled = pm.Framework(
            src.atoms[order],
            np.argsort(order)[src.bonds],
            src.bond_types,
            {},
            bond_images=src.bond_images,
        )
        assert {
            u.name: len(u.block.bonds) for u in pm.decompose(shuffled).nodes
        } == {
            "node1": 20,
            "node2": 21,
        }


@pytest.mark.parametrize("n", [6, 8])
def test_same_bond_counts_can_hide_different_graphs(n):
    """Equivalent Co sites around O, joined in one ring or two smaller rings."""
    if n == 6:
        sites = np.vstack([np.eye(3), -np.eye(3)])
        ring = [0, 1, 2, 3, 4, 5]
        halves = [[0, 1, 2], [3, 4, 5]]
    else:
        # In the cube all metal edges also have the same length and
        # the two ends of each share the same single neighbor.
        sites = np.array(list(product([-1.0, 1.0], repeat=3)))
        ring = [0, 1, 3, 2, 6, 7, 5, 4]
        halves = [[0, 1, 3, 2], [4, 5, 7, 6]]
    sites = np.vstack([sites, np.zeros(3)])
    atoms = Atoms(
        f"Co{n}O" * 2,
        positions=np.vstack([sites, sites + np.array([6, 0, 0])]),
        cell=[12] * 3,
    )
    bonds = []
    for base, rings in [(0, [ring]), (n + 1, halves)]:
        bonds.extend((base + i, base + n) for i in range(n))
        for cycle in rings:
            bonds.extend(
                (base + i, base + j) for i, j in pairwise([*cycle, cycle[0]])
            )
    images = np.zeros((len(bonds) + 2, 3), dtype=int)
    images[-1, 0] = 1
    cuts = Cuts(
        frozenset([len(bonds), len(bonds) + 1]), frozenset(), "blocks", ()
    )
    edges = np.array([*bonds, (n, 2 * n + 1), (2 * n + 1, n)])
    for seed in (0, 1, 4):
        order = np.random.default_rng(seed).permutation(len(atoms))
        crystal = Crystal(
            "rings", atoms[order], np.argsort(order)[edges], images
        )
        units = find_units(crystal, take_apart(crystal, cuts))
        assert len({u.family for u in units}) == 2
        assert {u.name: order[u.members[0].atoms[0]] <= n for u in units} == {
            "node1": True,
            "node2": False,
        }


@pytest.mark.parametrize(
    "numbers, bonds, ties",
    [
        ([27, 28, 30], [(0, 1), (1, 2)], []),
        ([6, 7, 8], [], [(1, 2)]),
    ],
)
def test_a_tie_or_repeated_pair_cannot_stand_for_another_bond(
    numbers, bonds, ties
):
    colors = Colors()
    a, b = [
        colors.paint(
            Shape(
                np.array(numbers),
                np.eye(3),
                [*bonds, pair],
                np.zeros((0, 3)),
                ties=links,
            )
        )
        for pair, links in [((0, 1), ties), ((1, 2), [(0, 1)] if ties else [])]
    ]
    assert a.signature == b.signature
    assert lay_on(a, b, for_rebuild=True) is None
    assert not _same_graph(a, b)


@pytest.mark.parametrize("image", [0, 1])
def test_a_rod_keeps_the_image_of_each_bond(image, caplog, monkeypatch):
    """Two rods with the same pairs. Only a shift of the Co-N bond opens the triangle."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)
    sites = np.array([[0, 0, 0], [0, 0, 1.5], [1, 0, 0.5]])
    atoms = Atoms(
        "CoON" * 2,
        positions=np.vstack([sites, sites + np.array([5, 0, 0])]),
        cell=[10, 10, 3],
    )
    bonds = [(0, 1), (0, 1), (1, 2), (0, 2)]
    images = np.zeros((8, 3), dtype=int)
    # Visit the two copies of O in opposite orders in the two rods.
    images[[1, 4, 7], 2] = [-1, -1, image]
    crystal = Crystal(
        "rods",
        atoms,
        np.array(bonds + [(i + 3, j + 3) for i, j in bonds]),
        images,
    )
    units = find_units(
        crystal,
        take_apart(crystal, Cuts(frozenset(), frozenset(), "blocks", ())),
    )
    expected = [0.5, 3.5] if image else [0.5]
    assert len({u.family for u in units}) == len(expected)
    assert sorted(u.block.bond_vectors[-1, 2] for u in units) == pytest.approx(
        expected
    )
    # The longer Co-N bond reaches past the nearest nitrogen.
    warnings = [
        r.getMessage()
        for r in caplog.records
        if "much longer" in r.getMessage()
    ]
    assert len(warnings) == image
    if image:
        assert "3.64 angstrom" in warnings[0]
