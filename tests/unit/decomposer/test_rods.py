"""Frameworks of rods and sheets come apart into one period of them."""

from collections import Counter

import ase
import ase.build
import numpy as np
import pytest

import pormake as pm
from pormake.net import NetDescription, NetNode

LAYERS = {
    "hcb": (120.0, "P6/mmm", 3**0.5, 3, (1 / 3, 2 / 3, 0.0)),
    "sql": (90.0, "P4/mmm", 1.0, 4, (0.0, 0.0, 0.0)),
}
FRAMEWORKS = {
    "mof74": ("hcb", "Zn-MOF-74", "dobdc-ring"),
    "mil53": ("sql", "Al-MIL-53", "E14"),
    "dobpdc": ("hcb", "Zn-dobpdc", None),
}


def layer(name):
    """Return a layer net, which is not bundled."""
    angle, group, a, coordination, position = LAYERS[name]
    return pm.Topology.from_net(
        NetDescription(
            name=name,
            space_group=group,
            cell=(a, a, 10.0, 90.0, 90.0, angle),
            nodes=(NetNode("V1", coordination, position),),
            edges=(),
            periodicity=2,
        )
    )


def build(name):
    """Return a framework of rods."""
    net, rod, linker = FRAMEWORKS[name]
    topology = layer(net)
    blocks = [None] * topology.n_slots
    for i in topology.node_indices:
        blocks[i] = pm.load_periodic_block(rod)
    if linker:
        for i in topology.edge_indices:
            blocks[i] = (
                pm.Database().get_bb(linker)
                if linker == "E14"
                else pm.load_periodic_block(linker)
            )
    return pm.PeriodicBuilder().build(topology, blocks)


def disguise(atoms, whole):
    """Return the same crystal in another cell, order and place."""
    rng = np.random.default_rng(3)
    larger = ase.build.make_supercell(atoms, np.array(whole))
    larger = larger[rng.permutation(len(larger))]
    larger.positions += rng.integers(-1, 2, (len(larger), 3)) @ larger.cell
    larger.positions += rng.random(3) * 10
    larger.info.clear()
    return larger


def content(parts):
    """Return how often each unit occurs per cell."""
    return Counter({u.known_as or u.formula: u.count for u in parts.units})


@pytest.fixture(scope="module", params=FRAMEWORKS)
def framework(request):
    return request.param, build(request.param)


def test_rods_come_back(framework):
    name, built = framework
    net, rod, linker = FRAMEWORKS[name]
    parts = pm.decompose(built.atoms)
    (node,) = parts.nodes
    assert node.known_as == rod
    assert isinstance(node.block, pm.PeriodicBlock)
    assert [unit.known_as for unit in parts.linkers] == [linker] * bool(linker)
    assert parts.net.periodicity == 2
    assert parts.net.coordination == {("node1", LAYERS[net][3]): node.count}
    proof = parts.verify()
    assert proof.is_reproduced
    assert proof.max_displacement < 0.05


@pytest.mark.parametrize(
    "whole",
    [
        [[1, 0, 0], [0, 1, 0], [0, 0, 2]],
        [[1, 0, 1], [0, 1, 0], [0, 0, 1]],
        [[0, 0, 1], [1, 0, 1], [0, 1, 1]],
    ],
    ids=["double period", "sheared", "along a"],
)
def test_the_period_does_not_depend_on_the_cell(framework, whole):
    _, built = framework
    atoms = disguise(built.atoms, whole)
    parts = pm.decompose(atoms)
    n_cells = round(abs(np.linalg.det(whole)))
    once = content(pm.decompose(built.atoms))
    assert content(parts) == Counter({k: n * n_cells for k, n in once.items()})
    assert sum(len(c.atoms) for c in parts.contents) == len(atoms)
    assert parts.verify().max_displacement < 0.05


def test_a_modulated_rod_keeps_its_long_period():
    """Two periods that differ are not one."""
    atoms = ase.build.make_supercell(build("mil53").atoms, np.diag([1, 1, 2]))
    metal = np.flatnonzero(atoms.numbers == 13)[0]
    atoms.positions[metal] += [0.2, 0.0, 0.0]
    (node,) = pm.decompose(atoms).nodes
    single = pm.load_periodic_block("Al-MIL-53")
    assert node.block.n_atoms == 2 * single.n_atoms


def test_linkers_between_rods_are_exchanged():
    longer = pm.Database().get_bb("E34")
    parts = pm.decompose(build("mil53").atoms)
    new = pm.decompose(parts.replace({"E14": longer}).build().atoms)
    assert content(new)["E34"] == content(parts)["E14"]
    assert new.nodes[0].known_as == "Al-MIL-53"
    with pytest.raises(ValueError, match="is a finite unit"):
        parts.replace({"linker1": pm.load_periodic_block("Al-MIL-53")})


def pillared_sheets():
    """Return layers of zinc and oxygen atoms with bipyridine in between."""
    a, zn_n, cc = 3.9, 2.1, 1.48
    # One pyridine ring, its nitrogen atom at the origin and its axis along z.
    ring = [("N", 0, 0), ("C", 1.14, 0.69), ("C", -1.14, 0.69)]
    ring += [("C", 1.19, 2.08), ("C", -1.19, 2.08), ("C", 0, 2.80)]
    ring += [("H", 2.05, 0.10), ("H", -2.05, 0.10)]
    ring += [("H", 2.13, 2.62), ("H", -2.13, 2.62)]
    c = 2 * (zn_n + 2.80) + cc
    symbols, positions = ["Zn", "O", "O"], [(0, 0, 0), (a / 2, 0, 0)]
    positions.append((0, a / 2, 0))
    for sign in (1, -1):
        for symbol, x, z in ring:
            symbols.append(symbol)
            positions.append((x, 0, sign * (zn_n + z)))
    return ase.Atoms(symbols, positions, cell=[a, a, c], pbc=True)


@pytest.mark.parametrize(
    "whole", [np.eye(3, dtype=int), [[2, 1, 0], [0, 1, 0], [1, 0, 1]]]
)
def test_sheets_come_out_whole(whole):
    atoms = disguise(pillared_sheets(), whole)
    parts = pm.decompose(atoms)
    (sheet,) = parts.units
    assert isinstance(sheet.block, pm.PeriodicBlock)
    assert sheet.block.periodicity == 2
    assert sheet.formula == "C10H8N2O2Zn"
    assert sheet.n_connection_points == 2
    assert sheet.count == round(abs(np.linalg.det(whole)))
    proof = parts.verify()
    assert proof.is_complete
    assert proof.max_displacement < 0.05
