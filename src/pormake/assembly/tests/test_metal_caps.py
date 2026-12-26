"""Metal atoms get another cap than all other atoms."""

import logging

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.assembly.capping import cap_ends, remove_linkers, remove_nodes
from pormake.blocks.metals import needs_donor

#: Usual lengths of the bonds to caps (angstrom).
USUAL = {
    ("Zn", "O"): (1.9, 2.12),
    ("Cu", "O"): (2.0, 2.2),
    ("Fe", "O"): (2.0, 2.2),
    ("C", "H"): (1.05, 1.11),
    ("N", "H"): (0.99, 1.06),
}


@pytest.fixture
def water(database):
    return database.get_bb("C_water")


@pytest.fixture
def messages(caplog, monkeypatch):
    """Return a function that lists the warnings so far."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)
    caplog.set_level(logging.WARNING, logger="pormake")
    return lambda: [record.getMessage() for record in caplog.records]


def star(arms, name, geometry="square"):
    """Return a node with an atom of its own at each of its ends.

    ``arms`` are the symbols of these atoms. All are bonded to a silicon atom in
    the middle. The first two sides are opposite in a square.
    """
    middle = pm.single_atom("Si", geometry, 1.0).connection_points
    sides = middle[[0, 2, 1, 3]]
    radii = np.array([{"C": 0.75, "N": 0.71}.get(a, 1.22) for a in arms])
    n = len(arms)
    return pm.BuildingBlock.from_atoms(
        ase.Atoms(
            ["Si", *arms, *["X"] * n],
            np.vstack([[[0, 0, 0]], 2 * sides, (2 + radii[:, None]) * sides]),
        ),
        name,
        [(0, k + 1) for k in range(n)] + [(k + 1, k + 1 + n) for k in range(n)],
    )


@pytest.fixture
def pts(database):
    """Return a function that puts blocks on a net of squares and tetrahedra."""
    net = database.get_topo("pts")
    square = next(
        t
        for t in (0, 1)
        if pm.Locator().calculate_rmsd(
            net.local_structure(int(np.flatnonzero(net.node_types == t)[0])),
            database.get_bb("N_square_Zn"),
        )
        < 0.2
    )

    def put(metal_on_squares, linker):
        shapes = {square: "square", 1 - square: "tetrahedral"}
        nodes = {
            t: database.get_bb(f"N_{shape}_Zn")
            if (shape == "square") == metal_on_squares
            else star("CCCC", "organic", shape)
            for t, shape in shapes.items()
        }
        linkers = {(0, 1): database.get_bb(linker)}
        return net, pm.Builder().make_bbs_by_type(net, nodes, linkers)

    return put


def find_caps(framework, slots):
    """Return the bonds from what is left to the caps in some slots.

    Each is given as the elements of its atoms, that of the cap last, and its
    length.
    """
    atoms, owners = framework.atoms, framework.atom_slots
    found = []
    for i, j in framework.bonds.tolist():
        for one, other in ((i, j), (j, i)):
            if owners[one] not in slots and owners[other] in slots:
                pair = (atoms.symbols[one], atoms.symbols[other])
                length = atoms.get_distance(one, other, mic=True)
                found.append((pair, length))
    return found


def build_both(net, bbs, changed, **options):
    """Build with and without a defect, and check all but the caps.

    Returns
    -------
    list of (str, str)
        The elements that are bonded where the caps are, in rising order.
    """
    options = {"max_enlarged_atoms": 0, **options}
    whole = pm.Builder().build(net, bbs, **options)
    framework = pm.Builder().build(net, changed, **options)
    slots = {
        i
        for i, (a, b) in enumerate(zip(bbs, changed, strict=True))
        if a is not b
    }
    # Nothing else has moved. The same calculation can end in other last digits.
    left, before = (
        f.atoms[~np.isin(f.atom_slots, list(slots))] for f in (framework, whole)
    )
    assert np.array_equal(left.numbers, before.numbers)
    for part in ("positions", "cell"):
        np.testing.assert_allclose(
            getattr(left, part)[:], getattr(before, part)[:], rtol=0, atol=1e-6
        )
    caps = find_caps(framework, slots)
    for (atom, cap), _ in caps:
        assert (cap == "O") == needs_donor(atom)
    # Blocks that have not settled leave gaps, which are not those of the caps.
    if framework.info["settled"] and framework.info["strain"] < 1:
        for pair, length in caps:
            low, high = USUAL[pair]
            assert low < length < high, pair
    # Every atom of a cap belongs to the slot, and every cap is bonded once.
    n_water = sum(cap == "O" for (_, cap), _ in caps)
    own = framework.atoms[np.isin(framework.atom_slots, list(slots))]
    assert len(own) == 3 * n_water + len(caps) - n_water
    return sorted(pair for pair, _ in caps)


@pytest.mark.parametrize("metal", ["Zn", "Cu", "Fe"])
@pytest.mark.parametrize("remove", [remove_linkers, remove_nodes])
def test_only_metal_atoms_are_left(database, water, messages, metal, remove):
    """It is the same as with water as the only cap, to the last bit."""
    net = database.get_topo("pcu") * (2, 1, 1)
    bbs = pm.Builder().make_bbs_by_type(
        net,
        {0: database.get_bb(f"N_octahedral_{metal}")},
        {(0, 0): database.get_bb("E_bipyridine")},
    )
    kind = net.edge_indices if remove is remove_linkers else net.node_indices
    changed = remove(net, bbs, int(kind[0]), "H", water)
    assert build_both(net, bbs, changed) == [(metal, "O")] * 2
    one = remove(net, bbs, int(kind[0]), water)
    frameworks = [pm.Builder().build(net, each) for each in (changed, one)]
    assert frameworks[0].atoms == frameworks[1].atoms
    assert frameworks[0].bonds.tolist() == frameworks[1].bonds.tolist()
    assert not any("hydride" in message for message in messages())


def test_only_carbon_atoms_are_left(database, water):
    """The clusters of UiO-66 end in carboxylates, so they become formates."""
    net = database.get_topo("fcu")
    bbs = pm.Builder().make_bbs_by_type(
        net, {0: database.get_bb("N419")}, {(0, 0): database.get_bb("E14")}
    )
    for changed, n in (
        (remove_linkers(net, bbs, 4, "H", water), 2),
        (remove_nodes(net, bbs, 0, "H", water), 12),
    ):
        assert build_both(net, bbs, changed) == [("C", "H")] * n


@pytest.mark.parametrize("linker", ["E201", "E_bipyridine"])
@pytest.mark.parametrize("metal_on_squares", [True, False])
def test_a_linker_between_a_metal_and_carbon_atoms(
    water, pts, linker, metal_on_squares
):
    """Both caps are in the place of one linker."""
    net, bbs = pts(metal_on_squares, linker)
    edge = int(net.edge_indices[0])
    changed = remove_linkers(net, bbs, edge, "H", water)
    [block] = [
        new for new, old in zip(changed, bbs, strict=True) if new is not old
    ]
    assert "1 H" in block.name and "1 C_water" in block.name
    pairs = [("C", "H"), ("Zn", "O")]
    assert build_both(net, bbs, changed) == pairs
    # Every water molecule and every hydrogen atom is a part of its own.
    assert sorted(np.bincount(block.parts[block.atoms.numbers > 0])) == [1, 3]


@pytest.mark.parametrize("slots", [[0], [1], [0, 5], [2, 3]])
@pytest.mark.parametrize("name", ["E14", None])
def test_nodes_with_ends_of_both_kinds(database, water, name, slots):
    """Which of its ends meet the defect shows only when all is arranged."""
    net = database.get_topo("nbo") * (2, 1, 1)
    node = star(["Zn", "Zn", "C", "C"], "both")
    linker = name and database.get_bb(name)
    bbs = pm.Builder().make_bbs_by_type(net, {0: node}, {(0, 0): linker})
    nodes = net.node_indices[slots].tolist()
    changed = remove_nodes(net, bbs, nodes, "H", water)
    found = build_both(net, bbs, changed)
    assert len(found) >= 4
    if name:
        edges = net.edge_indices[slots].tolist()
        changed = remove_linkers(net, bbs, edges, "H", water)
        assert len(build_both(net, bbs, changed)) == 2 * len(edges)


def test_a_node_that_is_bonded_directly_to_both_kinds(database, water):
    """Its neighbors are metal atoms on some sides and carbon on others."""
    net = database.get_topo("nbo")
    zinc, organic = database.get_bb("N_square_Zn"), star("CCCC", "organic")
    bbs = pm.Builder().make_bbs_by_type(net, {0: organic})
    node = int(net.node_indices[0])
    ends = [net.get_edge_ends(n.index)[:2] for n in net.neighbor_list[node]]
    others = sorted({i for pair in ends for i in pair if i != node})
    for other in others[: len(others) // 2]:
        bbs[other] = zinc.copy()
    changed = remove_nodes(net, bbs, node, "H", water)
    found = build_both(net, bbs, changed)
    assert set(found) == {("C", "H"), ("Zn", "O")}
    assert len(found) == 4


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
@pytest.mark.parametrize("optimize", [True, False])
def test_given_permutations_do_not_mislead(water, pts, order, optimize):
    """The user turns the linker, and water still finds the zinc atom."""
    net, bbs = pts(True, "E201")
    given = {int(i): order for i in net.edge_indices}
    options = {
        "permutations": given,
        "optimize_orientation": optimize,
    }
    edge, node = int(net.edge_indices[3]), int(net.node_indices[0])
    changed = remove_linkers(net, bbs, edge, "H", water)
    pairs = [("C", "H"), ("Zn", "O")]
    assert build_both(net, bbs, changed, **options) == pairs
    changed = remove_nodes(net, bbs, node, "H", water)
    assert len(set(build_both(net, bbs, changed, **options))) == 1


def test_one_after_the_other(database, water):
    """A block keeps both of its caps if a neighbor is removed as well."""
    net = database.get_topo("nbo") * (2, 1, 1)
    bbs = pm.Builder().make_bbs_by_type(
        net, {0: star(["Zn", "Zn", "C", "C"], "both")}
    )
    first = int(net.node_indices[0])
    ends = net.get_edge_ends(net.neighbor_list[first][0].index)[:2]
    [second] = set(ends) - {first}
    shared = sum(
        first in net.get_edge_ends(n.index)[:2]
        for n in net.neighbor_list[second]
    )
    changed = remove_nodes(net, bbs, first, "H", water)
    changed = remove_nodes(net, changed, second, "H", water)
    assert len(build_both(net, bbs, changed)) == 8 - 2 * shared


def test_only_hydrogen_on_metal_atoms_is_reported(database, water, messages):
    net = database.get_topo("pcu")
    bbs = pm.Builder().make_bbs_by_type(
        net,
        {0: database.get_bb("N_octahedral_Zn")},
        {(0, 0): database.get_bb("E_bipyridine")},
    )
    edge = int(net.edge_indices[0])
    remove_linkers(net, bbs, edge, "H", water)
    assert messages() == []
    remove_linkers(net, bbs, edge, water, "H")
    remove_linkers(net, bbs, edge)
    assert [("hydride" in m, "metal_cap" in m) for m in messages()] == [
        (True, True)
    ] * 2


@pytest.mark.parametrize("metal", ["Pb", "Bi", "Hg", "Sn"])
@pytest.mark.parametrize(
    ("linker", "cap"), [("E_bipyridine", "O"), ("E14", "H")]
)
def test_metals_that_bind_carbon_too(
    database, water, messages, metal, linker, cap
):
    """What was bonded to them before tells which cap they need.

    Tetraphenyltin and its like have ordinary bonds to carbon, but lead between
    pyridines binds water like zinc.
    """
    net = database.get_topo("pcu") * (2, 1, 1)
    bbs = pm.Builder().make_bbs_by_type(
        net,
        {0: database.get_bb(f"N_octahedral_{metal}")},
        {(0, 0): database.get_bb(linker)},
    )
    edge = int(net.edge_indices[0])
    capped = remove_linkers(net, bbs, edge, "H", water)
    framework = pm.Builder().build(net, capped)
    pairs = [pair for pair, _ in find_caps(framework, {edge})]
    assert pairs == [(metal, cap)] * 2
    # A node that is missing leaves the other ends of its linkers.
    node = int(net.node_indices[0])
    framework = pm.Builder().build(
        net, remove_nodes(net, bbs, node, "H", water)
    )
    slots = {n.index for n in net.neighbor_list[node]}
    assert {pair for pair, _ in find_caps(framework, slots)} == {(metal, cap)}
    remove_linkers(net, bbs, edge)
    warned = [m for m in messages() if "hydride" in m]
    assert len(warned) == (cap == "O")


def test_the_block_knows_its_caps(database, water):
    """Its copies and mirror images do as well."""
    linker = database.get_bb("E_bipyridine")
    capped = cap_ends(linker, "H", metal_cap=water, metal_ends=[1])
    for block in (capped, capped.copy(), capped.make_chiral_building_block()):
        assert block.caps.usual.name == "H"
        assert block.caps.metal.name == "C_water"
        assert block.caps.on_metal == (False, True)
        assert block.parts.tolist() == [0, 1, 1, 1, 0, 0]
    assert capped.make_chiral_building_block().caps.metal.atoms.positions == (
        pytest.approx(-water.atoms.positions)
    )
    # Without another cap for them, it does not matter where metal atoms are.
    assert cap_ends(linker, metal_ends=[1]).caps.on_metal == (False, False)


def test_caps_that_do_not_exist_are_refused(database, water):
    linker = database.get_bb("E14")
    with pytest.raises(ValueError, match="no chemical element"):
        cap_ends(linker, metal_cap="")
    with pytest.raises(ValueError, match="E9 has 2 connection points"):
        cap_ends(linker, metal_cap=database.get_bb("E9"))
    with pytest.raises(ValueError, match=r"but no \[2\]"):
        cap_ends(linker, metal_cap=water, metal_ends=[2])


def test_both_caps_are_named_if_there_is_no_room(database, water):
    linker = database.get_bb("E_imidazolate")
    with pytest.raises(ValueError, match=r"1 Cl and 1 C_water\): they would"):
        cap_ends(linker, "Cl", metal_cap=water, metal_ends=[1])
