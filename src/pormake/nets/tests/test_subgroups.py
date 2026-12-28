"""Descent of a net to lower symmetry, down to P1."""

import itertools
import pickle
import random
import tracemalloc
from collections import Counter
from types import SimpleNamespace

import ase
import numpy as np
import pytest
import spglib
from ase.cell import Cell

import pormake
from pormake.nets.operations import (
    NetGroup,
    NetSlots,
    lattice_rotations,
    subgroups_of,
)
from pormake.nets.subgroups import lower_symmetry, maximal_subgroups, to_p1


@pytest.fixture(scope="module")
def load(database):
    """Return a loader of bundled nets that reads each file once."""
    loaded = {}

    def load(name):
        if name not in loaded:
            path = database.topo_dir / f"{name}.cgd"
            loaded[name] = pormake.Topology(path)
        return loaded[name].copy()

    return load


def find(reductions, space_group, **attributes):
    """Return the only reduction with this symbol and these attributes."""
    (found,) = [
        r
        for r in reductions
        if r.space_group == space_group
        and all(getattr(r, k) == v for k, v in attributes.items())
    ]
    return found


def neighbors(topology):
    """Return the connectivity as comparable plain data."""
    return [
        [(n.index, tuple(n.distance_vector)) for n in around]
        for around in topology.neighbor_list
    ]


# --- Which subgroups are found ----------------------------------------------

# Maximal subgroups in International Tables (index, conjugates): the
# translationengleiche ones, then those that lose centring translations (IIa).
TABLES = {
    ("pcu", "Pm-3m"): {
        "P-43m": (2, 1),
        "P432": (2, 1),
        "Pm-3": (2, 1),
        "P4/mmm": (3, 3),
        "R-3m": (4, 4),
    },
    ("dia", "Fd-3m:2"): {
        "F-43m": (2, 1),
        "F4132": (2, 1),
        "Fd-3": (2, 1),
        "I41/amd": (3, 3),
        "R-3m": (4, 4),
    },
    ("tbo", "Fm-3m"): {
        "F-43m": (2, 1),
        "F432": (2, 1),
        "Fm-3": (2, 1),
        "I4/mmm": (3, 3),
        "R-3m": (4, 4),
        "Pm-3m": (4, 4),
        "Pn-3m": (4, 4),
    },
    ("acs", "P63/mmc"): {
        "P-62c": (2, 1),
        "P-6m2": (2, 1),
        "P63mc": (2, 1),
        "P6322": (2, 1),
        "P63/m": (2, 1),
        "P-3m1": (2, 1),
        "P-31c": (2, 1),
        "Cmcm": (3, 3),
    },
    ("vmc", "C12/c1"): {
        "Cc": (2, 1),
        "C2": (2, 1),
        "P-1": (2, 1),
        "P2/c": (2, 1),
        "P21/c": (2, 1),
        "P2/n": (2, 1),
        "P21/n": (2, 1),
    },
}
# Other settings of P2/c and P21/c; the type symbol is the same.
SAME_TYPE = {"P2/n": "P2/c", "P21/n": "P21/c"}


@pytest.mark.parametrize("name, parent", TABLES)
def test_subgroups_match_international_tables(load, name, parent):
    """The subgroups, indices and class sizes are the tabulated ones."""
    topology = load(name)
    assert topology.spacegroup == parent
    expected = Counter(
        (SAME_TYPE.get(symbol, symbol), *numbers)
        for symbol, numbers in TABLES[name, parent].items()
    )
    found = Counter(
        (r.space_group, r.index, r.n_conjugates)
        for r in maximal_subgroups(topology)
    )
    assert found == expected


@pytest.mark.parametrize(
    "cell, order",
    [
        ((5, 6, 7, 81, 95, 102), 2),
        ((5, 6, 7, 90, 101, 90), 4),
        ((5, 6, 7, 90, 90, 90), 8),
        ((5, 5, 7, 90, 90, 90), 16),
        ((5, 5, 5, 73, 73, 73), 12),
        ((5, 5, 7, 90, 90, 120), 24),
        ((5, 5, 5, 90, 90, 90), 48),
        ((5, 5, 5, 60, 60, 60), 48),
    ],
)
def test_rotations_of_a_lattice(cell, order):
    """The choice of the lattice vectors makes no difference, long or short."""
    choices = np.array(
        [
            np.eye(3),
            [[1, 0, 0], [2, 1, 0], [-1, 3, 1]],
            [[0, 1, 1], [1, 3, 0], [0, 0, 1]],
        ]
    )
    for choice in choices:
        lattice = choice @ Cell.new(cell)[:]
        rotations = lattice_rotations(lattice, 1e-3)
        assert len(rotations) == order
        by_spglib = spglib.get_symmetry(
            (lattice, [[0.0, 0.0, 0.0]], [1]), symprec=1e-3
        )["rotations"]
        assert {r.tobytes() for r in rotations} == {
            r.astype(int).tobytes() for r in by_spglib
        }


def reference_operations(hall_number, supercell):
    """Return a tabulated space group modulo the lattice of a supercell."""
    table = spglib.get_symmetry_from_database(hall_number)
    m = np.array(supercell)
    rotations, translations = [], []
    for w, t in zip(table["rotations"], table["translations"], strict=True):
        w = w * m / m[:, None]
        if (w != np.rint(w)).any():
            continue
        for lost in itertools.product(*map(range, supercell)):
            rotations.append(w.astype(int))
            translations.append((t + lost) / m % 1)
    return np.array(rotations), np.array(translations)


def brute_force_maximal_subgroups(rotations, translations):
    """Find maximal subgroups by enumerating every subgroup.

    Knows nothing about lattices or point groups: it only multiplies
    operations. Returns (space group number, index, class size) of every
    conjugacy class.
    """
    grid = 48
    translations = np.rint(translations * grid).astype(int)
    keys = [
        (*w.ravel().tolist(), *(t % grid).tolist())
        for w, t in zip(rotations, translations, strict=True)
    ]
    index = {key: i for i, key in enumerate(keys)}
    n = len(keys)
    product = [
        [
            index[
                (
                    *(rotations[a] @ rotations[b]).ravel().tolist(),
                    *(
                        (rotations[a] @ translations[b] + translations[a])
                        % grid
                    ).tolist(),
                )
            ]
            for b in range(n)
        ]
        for a in range(n)
    ]
    identity = next(i for i in range(n) if product[i] == list(range(n)))

    def generate(subgroup, g):
        members, frontier = set(subgroup) | {g}, [g]
        while frontier:
            a = frontier.pop()
            for b in list(members):
                for c in (product[a][b], product[b][a]):
                    if c not in members:
                        members.add(c)
                        frontier.append(c)
        return frozenset(members)

    # A subgroup is maximal if adding any other element gives the whole group.
    todo, seen, maximal = [frozenset([identity])], set(), set()
    while todo:
        subgroup = todo.pop()
        larger = {generate(subgroup, g) for g in range(n) if g not in subgroup}
        if larger == {frozenset(range(n))}:
            maximal.add(subgroup)
        new = {s for s in larger if len(s) < n} - seen
        seen |= new
        todo.extend(new)

    result = Counter()
    while maximal:
        subgroup = next(iter(maximal))
        conjugates = set()
        for g in range(n):
            inverse = product[g].index(identity)
            conjugates.add(
                frozenset(product[product[g][s]][inverse] for s in subgroup)
            )
        maximal -= conjugates
        members = sorted(subgroup)
        number = spglib.get_spacegroup_type_from_symmetry(
            rotations[members], translations[members] / grid
        ).number
        result[number, n // len(members), len(conjugates)] += 1
    return result


@pytest.mark.parametrize(
    "name, parent, hall_number, supercell",
    [
        ("nch", "P-1", 2, (3, 1, 2)),
        ("vmf", "C12/m1", 63, (1, 1, 1)),
        ("fsg", "Pmmm", 227, (1, 2, 1)),
        ("mot", "P4/mmm", 400, (1, 1, 1)),
        ("dnq", "P-4m2", 392, (1, 1, 2)),
        ("wma", "P3221", 443, (1, 1, 2)),
        ("kwh", "R-3m:H", 458, (1, 1, 1)),
        ("hms", "P-6m2", 481, (1, 1, 2)),
    ],
)
def test_no_subgroup_is_missing_or_invented(
    load, name, parent, hall_number, supercell
):
    """The list equals an exhaustive search over the tabulated operations."""
    topology = load(name)
    assert topology.spacegroup == parent

    expected = brute_force_maximal_subgroups(
        *reference_operations(hall_number, supercell)
    )
    found = Counter(
        (r.space_group_number, r.index, r.n_conjugates)
        for r in maximal_subgroups(topology * supercell)
    )
    assert found == expected


@pytest.mark.parametrize(
    "name, step",
    [
        ("pcu", None),
        ("acs", None),
        ("tbo", None),
        # Its subgroups P4122 and P4322 differ only by the sense of their screws.
        ("snb", "I4122"),
    ],
)
def test_symbol_names_the_subgroup_and_not_a_supergroup(load, name, step):
    """Atoms repeated by the operations have the reported space group.

    The slots themselves cannot show this: nodes and edges of pcu are as
    symmetric in P432 as in Pm-3m.
    """
    topology = load(name)
    if step is not None:
        reduction = find(maximal_subgroups(topology), step)
        topology = lower_symmetry(topology, reduction)
    general_points = [[0.113, 0.231, 0.371], [0.057, 0.402, 0.293]]
    for reduction in maximal_subgroups(topology):
        ops = reduction.operations
        positions, species = [], []
        for kind, x in enumerate(general_points):
            images = ops["rotations"] @ x + ops["offsets"]
            images = (images[:, None] + ops["translations"]).reshape(-1, 3)
            positions.extend(images)
            species.extend([kind + 1] * len(images))
        found = spglib.get_spacegroup(
            (topology.atoms.cell.array, positions, species), symprec=1e-3
        )
        number = int(found.split("(")[1].rstrip(")"))
        assert number == reduction.space_group_number


# --- Useful splits ----------------------------------------------------------


def test_mof5_checkerboard_is_one_step_from_doubled_pcu(load):
    """Nodes of pcu alternate in Fm-3m, as the clusters of MOF-5 do."""
    topology = load("pcu") * 2
    reduction = find(
        maximal_subgroups(topology), "Fm-3m", index=2, kind="k", splits=True
    )
    lowered = lower_symmetry(topology, reduction)

    assert lowered.spacegroup == "Fm-3m"
    assert lowered.n_nodes == 8
    x = lowered.atoms.get_scaled_positions()[lowered.node_indices] * 2
    parity = np.rint(x).astype(int).sum(axis=1) % 2
    types = lowered.node_types[lowered.node_indices]
    assert sorted(types) == [0] * 4 + [1] * 4
    assert (types == (parity + parity[0]) % 2).all()
    # Every edge joins the two kinds, so one linker type still serves all.
    assert lowered.unique_edge_types.tolist() == [[0, 1]]


def test_splitting_steps_come_first(load):
    """Steps that change no type are listed after those that do."""
    reductions = maximal_subgroups(load("pcu") * 2)
    flags = [r.splits for r in reductions]
    assert flags == sorted(flags, reverse=True)
    for r in reductions:
        n_classes = len(set(r.node_types)) + len(set(r.edge_types))
        assert r.splits == (n_classes > 2)


class HandMade(pormake.Topology):
    """A net made of its slots, without a description that could be checked."""

    node_indices = edge_indices = n_slots = None

    def __init__(self, atoms, neighbor_list):
        """Take one node, which comes first, and edges."""
        self.atoms = atoms
        self.neighbor_list = neighbor_list
        self.n_slots = len(atoms)
        self.node_indices = np.array([0])
        self.edge_indices = np.arange(1, len(atoms))


def test_edges_with_the_same_midpoint_are_told_apart():
    """Crossing edges are matched by their ends, not by their midpoint.

    A square lattice with both diagonals: the diagonals cross at their
    midpoints and are equivalent only through operations that Cmmm lacks.
    """
    steps = np.array([[1, 1, 0], [1, -1, 0], [0, 0, 1]], dtype=float)

    def neighbor(index, vector):
        return SimpleNamespace(index=index, distance_vector=vector)

    around_edges = [[neighbor(0, -s / 2), neighbor(0, s / 2)] for s in steps]
    around_node = [
        neighbor(i + 1, sign * s / 2)
        for i, s in enumerate(steps)
        for sign in (1, -1)
    ]
    net = HandMade(
        ase.Atoms(
            "CO3",
            positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 0.5]],
            cell=[1.0, 1.0, 1.2],
            tags=[0, -1, -1, -2],
            pbc=True,
        ),
        [around_node, *around_edges],
    )
    reductions = maximal_subgroups(net)
    assert find(reductions, "Cmmm").edge_types == (-1, -2, -3)
    assert find(reductions, "Pmmm").edge_types == (-1, -1, -2)


# --- Descending a ladder ----------------------------------------------------


@pytest.mark.parametrize(
    "name, order",
    [
        ("pcu", 48),
        ("dia", 192),
        ("tbo", 192),
        ("acs", 24),
        ("vmc", 8),  # monoclinic
        ("nch", 2),  # triclinic
    ],
)
@pytest.mark.parametrize("seed", [0, 1])
def test_ladder_keeps_its_invariants_down_to_p1(load, name, order, seed):
    """Any sequence of steps only refines types and ends in P1.

    ``order`` is the number of tabulated operations per conventional cell.
    """
    choose = random.Random(seed).choice
    top = load(name)
    topology = top
    while reductions := maximal_subgroups(topology):
        reduction = choose(reductions)
        lowered = lower_symmetry(topology, reduction)
        assert order % reduction.index == 0
        order //= reduction.index

        old, new = topology.atoms.get_tags(), lowered.atoms.get_tags()
        assert lowered.spacegroup == reduction.space_group
        for t in np.unique(new):
            members = np.flatnonzero(new == t)
            parents = np.unique(old[members])
            assert len(parents) == 1
            n_parent = np.count_nonzero(old == parents[0])
            # An orbit falls apart into at most ``index`` parts, and orbit
            # sizes divide the order of the group.
            assert len(members) * reduction.index >= n_parent
            assert order % len(members) == 0
        assert (new[lowered.node_indices] >= 0).all()
        assert (new[lowered.edge_indices] < 0).all()
        assert np.unique(np.abs(np.diff(np.unique(new)))).tolist() == [1]
        topology = lowered

    assert order == 1
    assert topology.spacegroup == "P1"
    assert len(set(topology.atoms.get_tags())) == topology.n_slots
    assert (topology.atoms.positions == top.atoms.positions).all()
    assert neighbors(topology) == neighbors(top)
    assert topology.atoms.info["cn"] == top.atoms.info["cn"]


def test_lowering_leaves_the_original_alone(load):
    """The input keeps its types, symbol and symmetry."""
    topology = load("acs")
    tags = topology.atoms.get_tags().copy()
    reductions = maximal_subgroups(topology)
    lower_symmetry(topology, reductions[0])
    to_p1(topology)
    assert (topology.atoms.get_tags() == tags).all()
    assert topology.spacegroup == "P63/mmc"
    assert maximal_subgroups(topology) == reductions


def test_first_steps_are_the_same_in_a_larger_supercell(load):
    """A fourfold cell of pcu allows the same first steps as a twofold one.

    A maximal sublattice at most doubles each axis; longer repeats follow in
    later steps. The 64 translations per cell must not confuse the symbols.
    """
    twofold, fourfold = (
        Counter(
            (r.space_group, r.index, r.kind, r.n_conjugates)
            for r in maximal_subgroups(load("pcu") * m)
        )
        for m in (2, 4)
    )
    assert fourfold == twofold


def test_unequal_repeats_need_no_table_of_all_wave_vectors(load):
    """A cell with 60 translations has 60 characters, not 60**3."""
    topology = load("pcu") * (3, 4, 5)
    tracemalloc.start()
    try:
        reductions = maximal_subgroups(topology)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 20e6
    # A repeat is divided by 2, 3 or 5. Only the first leaves a choice.
    found = Counter((r.index, r.n_conjugates) for r in reductions)
    assert found == {(2, 1): 7 + 8, (3, 3): 1, (5, 5): 1}


def test_types_keep_the_order_of_their_parents(load):
    """Parts of node type 0 are numbered before parts of type 1.

    In the supercell slots of both types alternate, so numbering by slot
    alone would interleave them.
    """
    topology = load("tbo") * (1, 1, 2)
    lowered = to_p1(topology)
    nodes, edges = topology.node_indices, topology.edge_indices
    parents = topology.node_types[nodes]
    assert (np.diff(parents) < 0).any()
    assert (np.diff(parents[np.argsort(lowered.node_types[nodes])]) >= 0).all()
    assert sorted(lowered.node_types[nodes]) == list(range(len(nodes)))
    assert sorted(-lowered.node_types[edges]) == list(range(1, len(edges) + 1))


def test_to_p1_makes_every_slot_its_own_type(load):
    """P1 has one type per node, one class per edge, and no subgroup."""
    topology = load("dia") * (1, 1, 2)
    lowered = to_p1(topology)
    assert lowered.spacegroup == "P1"
    assert lowered.n_node_types == lowered.n_nodes == 16
    assert len(set(lowered.node_types[lowered.edge_indices])) == 32
    assert neighbors(lowered) == neighbors(topology)
    assert maximal_subgroups(lowered) == []


# --- The symmetry group travels with the net --------------------------------

P432_SUBGROUPS = {("P23", 2, 1), ("P422", 3, 3), ("R32", 4, 4)}


@pytest.fixture
def chiral_pcu(load):
    """Return pcu in P432, which has the same types as in Pm-3m."""
    topology = load("pcu")
    step = find(maximal_subgroups(topology), "P432")
    assert not step.splits
    return lower_symmetry(topology, step)


@pytest.mark.parametrize(
    "transfer",
    [
        lambda t: t,
        lambda t: t.copy(),
        lambda t: pickle.loads(pickle.dumps(t)),
        lambda t: t * 1,
    ],
    ids=["same", "copy", "pickle", "multiply"],
)
def test_symmetry_group_survives(chiral_pcu, transfer):
    """The group is kept even where the types do not reveal it."""
    found = {
        (r.space_group, r.index, r.n_conjugates)
        for r in maximal_subgroups(transfer(chiral_pcu))
    }
    assert found == P432_SUBGROUPS


def test_supercell_of_a_lowered_net_keeps_the_lowered_group(chiral_pcu):
    """Repeating the cell adds translations but no mirror planes."""
    reductions = maximal_subgroups(chiral_pcu * 2)
    assert {
        (r.space_group, r.index, r.n_conjugates)
        for r in reductions
        if r.kind == "t"
    } == P432_SUBGROUPS
    # International Tables, P432, doubled cell: F432 twice and I432 twice.
    assert Counter(r.space_group for r in reductions if r.kind == "k") == {
        "F432": 2,
        "I432": 2,
    }


def test_supercell_symmetry_equals_the_symmetry_found_from_scratch(load):
    """Extending a stored group and analysing the typed net agree."""
    topology = load("pcu")
    step = find(maximal_subgroups(topology), "P4/mmm")
    supercell = lower_symmetry(topology, step) * (2, 1, 1)
    extended = maximal_subgroups(supercell)
    del supercell.atoms.info["symmetry_operations"]
    assert maximal_subgroups(supercell) == extended


def test_symmetry_is_found_again_after_types_were_edited(load):
    """A stored group that no longer fits the types is not used."""
    topology = load("pcu") * 2
    step = find(maximal_subgroups(topology), "Fm-3m", splits=True)
    lowered = lower_symmetry(topology, step)
    tags = lowered.atoms.get_tags()
    tags[lowered.node_indices] = [0, 1, 1, 1, 1, 1, 1, 1]
    lowered.atoms.set_tags(tags)
    lowered.calculate_properties()
    symbols = {r.space_group for r in maximal_subgroups(lowered)}
    # One marked node per doubled cell: Pm-3m again, without translations.
    assert symbols == {"P-43m", "P432", "Pm-3", "P4/mmm", "R-3m"}


def test_reduction_of_another_net_is_rejected(load):
    """Applying a reduction to the wrong net fails instead of mixing types."""
    topology = load("tbo")
    reduction = maximal_subgroups(topology)[0]
    with pytest.raises(ValueError, match="belongs to a net with"):
        lower_symmetry(load("pcu"), reduction)
    with pytest.raises(ValueError, match="merges slots"):
        lower_symmetry(to_p1(topology), reduction)


def test_reduction_of_an_earlier_state_is_rejected(load, chiral_pcu):
    """A step may contain only operations that the net still has.

    The types do not tell: pcu has the same ones in Pm-3m and in P432.
    """
    mirrors = find(maximal_subgroups(load("pcu")), "P-43m")
    with pytest.raises(ValueError, match="P-43m is not a subgroup of P432"):
        lower_symmetry(chiral_pcu, mirrors)

    # Any other maximal subgroup has operations that this one lacks, be it
    # mirror planes, translations, or just the same ones at another place.
    doubled = load("pcu") * 2
    steps = maximal_subgroups(doubled)
    first = find(steps, "Fm-3m", splits=False)
    lowered = lower_symmetry(doubled, first)
    for step in steps:
        if step is not first:
            with pytest.raises(ValueError, match="is not a subgroup of Fm-3m"):
                lower_symmetry(lowered, step)


@pytest.mark.parametrize("net", ["pcu", "dia", "nbo"])
def test_images_under_a_subgroup_are_those_under_the_group(database, net):
    """They are looked up, which is faster than finding them again."""
    net = NetSlots(database.get_topology(net) * (1, 1, 2))
    group = NetGroup(net.symmetry(), net)
    for _, members, _ in subgroups_of(group):
        expected = NetGroup(group.subset(members), net)
        found = group.subgroup(members)
        np.testing.assert_array_equal(
            found.slot_permutations, expected.slot_permutations
        )
        np.testing.assert_array_equal(found.product, expected.product)
