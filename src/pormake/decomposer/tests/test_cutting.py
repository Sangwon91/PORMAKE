"""Where a framework is cut, on graphs that are drawn by hand.

Real frameworks are drawn as chains: a cluster, a ligand, and the next copy of
the cluster. Names of atoms make the expected cuts readable.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.data import atomic_numbers

from pormake.decomposer.crystal import Crystal
from pormake.decomposer.cutting import _Cutting, find_cuts
from pormake.decomposer.errors import DecompositionError
from pormake.decomposer.graph import BondGraph
from pormake.decomposer.ligands import Framework
from pormake.decomposer.units import block_of, shape_of, take_apart


class Sketch:
    """A framework written down as bonds between named atoms.

    ``"Zn1 O1, O1 C1"`` is a list of bonds. ``"C4 Zn1+a"`` leads to the copy of
    Zn1 in the next cell along a.
    """

    def __init__(self, text):
        self.names, ends, images = [], [], []
        for bond in text.replace("\n", " ").split(","):
            one, two = bond.split()
            two, _, axis = two.partition("+")
            for name in (one, two):
                if name not in self.names:
                    self.names.append(name)
            ends.append((self.names.index(one), self.names.index(two)))
            images.append([int(a == axis) for a in "abc"])
        self.graph = BondGraph(len(self.names), ends, images)
        self.numbers = [
            atomic_numbers[name.rstrip("0123456789'")] for name in self.names
        ]

    def cut(self, convention="blocks"):
        """Return the pairs of names whose bonds are cut, and the warnings."""
        cuts = find_cuts(self.graph, self.numbers, convention)
        pairs = {
            tuple(sorted(self.names[i] for i in self.graph.bonds[b][:2]))
            for b in cuts.bonds
        }
        return pairs, cuts.warnings


def benzene(*names):
    """Return the bonds of a six-membered ring."""
    return ", ".join(
        f"{a} {b}" for a, b in zip(names, names[1:] + names[:1], strict=True)
    )


RING = benzene("C2", "C3", "C4", "C5", "C6", "C7")


@pytest.mark.parametrize("opposite", ["O2", "N2", "C4"])
def test_bridges_across_a_ring_need_two_heteroatoms(opposite):
    """Dioxin and oxazine have two bridges. Pyran has only one."""
    ring = Sketch(benzene("O1", "C2", "C3", opposite, "C5", "C6"))
    (piece,) = ring.graph.whole
    framework = _Cutting(ring.graph, ring.numbers, piece)
    assert len(framework._linking_rings()) == int(opposite != "C4")


# Two metal atoms with a carboxylate between them, and one behind the ring.
DICARBOXYLATE = f"""Zn1 Zn2, Zn1 O1, Zn2 O2, O1 C1, O2 C1, C1 C2, {RING},
    C5 C8, C8 O3, C8 O4, O3 Zn1+a, O4 Zn2+a"""


def test_a_carboxylate_stays_with_the_metal_atoms():
    pairs, warnings = Sketch(DICARBOXYLATE).cut()

    assert pairs == {("C1", "C2"), ("C5", "C8")}
    assert warnings == ()


# A chain of benzene rings with a chelated metal atom next to each.
CHELATE = f"""{RING}, C2 N1, C3 N2, N1 Zn1, N2 Zn1, C4 C8, C6 C8+a, C8 C9,
    C8 C9+b"""


def test_a_metal_atom_that_holds_nothing_belongs_to_the_ligand():
    pairs, warnings = Sketch(CHELATE).cut()
    without, _ = Sketch(CHELATE.replace("N1 Zn1, N2 Zn1, ", "")).cut()

    assert pairs == without
    assert pairs == {("C4", "C8"), ("C6", "C8"), ("C8", "C9")}
    assert warnings == ()


def test_units_that_are_fused_are_cut_through_the_rings_between_them():
    """Benzene rings joined by dioxin rings, as in a hexagonal layer."""
    ring = benzene("C1", "C2", "C3", "C4", "C5", "C6")
    other = benzene("C11", "C12", "C13", "C14", "C15", "C16")
    bridges = []
    for k, cell in enumerate(["", "+a", "+b"]):
        n = 2 * k + 1
        linker = [f"C{k + 2}{m}" for m in range(6)]
        bridges += [
            benzene(*linker),
            f"C{n} O{k}1, C{n + 1} O{k}2, O{k}1 {linker[0]}, O{k}2 {linker[1]}",
            f"{linker[3]} O{k}3, {linker[4]} O{k}4",
            f"O{k}3 C1{n}{cell}, O{k}4 C1{n + 1}{cell}",
        ]
    layer = Sketch(f"{ring}, {other}, {', '.join(bridges)}")
    pairs, warnings = layer.cut()

    assert len(pairs) == 12
    # The oxygen atoms go with the unit that is no branch point.
    nodes = {f"C{n}" for n in (*range(1, 7), *range(11, 17))}
    assert all(set(pair) & nodes for pair in pairs)
    (warning,) = warnings
    assert "opened at their C-O bonds" in warning

    # Each pair of C-O bonds leads to one neighbour. The images of the
    # same ring in the a and b directions are different neighbours.
    bonds = layer.graph.bonds
    crystal = Crystal(
        "dioxin",
        Atoms(numbers=layer.numbers, cell=np.eye(3)),
        np.array([(i, j) for i, j, _ in bonds]),
        np.array([image for _, _, image in bonds]),
    )
    [part] = take_apart(
        crystal, find_cuts(layer.graph, layer.numbers, "blocks")
    )
    blocks = [block_of("ring", shape_of(crystal, f)) for f in part.fragments]
    assert sorted(b.n_connection_points for b in blocks) == [2, 2, 2, 3, 3]
    assert all(len(g) == 2 for b in blocks for g in b.holders)


def test_a_whole_ligand_is_cut_from_the_metal_atoms():
    pairs, _ = Sketch(DICARBOXYLATE).cut("ligand")

    assert pairs == {
        ("O1", "Zn1"),
        ("O2", "Zn2"),
        ("O3", "Zn1"),
        ("O4", "Zn2"),
    }


def test_side_chains_and_terminal_ligands_are_not_cut():
    """A nitro group, and a benzoate that holds one cluster only."""
    sketch = Sketch(
        DICARBOXYLATE
        + ", C3 N1, N1 O5, N1 O6, Zn1 O7, Zn2 O8, O7 C9, O8 C9, C9 C10, "
        + benzene("C10", "C11", "C12", "C13", "C14", "C15")
    )

    assert sketch.cut()[0] == {("C1", "C2"), ("C5", "C8")}


def test_pyridine_stays_with_the_metal_atom():
    """Isonicotinate is cut once, next to its carboxylate."""
    ring = benzene("N1", "C2", "C3", "C4", "C5", "C6")
    sketch = Sketch(
        f"Zn1 Zn2, Zn1 N1, {ring}, C4 C1, C1 O1, C1 O2, O1 Zn1+a, O2 Zn2+a"
    )

    assert sketch.cut()[0] == {("C1", "C4")}


def test_bipyridine_has_one_cut_between_its_rings():
    rings = (
        benzene("N1", "C1", "C2", "C3", "C4", "C5")
        + ", "
        + benzene("N2", "C6", "C7", "C8", "C9", "C10")
    )
    sketch = Sketch(f"Zn1 N1, {rings}, C3 C8, N2 Zn1+a")

    assert sketch.cut()[0] == {("C3", "C8")}
    assert sketch.cut("single-node")[0] == {("N1", "Zn1"), ("N2", "Zn1")}


def test_a_pillar_without_a_bond_to_cut_is_separated_at_the_metal():
    """The cage of DABCO between paddle wheels."""
    cage = "N1 C10, N1 C11, N1 C12, C10 C13, C11 C14, C12 C15"
    cage += ", C13 N2, C14 N2, C15 N2"
    pillar = f"Zn1 N1, {cage}, N2 Zn2+c"
    paddle_wheel = ", ".join(
        f"Zn1 O{k}, Zn2 O{k}', O{k} C{k}, O{k}' C{k}, C{k} H{k}"
        for k in range(1, 5)
    )

    pairs, warnings = Sketch(f"{pillar}, {paddle_wheel}").cut()

    assert pairs == {("N1", "Zn1"), ("N2", "Zn2")}
    assert warnings == ()


def imidazolate(k, start, stop):
    """Return a five-membered ring that joins two metal atoms."""
    names = [f"N{k}", f"C{k}0", f"N{k}'", f"C{k}1", f"C{k}2"]
    return f"{start} N{k}, {benzene(*names)}, N{k}' {stop}"


def test_imidazolates_are_linkers_and_not_part_of_clusters():
    bonds = [imidazolate(k + 1, "Zn1", f"Zn1+{a}") for k, a in enumerate("abc")]

    pairs, warnings = Sketch(", ".join(bonds)).cut()

    assert pairs == {(f"N{k}", "Zn1") for k in "123"} | {
        (f"N{k}'", "Zn1") for k in "123"
    }
    assert warnings == ()


def test_triazolates_that_pair_up_metal_atoms_belong_to_the_pair():
    """Two N-N bridges close a ring of six; the third N holds the next pair."""

    def triazolate(k):
        ring = benzene(f"N{k}1", f"N{k}2", f"C{k}1", f"N{k}4", f"C{k}2")
        return f"Zn1 N{k}1, Zn2 N{k}2, {ring}"

    sketch = Sketch(f"{triazolate(1)}, {triazolate(2)}, N14 Zn1+a, N24 Zn2+a")

    pairs, warnings = sketch.cut()

    assert pairs == {("N14", "Zn1"), ("N24", "Zn2")}
    assert "more bonds" in warnings[0]


SALICYLATES = f"""Zn1 O1, Zn1 O2, O1 C1, O5 C1, C1 C2, {RING}, C3 O2,
    C5 C8, C8 O3, C8 O6, C6 O4, O3 Zn1+a, O4 Zn1+a"""


def test_triazolates_fused_to_one_ring_hold_a_cluster_each():
    """Three metal atoms at each end, and nothing else between them."""
    rings = ", ".join(
        [
            benzene("C1", "C2", "C3", "C4", "C5", "C6"),
            "C1 N1, N1 N2, N2 N3, N3 C2, C4 N4, N4 N5, N5 N6, N6 C5",
        ]
    )
    held = "N1 Zn1, N2 Zn2, N3 Zn3, N4 Zn1+a, N5 Zn2+a, N6 Zn3+a"
    sketch = Sketch(f"{rings}, {held}")

    pairs, warnings = sketch.cut()

    assert len(pairs) == 6
    assert all(b.startswith("Zn") for _, b in pairs)
    assert warnings == ()
    ties = find_cuts(sketch.graph, sketch.numbers).ties
    assert {
        (sketch.names[i], sketch.names[j], image) for i, j, image in ties
    } == {
        ("Zn1", "Zn2", (0, 0, 0)),
        ("Zn1", "Zn3", (0, 0, 0)),
        ("Zn2", "Zn3", (0, 0, 0)),
    }


def test_a_ring_shared_by_two_clusters_is_cut_out():
    """The linker of MOF-74 leaves its carboxylates and oxides behind."""
    assert Sketch(SALICYLATES).cut()[0] == {
        ("C1", "C2"),
        ("C3", "O2"),
        ("C5", "C8"),
        ("C6", "O4"),
    }


def test_a_longer_linker_leaves_its_chelate_rings_with_the_metal():
    """In dobpdc, each of the two rings belongs to one cluster."""
    first = benzene("C2", "C3", "C4", "C5", "C6", "C7")
    second = benzene("C12", "C13", "C14", "C15", "C16", "C17")
    sketch = Sketch(
        f"Zn1 O1, Zn1 O2, O1 C1, C1 C2, {first}, C3 O2, C5 C15, {second}, "
        "C12 C11, C11 O11, C13 O12, O11 Zn1+a, O12 Zn1+a"
    )

    assert sketch.cut()[0] == {("C15", "C5")}


def test_a_porphyrin_is_cut_in_the_same_way_with_and_without_metal():
    """The metal atom belongs to the ligand like any other atom of it."""
    names, bonds = [], []
    for k in range(4):
        pyrrole = [f"N{k}", f"C{k}1", f"C{k}2", f"C{k}3", f"C{k}4"]
        names.append(pyrrole)
        bonds += [benzene(*pyrrole), f"Zn1 N{k}"]
    for k in range(4):
        bonds.append(f"C{k}4 C{k}5, C{k}5 C{(k + 1) % 4}1")
    arm = benzene("C60", "C61", "C62", "C63", "C64", "C65")
    other = benzene("C70", "C71", "C72", "C73", "C74", "C75")
    bonds.append(f"C05 C60, {arm}, C63 C66, C66 O1, C66 O2")
    bonds.append(f"C25 C70, {other}, C73 C76, C76 O3, C76 O4")
    bonds.append("O1 Cu1, O2 Cu2, Cu1 Cu2, O3 Cu1+a, O4 Cu2+a")

    pairs, _ = Sketch(", ".join(bonds)).cut()
    without = [bond for bond in bonds if not bond.startswith("Zn1")]

    assert pairs == {("C63", "C66"), ("C73", "C76")}
    assert Sketch(", ".join(without)).cut()[0] == pairs


ROD = f"""Al1 O9, O9 Al1+c, Al1 O1, O1 C1, C1 O2, O2 Al1+c, C1 C2, {RING},
    C5 C8, C8 O3, C8 O4, O3 Al1+a"""


def test_a_rod_stays_whole_unless_names_of_nets_need_its_atoms():
    sketch = Sketch(ROD)

    assert sketch.cut()[0] == {("C1", "C2"), ("C5", "C8")}
    assert ("Al1", "O9") in sketch.cut("ligand")[0]
    assert ("Al1", "O9") in sketch.cut("all-node")[0]


def test_formates_in_three_directions_are_linkers():
    bonds = [
        f"Mg1 O{k}, O{k} C{k}, C{k} H{k}, C{k} O{k}', O{k}' Mg1+{a}"
        for k, a in enumerate("abc")
    ]

    pairs, _ = Sketch(", ".join(bonds)).cut()

    assert len(pairs) == 6
    assert all(second == "Mg1" or first == "Mg1" for first, second in pairs)


OXIDE = "Mg1 O1, O1 Mg1+a, O1 Mg1+b, O1 Mg1+c"


def test_metal_atoms_that_are_joined_in_all_directions_are_units():
    pairs, (warning,) = Sketch(OXIDE).cut()

    assert pairs == {("Mg1", "O1")}
    assert "joined through single atoms" in warning
    assert Sketch(OXIDE).cut("ligand") == (pairs, ())


def test_ligands_of_metal_atoms_that_are_joined_stay_whole():
    ligand = f"Mg1 O2, O2 C2, {RING}, C5 O3, O3 Mg1+a"

    pairs, _ = Sketch(f"{OXIDE}, {ligand}").cut()

    assert pairs == {("Mg1", "O1"), ("Mg1", "O2"), ("Mg1", "O3")}


SILICA = "Si1 O1, O1 Si2, Si1 O2, O2 Si2+a, Si1 O3, O3 Si2+b, Si1 O4, O4 Si2+c"


@pytest.mark.parametrize("convention", ["blocks", "single-node", "ligand"])
def test_a_framework_that_needs_no_metal_atoms_is_cut_with_cations(convention):
    # The sodium atom takes its two oxygen atoms and holds nothing together.
    pairs, warnings = Sketch(f"{SILICA}, Na1 O1, Na1 O2+a").cut(convention)

    silica, _ = Sketch(SILICA).cut()
    assert pairs == silica
    assert not warnings


def test_a_row_of_units_that_comes_back_hangs_on_its_node():
    row = "Mg1 O2, O2 Zn1, Zn1 O3, O3 Zn2, Zn2 O4, O4 Mg1"

    pairs, _ = Sketch(f"{OXIDE}, {row}").cut()

    assert pairs == {("Mg1", "O1")}


def test_a_covalent_framework_is_cut_at_its_branch_points():
    """Benzene rings joined by azine bridges, as in a hexagonal layer."""
    ring = benzene("C1", "C2", "C3", "C4", "C5", "C6")
    other = benzene("C11", "C12", "C13", "C14", "C15", "C16")
    bridges = [
        f"C{a} C2{k}, C2{k} N{k}, N{k} N{k}', N{k}' C3{k}, C3{k} C1{a}{cell}"
        for k, (a, cell) in enumerate([(1, ""), (3, "+a"), (5, "+b")])
    ]
    sketch = Sketch(f"{ring}, {other}, {', '.join(bridges)}")

    pairs, _ = sketch.cut()

    assert pairs == {
        tuple(sorted(pair))
        for k, a in enumerate("135")
        for pair in ((f"C{a}", f"C2{k}"), (f"C1{a}", f"C3{k}"))
    }
    with pytest.raises(DecompositionError, match="refers to metal atoms"):
        sketch.cut("ligand")


def test_branch_points_of_one_molecule_are_a_single_node():
    """Two rings with a bond between them and two bridges each, as in a COF."""
    ring = benzene("C1", "C2", "C3", "C4", "C5", "C6")
    other = benzene("C11", "C12", "C13", "C14", "C15", "C16")
    bridges = [
        f"C{a} C2{k}, C2{k} N{k}, N{k} N{k}', N{k}' C3{k}, C3{k} C1{b}+{cell}"
        for k, (a, b, cell) in enumerate([(3, 3, "a"), (5, 5, "b")])
    ]
    sketch = Sketch(f"{ring}, {other}, C1 C11, {', '.join(bridges)}")

    split, _ = sketch.cut("blocks")
    whole, _ = sketch.cut("single-node")

    assert split - whole == {("C1", "C11")}
    assert whole < split


def test_the_order_of_atoms_and_bonds_does_not_matter():
    sketch = Sketch(SALICYLATES)
    expected = {
        frozenset(sketch.graph.bonds[b][:2])
        for b in find_cuts(sketch.graph, sketch.numbers).bonds
    }
    rng = np.random.default_rng(1)
    for _ in range(5):
        order = rng.permutation(len(sketch.names))
        where = np.argsort(order)
        bonds = [
            sketch.graph.bonds[k]
            for k in rng.permutation(len(sketch.graph.bonds))
        ]
        graph = BondGraph(
            len(order),
            [(where[i], where[j]) for i, j, _ in bonds],
            [image for *_, image in bonds],
        )
        cuts = find_cuts(graph, [sketch.numbers[i] for i in order])
        assert {
            frozenset(int(order[i]) for i in graph.bonds[b][:2])
            for b in cuts.bonds
        } == expected


def test_a_seven_membered_chelate_includes_both_metal_bonds():
    """The five bonds of a diamine close a seven-membered ring with zinc."""
    sketch = Sketch(
        "Zn1 N1, N1 C1, C1 C2, C2 C3, C3 C4, C4 N2, N2 Zn1, Zn1 Zn2"
    )
    (piece,) = sketch.graph.pieces()
    framework = Framework(sketch.graph, sketch.numbers, piece)
    (ligand,) = framework.fragments(set())
    (walk,) = framework.chelates(ligand)
    names = {sketch.names[i] for i, _ in walk}
    assert names == {"N1", "C1", "C2", "C3", "C4", "N2"}
