"""Public functions say what is wrong with an object that they cannot use.

A name instead of the block or net that has it, or a framework whose atoms were removed
without their bonds, used to end in an error of Python or NumPy from somewhere inside the
package.
"""

import copy
import inspect
import itertools
from functools import partial
from pathlib import Path

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.nets.rcsr import RcsrError


@pytest.fixture(scope="module")
def parts():
    """Return a net, a node, a linker and a framework made of them."""
    database = pm.Database()
    net, node, linker = (
        database.get_topo("pcu"),
        database.get_bb("N16"),
        database.get_bb("E14"),
    )
    built = pm.Builder().build_by_type(net, {0: node}, {(0, 0): linker})
    return net, node, linker, built


#: What to pass besides the framework, for every function that takes one.
OF_FRAMEWORKS = {
    "decompose": (),
    "draw_blocks": ({"N16": 1},),
    "find_doubts": (),
    "interpenetrate": (2,),
    "make_supercell": (2,),
    "max_interpenetration": (),
    "remove_blocks": (0,),
    "stack_layers": ("eclipsed",),
}


def test_every_function_that_takes_a_framework_is_listed():
    """A new one has to refuse what is no framework as well."""
    taking = {
        name
        for name in pm.__all__
        if inspect.isfunction(function := getattr(pm, name))
        and next(iter(inspect.signature(function).parameters), "")
        in ("framework", "source")
    }
    assert taking == OF_FRAMEWORKS.keys()


@pytest.mark.parametrize("name", sorted(OF_FRAMEWORKS.keys() - {"decompose"}))
@pytest.mark.parametrize("given", ["pcu", None])
def test_a_name_is_no_framework(name, given):
    """The name of a net is what someone may take for its framework."""
    with pytest.raises(TypeError, match="pass a Framework, as Builder"):
        getattr(pm, name)(given, *OF_FRAMEWORKS[name])


def _without_an_atom(framework):
    """Remove an atom and forget its bonds."""
    del framework.atoms[len(framework.atoms) - 1]


def _with_a_lost_atom(framework):
    """Take over what a failed relaxation left."""
    framework.atoms.positions[3] = np.nan


def _without_a_cell(framework):
    """Lose the cell, as some file formats do."""
    framework.atoms.set_cell(np.zeros((3, 3)))


@pytest.mark.parametrize("name", OF_FRAMEWORKS)
@pytest.mark.parametrize(
    ("spoil", "message"),
    [
        (_without_an_atom, "After removing atoms"),
        (_with_a_lost_atom, "atom 3 has no position"),
        (_without_a_cell, "cell has no volume"),
    ],
)
def test_a_spoilt_framework_is_refused(parts, name, spoil, message):
    """Every message says which atom or bond it is."""
    spoilt = copy.deepcopy(parts[-1])
    spoil(spoilt)
    with pytest.raises(ValueError, match=message):
        getattr(pm, name)(spoilt, *OF_FRAMEWORKS[name])


@pytest.mark.parametrize("builder", [pm.Builder, pm.PeriodicBuilder])
def test_the_name_of_a_block_or_net_is_neither(parts, builder):
    """Names go to the database, which returns the block or net."""
    net, node, linker, _ = parts
    build = builder().build_by_type
    for arguments in [
        (net, {0: "N16"}, {(0, 0): linker}),
        (net, {0: node}, {(0, 0): "E14"}),
        (net, ["N16"], None),
    ]:
        with pytest.raises(TypeError, match=r"pass a building block, .*get_bb"):
            build(*arguments)
    with pytest.raises(TypeError, match=r"pass a Topology, .*get_topo"):
        build("pcu", {0: node})
    with pytest.raises(TypeError, match="pass a building block"):
        builder().build(net, ["N16", "E14", "E14", "E14"])
    with pytest.raises(TypeError, match="pass a Topology"):
        builder().build("pcu", [node, linker, linker, linker])


def test_names_cannot_be_compared_with_nets_or_units(parts):
    """An empty list of answers would mean that no block fits."""
    _, node, _, built = parts
    for arguments in [("N16",), (["N16"],), (node, "E14")]:
        with pytest.raises(TypeError, match="pass a building block"):
            pm.rank_nets(*arguments)
    taken_apart = pm.decompose(built)
    unit = taken_apart.units[0].name
    with pytest.raises(TypeError, match="pass a building block"):
        taken_apart.rank_blocks(unit, ["N16"])
    with pytest.raises(TypeError, match="pass a building block"):
        taken_apart.replace({unit: "N16"})


def test_a_name_is_no_net(parts):
    """Functions that only look at a net need the net itself."""
    for function, arguments in [
        (pm.find_strands, ()),
        (pm.draw_linkers, ({(0, 0): 1},)),
        (pm.draw_nodes, ([], {0: 1})),
    ]:
        with pytest.raises(TypeError, match="pass a Topology"):
            function("pcu", *arguments)


def test_values_without_a_meaning_are_refused(parts, tmp_path):
    """Each of these used to give a result, or an error from inside NumPy."""
    net, node, linker, built = parts
    build = pm.Builder().build_by_type
    blocks = {0: node}, {(0, 0): linker}
    rod = pm.load_periodic_block("Zn2-bdc2")
    locate = pm.Locator().locate_with_permutation
    slot = net.local_structure(0)
    bundled = Path(pm.__file__).parent / "database" / "bbs"
    atoms = node.atoms
    for error, message, function in [
        (TypeError, "mirror=True or", lambda: build(net, *blocks, mirror="x")),
        (
            TypeError,
            "by slot number",
            lambda: build(net, *blocks, permutations={"0": [0, 1]}),
        ),
        (
            ValueError,
            "scale must be",
            lambda: net.write_cif(tmp_path / "pcu", scale=np.nan),
        ),
        (TypeError, "the name of a net", lambda: pm.Database().get_topo(net)),
        (ValueError, "orthogonal", lambda: node.transformed(2 * np.eye(3))),
        (ValueError, "orthogonal", lambda: rod.transformed(2 * np.eye(3))),
        (TypeError, "a rod or a sheet", lambda: rod.coincides_with(node)),
        (ValueError, "each of the numbers", lambda: locate(slot, node, 0)),
        (TypeError, "locator must", lambda: pm.Builder(locator="fast")),
        (TypeError, "locator must", lambda: pm.Builder(locator=pm.Locator)),
        (TypeError, "scaler must be a Scaler", lambda: pm.Builder(scaler=42)),
        (
            TypeError,
            "pass a function of the positions",
            lambda: pm.Topology.from_net(net.net, "unit"),
        ),
        (
            TypeError,
            "pass a function of the positions",
            lambda: pm.BuildingBlock(bundled / "N16.xyz", "unit"),
        ),
        (
            ValueError,
            "pairs of atom indices",
            lambda: pm.BuildingBlock.from_atoms(atoms, "node", [(0, 1, 2)]),
        ),
        (
            ValueError,
            "three whole numbers",
            lambda: setattr(copy.copy(built), "bond_images", [0, 1, 2]),
        ),
    ]:
        with pytest.raises(error, match=message):
            function()
    assert not [*tmp_path.iterdir()]


def test_numbers_that_name_nothing_are_refused(parts):
    """A slot or a type that the net lacks was passed over, and nobody was told.

    The block that was to stay in its place could be drawn, and no strand for rods was
    found. An atom without a position went on into the structure.
    """
    net, node, linker, built = parts
    blocks = [node, linker, linker, linker]
    apart = pm.utils.covalent_neighbor_list
    for message, function in [
        (
            "slots 0 to 3",
            lambda: pm.draw_linkers(net, {(0, 0): 1}, without=[4]),
        ),
        ("slots 0 to 3", lambda: pm.draw_nodes(net, blocks, {}, without=[-1])),
        ("slots 0 to", lambda: pm.draw_blocks(built, {}, without=[999])),
        ("whole numbers", lambda: pm.draw_blocks(built, {}, without=["E14"])),
        ("nodes of the types", lambda: pm.find_strands(net, [0, 7])),
        ("finite numbers", lambda: node.copy().set_centroid([0, 0, np.nan])),
        ("finite numbers", lambda: node.copy().set_centroid([0, 0])),
        ("positive number", lambda: apart(built.atoms, scale=-1)),
        ("positive number", lambda: apart(built.atoms, scale=np.nan)),
    ]:
        with pytest.raises(ValueError, match=message):
            function()


def test_rods_with_other_atoms_do_not_coincide():
    """Their atoms cannot be compared one by one."""
    one, other = map(pm.load_periodic_block, ("Zn2-bdc2", "Al-MIL-53"))
    assert one.coincides_with(one)
    assert not one.coincides_with(other)


def _calls(parts):
    """Return arguments with which every public function works."""
    net, node, linker, built = parts
    chain = ase.Atoms(
        "XC2X", [(0, 0, -1.3), (0, 0, -0.6), (0, 0, 0.6), (0, 0, 1.3)]
    )
    sheet = ase.Atoms(
        "CX", [(0, 0, 0), (0, 0, 1)], cell=[4, 4, 20], pbc=(1, 1, 0)
    )
    blocks = [node, linker, linker, linker]
    by_type = (net, {0: node}, {(0, 0): linker})
    slot = net.local_structure(0)
    locator = pm.Locator()
    apart = pm.decompose(built)
    return {
        "Builder.build": (pm.Builder().build, (net, blocks)),
        "Builder.build_by_type": (pm.Builder().build_by_type, by_type),
        "Builder.make_bbs_by_type": (pm.Builder().make_bbs_by_type, by_type),
        "BuildingBlock": (pm.BuildingBlock, ("N16.xyz",)),
        "BuildingBlock.from_atoms": (
            pm.BuildingBlock.from_atoms,
            (chain, "ethyne", [(0, 1), (1, 2), (2, 3)]),
        ),
        "Database": (pm.Database, ()),
        "Database.find_topologies": (pm.Database().find_topologies, ([6],)),
        "Database.get_bb": (pm.Database().get_bb, ("N16",)),
        "Database.get_topo": (pm.Database().get_topo, ("pcu",)),
        "Decomposition.build": (apart.build, (0,)),
        "Decomposition.rank_blocks": (
            apart.rank_blocks,
            (apart.units[-1].name, [linker]),
        ),
        "Decomposition.replace": (apart.replace, ({},)),
        "Framework": (
            pm.Framework,
            (built.atoms, built.bonds, built.bond_types, {}),
        ),
        "Library": (pm.Library, ("folder",)),
        "Locator.calculate_rmsd": (locator.calculate_rmsd, (slot, node)),
        "Locator.calculate_rmsds": (locator.calculate_rmsds, (slot, [node])),
        "Locator.locate": (locator.locate, (slot, node)),
        "Locator.locate_with_permutation": (
            locator.locate_with_permutation,
            (slot, node, [*range(6)]),
        ),
        "PeriodicBlock": (pm.PeriodicBlock, ("rod.xyz",)),
        "PeriodicBlock.from_atoms": (
            pm.PeriodicBlock.from_atoms,
            (sheet, "sheet"),
        ),
        "PeriodicBuilder.build": (pm.PeriodicBuilder().build, (net, blocks)),
        "PeriodicBuilder.build_by_type": (
            pm.PeriodicBuilder().build_by_type,
            by_type,
        ),
        "Topology": (pm.Topology, ("pcu.cgd",)),
        "Topology.describe": (net.describe, ()),
        "Topology.from_net": (pm.Topology.from_net, (net.net,)),
        "cap_ends": (pm.cap_ends, (linker,)),
        "cut_blocks": (pm.cut_blocks, (built.atoms, [])),
        "decompose": (pm.decompose, (built,)),
        "draw_blocks": (pm.draw_blocks, (built, {"N16": 0})),
        "draw_linkers": (pm.draw_linkers, (net, {(0, 0): 1})),
        "draw_nodes": (pm.draw_nodes, (net, blocks, {0: 0})),
        "find_doubts": (pm.find_doubts, (built,)),
        "find_periodic_blocks": (pm.find_periodic_blocks, ()),
        "find_strands": (pm.find_strands, (net,)),
        "interpenetrate": (pm.interpenetrate, (built, 2)),
        "load_periodic_block": (pm.load_periodic_block, ("Zn2-bdc2",)),
        "lower_symmetry": (
            pm.lower_symmetry,
            (net, pm.maximal_subgroups(net)[0]),
        ),
        "make_supercell": (pm.make_supercell, (built, 2)),
        "max_interpenetration": (pm.max_interpenetration, (built,)),
        "maximal_subgroups": (pm.maximal_subgroups, (net,)),
        # Only small nets, because 7 is a proper number of nets to build.
        "rank_nets": (partial(pm.rank_nets, max_slots=10), (node, linker)),
        "read_cgd_nets": (pm.read_cgd_nets, ("pcu.cgd",)),
        "remove_blocks": (pm.remove_blocks, (built, [1])),
        "remove_linkers": (pm.remove_linkers, (net, blocks, [1])),
        "remove_nodes": (pm.remove_nodes, (net, blocks, [0])),
        "single_atom": (pm.single_atom, ("Cu", "square")),
        "stack": (pm.stack, (1,)),
        "stack_layers": (pm.stack_layers, (built, "eclipsed")),
        "to_p1": (pm.to_p1, (net,)),
        "utils.covalent_neighbor_list": (
            pm.utils.covalent_neighbor_list,
            (linker.atoms,),
        ),
        "vacancy": (pm.vacancy, (node,)),
    }


#: Names that are no functions of arguments: modules, errors, what has none.
NOT_CALLED = {"Decomposition", "DecompositionError", "Scaler", "log", "utils"}


#: What someone may pass by mistake.
ODD = ("no such thing", None, [], 7, [None], {})


def test_no_wrong_argument_ends_in_an_internal_error(
    parts, tmp_path, monkeypatch
):
    """Each argument in turn, also one that has a default, is something else.

    The type of the error tells a refusal from an accident: nobody raises these on
    purpose. ``TypeError`` is fine, also from Python itself, because it names the type.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PORMAKE_OFFLINE", "1")
    calls = _calls(parts)
    assert {name.split(".")[0] for name in calls} | NOT_CALLED >= {*pm.__all__}
    accidents = (AttributeError, UnboundLocalError, AssertionError)
    refusals = (TypeError, ValueError, LookupError, OSError, RcsrError)
    found = []
    for name, (function, arguments) in calls.items():
        parameters = [
            parameter
            for parameter in inspect.signature(function).parameters.values()
            if parameter.kind is not parameter.VAR_KEYWORD
        ]
        for (i, parameter), odd in itertools.product(
            enumerate(parameters), ODD
        ):
            if odd is None and parameter.default is None:
                continue
            given, more = [*arguments], {}
            if i < len(given):
                given[i] = odd
            else:
                more[parameter.name] = odd
            what = f"{name}({parameter.name}={odd!r})"
            try:
                function(*given, **more)
            except accidents as error:
                found.append(f"{what}: {error!r}")
            except refusals as error:
                assert str(error), what
    assert not found, "\n".join(found)
