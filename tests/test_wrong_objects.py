"""Public functions say what is wrong with an object that they cannot use.

A name instead of the block or net that has it, or a framework whose atoms were removed
without their bonds, used to end in an error of Python or NumPy from somewhere inside the
package.
"""

import copy
import inspect

import numpy as np
import pytest

import pormake as pm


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
