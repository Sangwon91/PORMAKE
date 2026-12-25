"""Crystals whose units repeat in different ways are built again."""

from pathlib import Path

import numpy as np
import pytest

import pormake as pm
from pormake.decomposer import DecompositionError
from pormake.decomposer import proof as proof_module
from pormake.decomposer.any_directions import build_any, net_of_blocks
from pormake.rods_sheets.block_net import solve

CRYSTALS = Path(__file__).parents[4] / "tests" / "data" / "core_mof_2019"

# Directions in which the units repeat, and the connection points of the others.
CONTENT = {
    "DUDZOT": ({(1, 4), (0, 4)}, 1),
    "IYOQAQ": ({(1, 6), (0, 3)}, 1),
    "HADYAP": ({(2, 6), (0, 6)}, 1),
    "EHODOV": ({(1, 8), (0, 2)}, 2),
}


@pytest.fixture(scope="module", params=CONTENT)
def crystal(request):
    path = CRYSTALS / f"{request.param}.cif"
    return request.param, pm.decompose(path)


def bond_counts(numbers, bonds):
    """Return how many bonds there are between every two elements."""
    pairs = np.sort(numbers[np.asarray(bonds)], axis=1)
    return {
        tuple(pair): int(n)
        for pair, n in zip(
            *map(
                np.ndarray.tolist, np.unique(pairs, axis=0, return_counts=True)
            ),
            strict=True,
        )
    }


def test_the_crystal_comes_back(crystal):
    name, parts = crystal
    units, n_directions = CONTENT[name]
    assert {
        (len(u.shape.lattice), u.n_connection_points) for u in parts.units
    } == units
    (framework,) = parts.frameworks
    lines = {
        tuple(np.abs(np.array(f.lattice[0]) // np.gcd.reduce(f.lattice[0])))
        for f in framework.network.part.fragments
        if f.rank == 1
    }
    assert len(lines) in (0, n_directions)

    proof = parts.verify()
    assert proof.is_complete
    assert proof.is_reproduced
    assert proof.cell_change < 0.05
    # No place in the crystal was needed for that.
    assert proof.worst("own net").start == "bonds"
    assert (
        "Only the bonds between the blocks" in proof.worst("own net").explain()
    )

    built = parts.build()
    original = framework.crystal
    np.testing.assert_allclose(
        built.atoms.cell.volume, original.atoms.cell.volume, rtol=0.05
    )
    # The bonds are those of the crystal, and none is far too long or short.
    assert bond_counts(built.atoms.numbers, built.bonds) == bond_counts(
        original.atoms.numbers, [bond[:2] for bond in original.graph.bonds]
    )
    assert built.info["max_gap"] < 0.05
    assert built.info["min_contact"] > 0.7


def test_slots_name_the_units(crystal):
    _, parts = crystal
    built = parts.build()
    net, blocks = built.info["topology"], built.info["located_bbs"]
    assert net.n_slots == len(blocks)
    assert net.periodicity == 3
    n_atoms = [0] * net.n_slots
    for slot, block in enumerate(blocks):
        for one in block if isinstance(block, tuple) else (block,):
            if one is not None:
                n_atoms[slot] += int(np.count_nonzero(one.atoms.numbers))
    counted = np.bincount(built.atom_slots, minlength=net.n_slots)
    assert counted.tolist() == n_atoms


def test_the_result_does_not_depend_on_the_start():
    """A cell that is 5 % off leads to the same arrangement."""
    parts = pm.decompose(CRYSTALS / "IYOQAQ.cif")
    (framework,) = parts.frameworks
    placed = net_of_blocks(
        framework.crystal, framework.network, framework.units
    )
    volumes = []
    for change in (np.zeros((3, 3)), np.diag([0.05, -0.05, 0.04])):
        wrong = np.eye(3) + change
        solution = solve(
            placed.net, placed.cell @ wrong, placed.centers @ wrong
        )
        assert solution.is_joined
        volumes.append(np.linalg.det(solution.cell))
    np.testing.assert_allclose(*volumes, rtol=1e-3)


def test_the_proof_says_that_it_started_from_the_crystal(monkeypatch):
    """This shows less, so it is the last resort and never goes unsaid."""

    def build(*args, start, **options):
        if start == "bonds":
            raise DecompositionError("The bonds alone lead nowhere.")
        return build_any(*args, start=start, **options)

    monkeypatch.setattr(proof_module, "build_any", build)
    proof = pm.decompose(CRYSTALS / "IYOQAQ.cif").verify()
    assert proof.is_reproduced
    assert proof.worst("own net").start == "places"
    assert "The start was the crystal" in proof.worst("own net").explain()
    assert "had to start from the places in the crystal" in str(proof)


def test_a_linker_with_three_ends_is_exchanged():
    parts = pm.decompose(CRYSTALS / "IYOQAQ.cif")
    (linker,) = [u for u in parts.units if not u.is_periodic]
    assert (linker.known_as, linker.n_connection_points) == ("N10", 3)
    larger = pm.Database().get_bb("N20")
    built = parts.replace({"N10": larger}).build()
    assert built.atoms.cell.volume > 1.3 * parts.build().atoms.cell.volume
    assert built.info["min_contact"] > 0.8
    again = pm.decompose(built)
    assert {u.known_as for u in again.units if not u.is_periodic} == {"N20"}
    assert again.verify().is_reproduced


def test_a_linker_of_another_form_is_refused():
    """The ends of N7 are too far apart for the period of the rods."""
    parts = pm.decompose(CRYSTALS / "DUDZOT.cif")
    other = pm.Database().get_bb("N7")
    design = parts.replace({"node2": other})
    with pytest.raises(
        DecompositionError, match=r"N7 .*limits are 0.5 angstrom"
    ):
        design.build()
    with pytest.raises(ValueError, match="has 4 connection points"):
        parts.replace({"node2": pm.Database().get_bb("N10")})


def test_a_rod_is_exchanged():
    """Any rod with as many connection points per period takes the place."""
    parts = pm.decompose(CRYSTALS / "IYOQAQ.cif")
    (rod,) = [u for u in parts.units if u.is_periodic]
    # The same rod, but described otherwise.
    turned = rod.block.transformed(np.diag([-1.0, -1.0, 1.0]))
    built = parts.replace({rod.name: turned}).build()
    np.testing.assert_allclose(
        built.atoms.cell.volume, parts.build().atoms.cell.volume, rtol=0.01
    )
