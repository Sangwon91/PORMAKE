"""Report bonds that differ from the ones cut from a crystal."""

import ase

import pormake as pm


def test_a_pillar_between_other_metals(caplog):
    atoms = ase.Atoms("FeNNCu", [[0, 0, z] for z in (0, 2, 3.4, 5.4)])
    _, pillar, _ = pm.cut_blocks(atoms, [(0, 1), (2, 3)])
    sheet = pm.load_periodic_block("Zn2-bdc2")
    result = pm.PeriodicBuilder().build(pm.stack(), [sheet, pillar])
    [change] = [s for s in pm.find_doubts(result) if "parts.build()" in s]
    assert all(s in change for s in ("Zn", "Fe", "Cu", "N", "bond"))
    assert change in caplog.text
