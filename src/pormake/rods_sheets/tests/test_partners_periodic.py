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


def rod_and_linker():
    import numpy as np
    from net_tools import TETRAGONAL, layer_net

    from pormake.blocks.partners import remember

    axes = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    atoms = ase.Atoms(
        "FeCuFeCuX4",
        np.vstack([2 * axes, 3 * axes]),
        cell=[0, 0, 5],
        pbc=[False, False, True],
    )
    remember(
        atoms,
        [
            (i, atom, partner)
            for i, (atom, partner) in enumerate(
                zip(["Fe", "Cu"] * 2, "NONO", strict=True)
            )
        ],
    )
    rod = pm.PeriodicBlock.from_atoms(
        atoms, "rod", [(i, i + 4) for i in range(4)]
    )
    linker = pm.BuildingBlock.from_atoms(
        ase.Atoms("NOXX", [[x, 0, 0] for x in (0, 1.4, -1, 2.4)]),
        "linker",
        [(0, 1), (0, 2), (1, 3)],
    )
    return layer_net("sql", TETRAGONAL, 1.0, 4, (0, 0, 0)), [
        rod,
        linker,
        linker,
    ]


def test_neighboring_rods_turn_a_quarter_turn():
    net, blocks = rod_and_linker()
    builder = pm.PeriodicBuilder()
    larger = net * (2, 2, 1)
    best = builder.build(net, blocks)
    repeated = builder.build(larger, blocks * 4)
    alternatives = list(builder.build_all(larger, blocks * 4))
    for result in (best, repeated, alternatives[0]):
        assert result.info["relax_obj"] < 1e-6
        assert not any("partners" in s for s in pm.find_doubts(result))


def test_larger_cell_wins_on_bonds_only_when_it_fits():
    from types import SimpleNamespace

    from pormake.rods_sheets.larger_cells import Arranged

    def cell(n, errors, misfit):
        first = SimpleNamespace(
            changes=lambda task: errors, misfit=misfit, rms_misfit=misfit
        )
        return Arranged(None, [first], [], (n, 1, 1))

    small = cell(1, 2, 0)
    assert cell(2, 2, 0).keeps_more_bonds(small)
    assert cell(2, 0, 0.04).keeps_more_bonds(small)
    assert not cell(2, 4, 0).keeps_more_bonds(small)
    assert not cell(2, 0, 1).keeps_more_bonds(small)


def test_a_cut_compares_the_neighbors_of_an_unmarked_linker():
    from pormake.assembly.bond_partners import End
    from pormake.rods_sheets.joint_lengths import Arm, changes, find_arms

    _, (_, linker, _) = rod_and_linker()
    iron = Arm(26, 1, True, End("Fe", "N.O"))
    n, o = find_arms(linker)
    assert changes(iron, n) == (0, 0)
    assert changes(iron, o) == (1, 0)
    assert changes(Arm(26, 1, True, End("Fe", "N.C")), n) == (0, 1)


def test_open_ends_have_no_atoms():
    from pormake.assembly.bond_partners import Point, points_of

    atoms = ase.Atoms(
        "FeX", [[0, 0, 0], [1, 0, 0]], cell=[0, 0, 5], pbc=[False, False, True]
    )
    block = pm.PeriodicBlock.from_atoms(atoms, "open", [], may_be_open=True)
    assert points_of(block) == [Point((), ())]


def test_each_bond_of_a_joint_is_checked(tmp_path):
    from types import SimpleNamespace

    from pormake.rods_sheets.block_framework import _changed_bonds

    path = tmp_path / "metals.xyz"
    path.write_text(
        "3\npormake=joint-bonds pormake_partners=Fe-N,Cu-O\n"
        "Fe 0 0 0\nCu 1 0 0\nX 0.5 1 0\n0 2 S\n1 2 S\n"
    )
    metals = pm.BuildingBlock(path)
    donors = pm.BuildingBlock.from_atoms(
        ase.Atoms("NSX", [[0, 2, 0], [1, 2, 0], [0.5, 1, 0]]),
        "donors",
        [(0, 2), (1, 2)],
        joint_bonds=True,
    )
    pieces = [SimpleNamespace(block=block) for block in (metals, donors)]
    bonds = [
        SimpleNamespace(one=0, p=0, two=1, q=0, atoms=(i, i)) for i in range(2)
    ]
    [change] = _changed_bonds(pieces, bonds, True)
    assert "1 Cu-S (formerly Cu-O)" in change
    assert not _changed_bonds(pieces, bonds, False)


def test_partner_ranking_is_confined_to_equal_misfits():
    from types import SimpleNamespace

    from pormake.rods_sheets.arrangements import _by_bonds

    changed = SimpleNamespace(
        misfit=0.0, rms_misfit=0.0, changes=lambda task: 2
    )
    exact = SimpleNamespace(misfit=0.0, rms_misfit=0.0, changes=lambda task: 0)
    bent = SimpleNamespace(misfit=1.0, rms_misfit=1.0, changes=lambda task: 0)
    assert _by_bonds(None, [changed, bent, exact]) == [exact, changed, bent]


def test_rod_copies_with_different_partners_do_not_repeat():
    from pormake.blocks.partners import PARTNERS
    from pormake.nets.repeats import number_blocks

    _, (rod, *_) = rod_and_linker()
    other = rod.copy()
    del other.atoms.arrays[PARTNERS]
    assert number_blocks([rod, rod.copy(), other]) == [0, 0, 1]


def test_the_joint_cache_distinguishes_the_cuts():
    from pormake.blocks.partners import PARTNERS
    from pormake.rods_sheets.shared import Shared

    _, (rod, *_) = rod_and_linker()
    other = rod.copy()
    del other.atoms.arrays[PARTNERS]
    shared = Shared()

    def kind(block):
        return shared.turns(
            block,
            rod.connection_points,
            mirror=False,
            slot=0,
            check=lambda: None,
        ).kind

    assert kind(rod) != kind(other)


def test_no_bonds_to_a_removed_sheet():
    from pormake.assembly.capping import remove_nodes
    from pormake.blocks.partners import remember

    atoms = ase.Atoms(
        "FeOXX",
        [[0, 0, z] for z in (-1, 1, -2, 2)],
        cell=[6, 6, 0],
        pbc=[True, True, False],
    )
    remember(atoms, [(0, "Fe", "N"), (1, "O", "Cu")])
    sheet = pm.PeriodicBlock.from_atoms(
        atoms, "sheet", [(0, 1), (0, 2), (1, 3)]
    )
    net = pm.stack() * (1, 1, 2)
    blocks = [
        sheet if i in net.node_indices else None for i in range(net.n_slots)
    ]
    removed = remove_nodes(net, blocks, int(net.node_indices[0]), cap="H")
    result = pm.PeriodicBuilder().build(net, removed)
    assert not any("partner" in s for s in pm.find_doubts(result))


def test_the_partners_of_all_copies_of_a_rod():
    from pormake.blocks.partners import PARTNERS, remember

    net, (rod, linker, _) = rod_and_linker()
    del rod.atoms.arrays[PARTNERS]
    rod.atoms.numbers[:4] = 26
    remember(rod.atoms, [(i, "Fe", "N~O") for i in range(4)])
    result = pm.PeriodicBuilder().build(
        net, [rod, linker, linker], max_enlarged_atoms=0
    )
    assert not any("partner" in s for s in pm.find_doubts(result))

    # Replacing O by N changes two of the four bonds.
    linker.atoms.numbers[:2] = 7
    changed = pm.PeriodicBuilder().build(
        net, [rod, linker, linker], max_enlarged_atoms=0
    )
    assert any("2 Fe-N (formerly Fe-O)" in s for s in pm.find_doubts(changed))


def test_a_mixed_net_keeps_the_angles_of_the_arms():
    """Turning the node one place keeps all partners but bends every bond."""
    import numpy as np

    from pormake.blocks.partners import remember
    from pormake.rods_sheets.tests.test_mixed_nets import net

    topology = net(
        "bsql",
        (1, 1, 10, 90, 90, 90),
        [("A", (0, 0, 0)), ("B", (0.5, 0.5, 0))],
        [(0, 1, (x, y, 0)) for y in (0, -1) for x in (0, -1)],
        2,
    )
    t = np.radians([0, 70, 180, 250])
    axes = np.column_stack([np.cos(t), np.sin(t), np.zeros(4)])
    places = np.vstack([2 * axes, 3 * axes])
    bonds = [(i, 4 + i) for i in range(4)]
    metals = ["Fe", "Cu", "Zn", "Mg"]
    atoms = ase.Atoms(
        [*metals, *"XXXX"], places, cell=[0, 0, 6], pbc=[False, False, True]
    )
    remember(atoms, [(i, s, "OSCN"[i]) for i, s in enumerate(metals)])
    rod = pm.PeriodicBlock.from_atoms(atoms, "rod", bonds)
    node = pm.BuildingBlock.from_atoms(
        ase.Atoms("NOSCX4", places), "node", bonds
    )
    result = pm.PeriodicBuilder().build(
        topology, [rod, node, None, None, None, None]
    )
    assert result.info["max_bend"] < 1e-4
    assert any("partners" in s for s in pm.find_doubts(result))


def test_parallel_linkers_keep_their_distance():
    """Two linkers one angstrom apart would cross if their ends changed."""
    import numpy as np
    from net_tools import TETRAGONAL, layer_net

    from pormake.blocks.partners import remember

    topology = layer_net("sql", TETRAGONAL, 1, 4, (0, 0, 0))
    axes = np.array([[1, 0, 0], [-1, 0, 0]] * 2 + [[0, 1, 0], [0, -1, 0]])
    places = np.vstack([2 * axes, 3 * axes])
    places[[2, 3, 8, 9], 2] = 1
    atoms = ase.Atoms(
        "FeFeCuCuFeCuX6", places, cell=[0, 0, 6], pbc=[False, False, True]
    )
    remember(
        atoms,
        [
            (i, s, "N" if s == "Fe" else "O")
            for i, s in enumerate(atoms.get_chemical_symbols()[:6])
        ],
    )
    rod = pm.PeriodicBlock.from_atoms(
        atoms, "rod", [(i, i + 6) for i in range(6)]
    )
    linker = pm.BuildingBlock.from_atoms(
        ase.Atoms("NCCOXX", [[x, 0, 0] for x in (0, 1.4, 2.8, 4.2, -1, 5.2)]),
        "linker",
        [(0, 1), (1, 2), (2, 3), (0, 4), (3, 5)],
    )
    result = pm.PeriodicBuilder().build(
        topology, [rod, linker, linker], max_enlarged_atoms=0
    )
    assert result.info["min_contact"] > 0.29
    assert result.info["max_bend"] < 1e-4


def test_room_before_partners_in_one_cell_and_in_larger_cells(monkeypatch):
    from types import SimpleNamespace

    from pormake.rods_sheets import arrangements, larger_cells

    def cell(n, errors, room):
        first = SimpleNamespace(
            changes=lambda task: errors, rms_misfit=0.0, room=room
        )
        return larger_cells.Arranged(None, [], [first], (n, 1, 1))

    monkeypatch.setattr(larger_cells, "find_contact", lambda _, s: s.room)
    monkeypatch.setattr(arrangements, "find_contact", lambda _, s: s.room)
    small = cell(1, 2, 0.5)
    tight = cell(2, 0, 0.2)
    similar = cell(2, 0, 0.499)
    assert not tight.keeps_more_bonds(small)
    assert similar.keeps_more_bonds(small)
    choices = [s.overlapping[0] for s in (small, tight, similar)]
    ranked = arrangements._by_bonds(None, choices, tight=True)
    assert [s.room for s in ranked] == [0.499, 0.5, 0.2]
