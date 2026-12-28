"""Whether a build may turn node blocks into their mirror images.

The four connection points of N346 are far from a regular shape. They fit half
of the nodes of ``uov`` well, and the mirror image of the block fits the others.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

import pormake
from pormake.assembly import cells, mirroring
from pormake.assembly.build_input import (
    check_permutations,
    report_unused_mirror_images,
)
from pormake.assembly.fits import superimpose
from pormake.assembly.several_bonds import IncompatibleJoint


@pytest.fixture(params=[True, False], ids=["optimized", "first fit"])
def optimize(request):
    return request.param


@pytest.fixture
def build(builder, database, optimize):
    """Build a net from one node block without linkers."""

    def build_net(block, net="uov", **kwargs):
        return builder.build_by_type(
            database.get_topo(net),
            {0: block},
            {(0, 0): None},
            optimize_orientation=optimize,
            **kwargs,
        )

    return build_net


@pytest.fixture(scope="module")
def conformer(database):
    """A chiral block without stereocenter."""
    return database.get_bb("N346")


@pytest.fixture(scope="module")
def stereocenter(conformer, tmp_path_factory):
    """A carbon atom with four different arms that lead the same ways."""
    points = conformer.local_structure().positions
    points = points / np.linalg.norm(points, axis=1, keepdims=True)
    atoms, bonds = ["C 0 0 0"], []
    for n, (symbol, out) in enumerate(zip("NOPS", points, strict=True)):
        for name, distance in ((symbol, 1.6), ("X", 2.4)):
            atoms.append(" ".join([name, *map(str, distance * out)]))
        bonds += [f"0 {2 * n + 1} S", f"{2 * n + 1} {2 * n + 2} S"]
    path = tmp_path_factory.mktemp("blocks") / "center.xyz"
    path.write_text("\n".join([str(len(atoms)), "center", *atoms, *bonds]))
    return pormake.BuildingBlock(path)


def mirrored_nodes(framework, block):
    """Return the node slots that hold the mirror image of the block."""
    shape = block.atoms.positions - block.centroid
    result = []
    for i in framework.info["topology"].node_indices.tolist():
        located = framework.info["located_bbs"][i]
        found = located.atoms.positions - located.centroid
        rmsds = [superimpose(found, hand * shape)[1] for hand in (1, -1)]
        assert min(rmsds) < 1e-3 < max(rmsds)
        if np.argmin(rmsds):
            result.append(i)
    return tuple(result)


def messages(caplog, level):
    return [r.getMessage() for r in caplog.records if r.levelno == level]


def test_mirror_image_replaces_a_block_that_fits_clearly_worse(
    build, conformer, caplog
):
    with caplog.at_level(logging.INFO):
        framework = build(conformer)
    assert framework.info["max_rmsd"] < 0.06
    mirrored = mirrored_nodes(framework, conformer)
    assert len(mirrored) == 4
    # The user is told about it.
    assert framework.info["mirrored"] == mirrored
    assert any(
        "the mirror image of N346" in message
        for message in messages(caplog, logging.INFO)
    )


def test_an_impossible_retry_does_not_lose_the_mirrored_build(
    builder, database, conformer, monkeypatch
):
    """The first arrangement can join every bond even if a retry cannot."""
    arrange = mirroring.arrange_nodes
    tried = []

    def with_restriction(task, gains, built, net):
        if all(np.isinf(gain) for gain in gains.values()):
            tried.append(True)
            raise IncompatibleJoint("unequal bond counts")
        return arrange(task, gains, built, net)

    monkeypatch.setattr(mirroring, "arrange_nodes", with_restriction)
    framework = builder.build_by_type(database.get_topo("uov"), {0: conformer})
    assert tried
    assert len(mirrored_nodes(framework, conformer)) == 4


def test_hand_is_kept_if_there_is_little_to_gain(builder, database):
    """On ``ths`` mirror images remove the last twist, which costs next to nothing."""
    block, linker = database.get_bb("N298"), database.get_bb("E14")
    kept, free = (
        builder.build_by_type(
            database.get_topo("ths"), {0: block}, {(0, 0): linker}, mirror=m
        )
        for m in (None, True)
    )
    assert kept.info["mirrored"] == mirrored_nodes(kept, block) == ()
    assert len(free.info["mirrored"]) == 4
    assert 0 < kept.info["strain"] - free.info["strain"] < 0.1


@pytest.mark.parametrize(
    ("net", "name", "linker"),
    [
        # Bonds that are bent by 25 degrees on average.
        ("dia", "N616", "E14"),
        # Rings that are twisted against each other by 43 degrees more than they prefer.
        ("dia", "N93", "E14"),
        # The mirror image fits the slots of half of the nodes better by 0.02.
        ("mmt", "N158", None),
    ],
)
def test_both_hands_are_used_where_one_leaves_strain(
    builder, database, net, name, linker
):
    """In a crystal of a block without stereocenter, neighbors are often mirror images."""
    linker = linker and database.get_bb(linker)
    one, both = (
        builder.build_by_type(
            database.get_topo(net),
            {0: database.get_bb(name)},
            {(0, 0): linker},
            mirror=mirror,
        ).info
        for mirror in (False, None)
    )
    assert one["mirrored"] == ()
    assert len(both["mirrored"]) == 4
    assert both["strain"] < 0.8 * one["strain"]
    assert both["min_contact"] > 0.75


def test_mirror_images_can_be_excluded(build, conformer, caplog):
    with caplog.at_level(logging.INFO):
        framework = build(conformer, mirror=False)
    assert framework.info["max_rmsd"] > 0.1
    assert framework.info["mirrored"] == ()
    assert mirrored_nodes(framework, conformer) == ()
    assert not any("mirror" in m for m in messages(caplog, logging.INFO))


@pytest.mark.parametrize("hand", [1, -1])
def test_only_an_inverted_environment_needs_a_warning(
    stereocenter, caplog, hand
):
    """Four unequal arms leave only one exact fit, even after reordering."""
    block = stereocenter.copy()
    block.atoms.positions[block.connection_point_indices] = [
        [2, 0, 0],
        [0, 3, 0],
        [0, 0, 4],
        [-2, -3, -4],
    ]
    points = block.local_structure().positions
    target = SimpleNamespace(positions=hand * points[[2, 0, 3, 1]])
    net = SimpleNamespace(node_indices=[0], local_structure=lambda i: target)
    with caplog.at_level(logging.INFO):
        report_unused_mirror_images(net, [block], {}, {id(block): np.inf})
    warnings = [m for m in messages(caplog, logging.INFO) if "mirror" in m]
    assert len(warnings) == int(hand < 0)


@pytest.mark.parametrize(
    "gain, room, inverted",
    [
        (0, True, False),
        (0.01, True, False),
        (0.05, True, True),
        (0, False, True),
    ],
)
def test_a_mirror_image_must_earn_its_place(
    monkeypatch, conformer, gain, room, inverted
):
    """The original hand wins a near tie unless only the mirror has room."""
    task = SimpleNamespace(
        gains={id(conformer): 0.03}, bbs=[conformer], points={}
    )

    def trial(task, gains, built):
        """Two final fits, the mirror image having the smaller RMSD."""
        allowed = np.isfinite(gains[id(conformer)])
        draft = SimpleNamespace(
            mirrored=(0,) if allowed else (),
            has_room=allowed or room,
            rmsds=np.array([0.1 if allowed else 0.1 + gain]),
            permutations=[],
        )
        return mirroring.Found(draft, None, built)

    monkeypatch.setattr(mirroring, "_find_draft", trial)
    assert bool(mirroring.choose_hands(task).draft.mirrored) == inverted


def test_block_with_a_stereocenter_keeps_its_hand(build, stereocenter, caplog):
    """Its mirror image is another substance, however well it fits."""
    with caplog.at_level(logging.INFO):
        framework = build(stereocenter)
    assert framework.info["mirrored"] == ()
    assert mirrored_nodes(framework, stereocenter) == ()
    (message,) = (m for m in messages(caplog, logging.INFO) if "mirror" in m)
    assert "stereocenters C0" in message
    assert "mirror=True" in message

    framework = build(stereocenter, mirror=True)
    mirrored = mirrored_nodes(framework, stereocenter)
    assert len(mirrored) == 4
    assert framework.info["mirrored"] == mirrored


class TestOverlap:
    """On ``bcu`` both hands of N337 fit equally well, but one alone is tight.

    A block without stereocenter exists in both hands, while overlapping
    atoms make a structure useless. The choice is made before the blocks
    settle, which takes a part of the overlap away.
    """

    @pytest.fixture
    def build_bcu(self, builder, database):
        def build(**kwargs):
            return builder.build_by_type(
                database.get_topo("bcu"),
                {0: database.get_bb("N337")},
                {(0, 0): database.get_bb("E14")},
                settle=False,
                **kwargs,
            ).info

        return build

    def test_mirror_image_is_the_last_resort(self, build_bcu, caplog):
        kept = build_bcu(mirror=False)
        assert kept["mirrored"] == ()
        assert kept["min_contact"] < 0.6
        with caplog.at_level(logging.INFO):
            info = build_bcu()
        assert len(info["mirrored"]) == 1
        assert info["min_contact"] > 0.7
        assert any(
            "the mirror image of N337" in message
            for message in messages(caplog, logging.INFO)
        )

    def test_a_stereocenter_forbids_it_nevertheless(
        self, build_bcu, monkeypatch
    ):
        monkeypatch.setattr(
            "pormake.assembly.fits.find_stereocenters",
            lambda numbers, bonds, *, joint_bonds: [0],
        )
        info = build_bcu()
        assert info["mirrored"] == ()
        assert info["min_contact"] < 0.6


def test_no_arrangement_is_built_twice(database):
    """The search is repeated with mirror images, but starts from its results.

    Scaling is the slowest step, and every arrangement needs it once.
    """
    seen = []

    class Recorder(pormake.Scaler):
        def scale(self, topology, bbs, perms, **kwargs):
            seen.append(
                tuple(
                    (tuple(perms[i]), bbs[i].atoms.positions.tobytes())
                    for i in topology.node_indices
                )
            )
            return super().scale(topology, bbs, perms, **kwargs)

    info = (
        pormake.Builder(scaler=Recorder())
        .build_by_type(
            database.get_topo("bcu"),
            {0: database.get_bb("N337")},
            {(0, 0): database.get_bb("E14")},
        )
        .info
    )
    assert info["mirrored"]
    assert len(seen) == len(set(seen))


def test_a_shared_draft_settles_only_once(builder, database, monkeypatch):
    """Allowing mirror images can offer an arrangement already tried."""
    tried = []
    settled = []
    settle = cells._settle

    def same_choices(task, found):
        tried.append(found.draft)
        return found

    def record(task, draft):
        settled.append(draft)
        return settle(task, draft)

    monkeypatch.setattr(cells, "use_both_hands", same_choices)
    monkeypatch.setattr(cells, "_settle", record)
    monkeypatch.setattr(cells, "MIN_GAIN", 0.0)
    builder.build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N16")},
        {(0, 0): database.get_bb("E14")},
        max_enlarged_atoms=0,
    )
    assert tried
    assert len(settled) == len(set(map(id, settled)))


@pytest.mark.parametrize("first, expected", [(2.17, 2.04), (2.60, 2.43)])
def test_a_promising_alternative_keeps_the_search_open(
    monkeypatch, first, expected
):
    task = SimpleNamespace(
        options=SimpleNamespace(may_settle=True),
        topology=SimpleNamespace(n_slots=540),
    )

    def draft(before, after):
        return SimpleNamespace(
            strain=before,
            rmsds=np.zeros(1),
            contact=1.0,
            located_bbs=[],
            joint_lengths=[1.0],
            outcome=SimpleNamespace(strain=after, changed=True),
        )

    def settle(candidate):
        return cells.Structure(task, candidate, candidate)

    given = draft(10, 2.43)
    others = [draft(11, first), draft(12, 2.04), draft(13, 2.06)]
    monkeypatch.setattr(cells, "list_arrangements", lambda *_: others)
    found = cells.Found(given, object(), {})
    result = cells._try_others(settle(given), found, settle)
    assert result.strain == expected


@pytest.mark.parametrize(
    "changed, error, strain, contact, retry",
    [
        (True, 0.4, 105, 0.60, False),
        (True, 0.4, 101, 0.60, True),
        (True, 0.4, 105, 0.73, True),
        (True, 0.2, 105, 0.60, True),
        (False, 0.4, 105, 0.60, True),
    ],
)
def test_mirror_search_after_a_poor_fit(
    monkeypatch, changed, error, strain, contact, retry
):
    """A poor fit still deserves another try if the new draft helps."""
    task = SimpleNamespace(
        topology=SimpleNamespace(n_slots=1500),
        points={},
        options=SimpleNamespace(may_settle=True),
    )
    given = SimpleNamespace(rmsds=np.array([0.4]), strain=100, contact=0.66)
    other = SimpleNamespace(
        rmsds=np.array([error]), strain=strain, contact=contact
    )
    first = SimpleNamespace(
        task=task,
        draft=SimpleNamespace(outcome=SimpleNamespace(changed=changed)),
    )
    found = cells.Found(given, object(), {})
    both = cells.Found(other, object(), {})
    monkeypatch.setattr(cells, "use_both_hands", lambda *_: both)
    monkeypatch.setattr(cells, "list_arrangements", lambda *_: [other])
    tried = []

    def settle(draft):
        tried.append(draft)
        return SimpleNamespace(is_better_than=lambda _: True)

    monkeypatch.setattr(cells, "_try_others", lambda result, *_: result)
    monkeypatch.setattr(cells, "_suggest_supercell", lambda *_: None)
    cells._try_both_hands(first, found, settle)
    assert tried == ([other] if retry else [])


def test_mirrored_nodes_that_equal_the_block_are_not_listed(builder, database):
    """Every other cluster of MOF-5 is the mirror image of its neighbors."""
    topology = database.get_topo("pcu") * 2
    framework = builder.build_by_type(
        topology, {0: database.get_bb("N16")}, {(0, 0): database.get_bb("E14")}
    )
    assert framework.info["max_twist"] < 1
    assert framework.info["mirrored"] == ()


class TestGivenPermutations:
    @pytest.fixture
    def permutations(self, build, conformer):
        """Permutations that only fit the mirror image."""
        framework = build(conformer)
        nodes = framework.info["mirrored"]
        return {i: framework.info["permutations"][i] for i in nodes}

    def test_those_of_the_mirror_image_are_reported(
        self, build, conformer, permutations, caplog
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            framework = build(conformer, permutations=permutations)
        assert "mirror image of N346" in messages(caplog, logging.WARNING)[0]
        assert framework.info["mirrored"] == tuple(permutations)

    def test_they_are_an_error_if_it_is_excluded(
        self, build, conformer, permutations
    ):
        with pytest.raises(ValueError, match="only fits the mirror image"):
            build(conformer, permutations=permutations, mirror=False)

    def test_a_stereocenter_is_kept_nevertheless(
        self, build, stereocenter, permutations, caplog
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            framework = build(stereocenter, permutations=permutations)
        assert framework.info["mirrored"] == ()
        assert any(
            "its stereocenters forbid that" in message
            for message in messages(caplog, logging.WARNING)
        )


@pytest.mark.parametrize("slot", [0, 1, 2])
def test_an_inverted_permutation_is_refused_at_any_given_slot(conformer, slot):
    """Leaving the order free elsewhere cannot excuse an inverted node."""
    points = conformer.local_structure().positions
    net = SimpleNamespace(
        name="inverted",
        node_indices=np.arange(3),
        local_structure=lambda i: SimpleNamespace(positions=-points),
    )
    with pytest.raises(
        ValueError, match=f"slot {slot} .*only fits the mirror image"
    ):
        check_permutations(
            net,
            [conformer] * 3,
            {slot: np.arange(len(points))},
            {id(conformer): np.inf},
            False,
        )
