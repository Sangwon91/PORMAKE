import numpy as np
import pytest

from pormake.assembly import net_symmetry
from pormake.assembly.net_symmetry import NetSymmetry, symmetry_of


def all_groups(symmetry, topology):
    everything = np.arange(len(symmetry.images))
    return list(symmetry.groups(everything, topology.node_indices))


@pytest.mark.parametrize("net", ["pcu", "dia", "srs", "cds"])
def test_every_turn_moves_the_edges_of_a_slot_to_its_image(database, net):
    topology = database.get_topology(net)
    symmetry = NetSymmetry(topology)
    for images, turn in zip(symmetry.images, symmetry.turns, strict=True):
        assert np.allclose(turn @ turn.T, np.eye(3))
        for slot in topology.node_indices:
            here = topology.local_structure(slot).positions
            there = topology.local_structure(images[slot]).positions
            here = (here - here.mean(axis=0)) @ turn
            there = there - there.mean(axis=0)
            distances = np.linalg.norm(here[:, None] - there[None], axis=2)
            assert (distances.min(axis=1) < 0.05).all()


def test_groups_are_closed_and_come_from_large_to_small(database):
    topology = database.get_topology("pcu")
    symmetry = NetSymmetry(topology)
    groups = all_groups(symmetry, topology)
    assert len(groups[0]) == 48
    assert len(groups[-1]) == 1
    for members in groups:
        turns = symmetry.turns[members]
        products = (turns[:, None] @ turns[None]).reshape(-1, 9).round(3) + 0.0
        assert len(np.unique(products, axis=0)) == len(members)


def test_groups_with_fewer_sets_of_slots_come_first(database):
    topology = database.get_topology("tbo")
    symmetry = NetSymmetry(topology)
    sizes = [
        len(np.unique(symmetry.images[members][:, nodes].min(axis=0)))
        for nodes in [topology.node_indices]
        for members in all_groups(symmetry, topology)
    ]
    assert sizes == sorted(sizes)
    assert sizes[0] == 2


def test_an_interrupted_search_is_not_taken_for_a_complete_one(
    database, monkeypatch
):
    def interrupt(group):
        raise KeyboardInterrupt

    topology = database.get_topology("pcu")
    expected = len(all_groups(NetSymmetry(topology), topology))
    symmetry = NetSymmetry(topology)
    with monkeypatch.context() as patch:
        patch.setattr(net_symmetry, "subgroups_of", interrupt)
        with pytest.raises(KeyboardInterrupt):
            all_groups(symmetry, topology)
    assert len(all_groups(symmetry, topology)) == expected


def test_few_lists_of_groups_are_kept(database, monkeypatch):
    monkeypatch.setattr(net_symmetry, "KEPT_LISTS", 2)
    topology = database.get_topology("pcu")
    symmetry = NetSymmetry(topology)
    nodes, everything = topology.node_indices, np.arange(48)
    expected = [g.tolist() for g in symmetry.groups(everything, nodes)]
    unfinished = symmetry.groups(everything, nodes)
    first = next(unfinished).tolist()
    for slots in ([1], [2], [3]):
        next(symmetry.groups(everything, slots))
    assert len(symmetry._lists) == 2
    assert [first, *(g.tolist() for g in unfinished)] == expected
    again = symmetry.groups(everything, nodes)
    assert [g.tolist() for g in again] == expected


class TestSymmetryOf:
    def test_a_net_is_analysed_once(self, database):
        topology = database.get_topology("pcu")
        assert symmetry_of(topology) is symmetry_of(topology.copy())

    def test_other_types_are_another_net(self, database):
        topology = database.get_topology("pcu") * 2
        other = topology.copy()
        tags = other.atoms.get_tags()
        tags[other.node_indices[0]] = 1
        other.atoms.set_tags(tags)
        other.calculate_properties()
        assert symmetry_of(topology).group.order == 8 * 48
        assert symmetry_of(other).group.order == 48

    def test_few_nets_are_kept(self, database, monkeypatch):
        monkeypatch.setattr(net_symmetry, "KEPT_NETS", 2)
        first = symmetry_of(database.get_topology("pcu"))
        for net in ("dia", "srs"):
            symmetry_of(database.get_topology(net))
        assert symmetry_of(database.get_topology("pcu")) is not first
