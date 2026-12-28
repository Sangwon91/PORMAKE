import pickle
import shutil
import socket
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from net_tools import DATA

import pormake
from pormake.blocks.periodic_index import load_periodic_block
from pormake.database import BuildingBlockNotFoundError, net_search
from pormake.database.net_identity import (
    graph_from_topology,
    identify,
    is_net,
)
from pormake.database.net_search import search
from pormake.nets.net import (
    NetConnectivityError,
    NetDescription,
    NetFormatError,
    NetNode,
)
from pormake.nets.rcsr import (
    RcsrClient,
    RcsrOfflineError,
    TopologyNotFoundError,
)

# Records of RCSR, in files that are complete but short.
RCSR = DATA / "rcsr"

# Bundled nets with a name that RCSR does not use, next to the one that it uses.
BUNDLED_TWICE = [
    ("bph", "raa"),
    ("cuz", "eye"),
    ("fff-a", "tfy-a"),
    ("pry", "pyr"),
    ("raf", "raa"),
    ("rag", "rab"),
]

# A minimal layer record: enough for the lookup, which never builds it here.
HCB = """start
1
hcb
0
0
0
0
p6mm
P6/mmm 191
1.7 1.7 10 90 90 120
1
V1 3
0.333 0.667 0
1/3,2/3,0
3 6 9 19
6^3
start
-1
"""


@pytest.fixture(autouse=True)
def offline_cache(monkeypatch, tmp_path):
    """Give every test an empty private RCSR cache and no network."""
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("PORMAKE_CACHE_DIR", str(cache))
    monkeypatch.setenv("PORMAKE_OFFLINE", "1")
    return cache


@pytest.fixture
def database():
    """Shadow the session fixture, which would keep this test's cache."""
    return pormake.Database()


@pytest.fixture
def cached_rcsr(offline_cache):
    """Fill the cache with empty nets and rods and one layer."""
    for filename in ("3dall.txt", "1dall.txt"):
        (offline_cache / filename).write_text("start\n-1\n")
    (offline_cache / "2dall.txt").write_text(HCB)


@pytest.fixture
def built_from(monkeypatch):
    """Replace ``Topology.from_net`` and collect the nets it receives."""
    nets = []

    def from_net(net, local_structure_func=None, *, copies=None):
        nets.append(net)
        return f"topology of {net.name}"

    monkeypatch.setattr(
        pormake.Topology, "from_net", staticmethod(from_net), raising=False
    )
    return nets


@pytest.fixture
def topo_dir(tmp_path, database):
    """Return a private topology directory holding only ``pcu``."""
    directory = tmp_path / "topologies"
    directory.mkdir()
    shutil.copy(database.topo_dir / "pcu.cgd", directory)
    return directory


def test_get_bb_returns_building_block(database):
    bb = database.get_bb("N10")
    assert isinstance(bb, pormake.BuildingBlock)
    assert bb.name == "N10"


def test_get_bb_accepts_a_file_name(database):
    assert database.get_building_block("N10.xyz").name == "N10"


def test_get_topo_returns_topology(database):
    topo = database.get_topo("pcu")
    assert isinstance(topo, pormake.Topology)
    assert topo.name == "pcu"


def test_get_bb_missing_name_raises_key_error_with_suggestion(database):
    with pytest.raises(KeyError, match="Did you mean: N10"):
        database.get_bb("N10x")


def test_get_topo_missing_name_raises(database, cached_rcsr):
    with pytest.raises(TopologyNotFoundError):
        database.get_topo("definitely_not_a_real_topo_zzz")


def test_unknown_topology_suggests_bundled_and_rcsr_names(cached_rcsr):
    database = pormake.Database()

    with pytest.raises(TopologyNotFoundError, match=r"Did you mean: .*hcb"):
        database.get_topology("hcbb")
    with pytest.raises(TopologyNotFoundError, match=r"Did you mean: .*pcu"):
        database.get_topology("pcuu")


def test_offline_error_still_suggests_bundled_names():
    with pytest.raises(RcsrOfflineError) as caught:
        pormake.Database().get_topology("pcuu")

    assert any("pcu" in note for note in caught.value.__notes__)


def test_unknown_topology_carries_the_suggestion_on_its_own(cached_rcsr):
    """Programs that write their own message need no second lookup."""
    with pytest.raises(TopologyNotFoundError) as caught:
        pormake.Database().get_topology("hcbb")

    assert caught.value.suggestion.startswith(" Did you mean: ")
    assert "hcb" in caught.value.suggestion
    assert str(caught.value).endswith(caught.value.suggestion)


def test_threads_share_one_rcsr_client(cached_rcsr, monkeypatch):
    """Two clients would download the same files twice."""
    created = []

    class SlowClient(RcsrClient):
        def __init__(self):
            time.sleep(0.05)
            created.append(self)
            super().__init__()

    monkeypatch.setattr(pormake.database, "RcsrClient", SlowClient)
    database = pormake.Database()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: database.rcsr_topology_list, range(4)))
    assert len(created) == 1


def test_database_can_be_sent_to_another_process(cached_rcsr):
    """Generators hand it to the workers of a pool."""
    database = pormake.Database()
    assert database.rcsr_topology_list == ["hcb"]
    assert pickle.loads(pickle.dumps(database)).topo_dir == database.topo_dir


def test_download_disabled_never_consults_rcsr(cached_rcsr, built_from):
    with pytest.raises(TopologyNotFoundError, match="no topology 'hcb'"):
        pormake.Database(download=False).get_topology("hcb")
    assert built_from == []


def test_unbundled_topology_is_built_from_rcsr(cached_rcsr, built_from):
    assert pormake.Database().get_topology("hcb") == "topology of hcb"
    assert [net.periodicity for net in built_from] == [2]


def test_copies_reach_nets_from_files_and_from_rcsr(cached_rcsr, topo_dir):
    """Both ways of loading a net accept the number of copies."""
    database = pormake.Database(topo_dir=topo_dir)
    for name in ("pcu", "hcb"):
        assert database.get_topo(name, copies=1).net.copies == 1
        with pytest.raises(NetConnectivityError, match="not 2"):
            database.get_topo(name, copies=2)


def test_file_in_topo_dir_wins_over_rcsr(offline_cache, topo_dir, built_from):
    database = pormake.Database(topo_dir=topo_dir)

    assert database.get_topology("pcu").name == "pcu"
    assert built_from == []


def test_custom_topo_dir_falls_back_to_rcsr(cached_rcsr, topo_dir, built_from):
    database = pormake.Database(topo_dir=topo_dir)

    assert database.get_topology("hcb") == "topology of hcb"


def test_loading_writes_nothing_into_topo_dir(topo_dir):
    database = pormake.Database(topo_dir=topo_dir)

    database.get_topology("pcu")

    assert [p.name for p in topo_dir.iterdir()] == ["pcu.cgd"]


def test_pickle_next_to_the_net_is_ignored(topo_dir):
    (topo_dir / "pcu.pickle").write_bytes(pickle.dumps("stale"))

    topology = pormake.Database(topo_dir=topo_dir).get_topology("pcu")

    assert isinstance(topology, pormake.Topology)


def test_serialize_only_warns(topo_dir):
    database = pormake.Database(topo_dir=topo_dir)

    with pytest.warns(DeprecationWarning, match="serialize"):
        database.serialize()

    assert [p.name for p in topo_dir.iterdir()] == ["pcu.cgd"]


def test_get_topology_does_not_warn(database):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        database.get_topology("pcu")


@pytest.mark.parametrize(
    "name",
    ["../outside", "..", "sub/pcu", "sub\\pcu", "/pcu", "C:pcu", "", "a\0b"],
)
def test_topology_name_cannot_leave_topo_dir(topo_dir, built_from, name):
    shutil.copy(topo_dir / "pcu.cgd", topo_dir.parent / "outside.cgd")
    (topo_dir / "sub").mkdir()
    shutil.copy(topo_dir / "pcu.cgd", topo_dir / "sub")
    database = pormake.Database(topo_dir=topo_dir)

    with pytest.raises(ValueError, match="name"):
        database.get_topology(name)


@pytest.mark.parametrize(
    "name",
    [
        "lcw_component_3",
        "mtn-e-a",
        pytest.param(
            "srs-c**",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="is no name of a file there"
            ),
        ),
    ],
)
def test_names_with_punctuation_are_accepted(topo_dir, name):
    shutil.copy(topo_dir / "pcu.cgd", topo_dir / f"{name}.cgd")
    database = pormake.Database(topo_dir=topo_dir, download=False)

    assert isinstance(database.get_topology(name), pormake.Topology)


def test_load_error_names_the_file(topo_dir):
    (topo_dir / "broken.cgd").write_text("not a net\n")
    database = pormake.Database(topo_dir=topo_dir)

    with pytest.raises(Exception) as caught:
        database.get_topology("broken")

    assert any("broken.cgd" in note for note in caught.value.__notes__)


@pytest.mark.parametrize("argument", ["topo_dir", "bb_dir"])
def test_missing_directory_raises(tmp_path, argument):
    with pytest.raises(FileNotFoundError, match="nowhere"):
        pormake.Database(**{argument: tmp_path / "nowhere"})


def test_bb_list_is_sorted_and_contains_known(database):
    names = database.bb_list
    assert names == sorted(names) == database.building_block_list
    assert "N10" in names
    assert "E41" in names


def test_topo_list_is_sorted_and_contains_known(database):
    names = database.topo_list
    assert names == sorted(names) == database.topology_list
    assert "tbo" in names
    assert "pcu" in names


def test_rcsr_topology_list(cached_rcsr):
    assert pormake.Database().rcsr_topology_list == ["hcb"]


class TestGivenRcsrFiles:
    """Files of RCSR that a program hands over instead of a download."""

    @pytest.fixture(autouse=True)
    def no_network_and_no_place_for_a_cache(self, monkeypatch, tmp_path):
        """Fail when either is touched, although both are allowed."""

        def refuse(*args, **kwargs):
            raise AssertionError("this must not be used")

        monkeypatch.delenv("PORMAKE_OFFLINE")
        monkeypatch.setenv("PORMAKE_CACHE_DIR", str(tmp_path / "none"))
        monkeypatch.setattr(socket, "getaddrinfo", refuse)
        monkeypatch.setattr(pormake.nets.rcsr, "_default_cache_dir", refuse)
        yield
        assert not (tmp_path / "none").exists()

    @pytest.mark.parametrize("download", [True, False])
    def test_text_path_and_name_of_a_path_are_the_same(self, download):
        """Whatever is given, the net is that of a cached file."""
        path = RCSR / "2dall.txt"
        expected = RcsrClient(cache_dir=RCSR, offline=True).get("hcb")
        for files in (path, str(path), path.read_text(), [path.read_text()]):
            database = pormake.Database(download=download, rcsr_files=files)
            topology = database.get_topology("hcb")
            assert topology.net == expected
            assert topology.n_slots == 5

    def test_the_content_tells_which_file_it_is(self, tmp_path):
        """Browsers rename downloads, and the order is easily mixed up."""
        given = []
        for k, name in enumerate(["1dall.txt", "3dall.txt", "2dall.txt"]):
            given.append(tmp_path / f"download ({k})")
            shutil.copy(RCSR / name, given[-1])
        database = pormake.Database(rcsr_files=given)
        whole = RcsrClient(cache_dir=RCSR, offline=True)
        assert database.rcsr_topology_list == whole.names()
        for name, periodicity in [("dmp-c", 3), ("hcb", 2), ("qbb", 1)]:
            assert database.get_topology(name).periodicity == periodicity

    def test_bundled_files_win(self, topo_dir):
        """Their slots are fixed, those of RCSR may change."""
        record = HCB.replace("hcb", "pcu")
        database = pormake.Database(topo_dir=topo_dir, rcsr_files=record)
        assert database.rcsr_topology_list == ["pcu"]
        assert database.get_topology("pcu").periodicity == 3

    def test_other_files_are_not_fetched(self):
        """The message tells what was searched."""
        database = pormake.Database(rcsr_files=HCB)
        with pytest.raises(TopologyNotFoundError) as caught:
            database.get_topology("hcbb")
        message = str(caught.value)
        assert "or in the given files of RCSR (2dall.txt)." in message
        assert "Did you mean: hcb" in message

    def test_there_is_nothing_to_update(self):
        with pytest.raises(RcsrOfflineError, match="given as files"):
            pormake.Database(rcsr_files=HCB).update_topologies()

    def test_nets_are_identified_with_them(self):
        """What was not given is mentioned, or it would pass for searched."""
        layers = pormake.Database(rcsr_files=RCSR / "2dall.txt")
        graph = graph_from_topology(layers.get_topology("hcb"))
        assert "hcb" in identify(graph, layers).names
        nets = pormake.Database(rcsr_files=RCSR / "3dall.txt")
        found = identify(graph, nets)
        assert "hcb" not in found.names
        assert any("2dall.txt is not among" in note for note in found.notes)

    def test_the_database_can_still_be_sent_to_another_process(self):
        database = pormake.Database(rcsr_files=HCB)
        copy = pickle.loads(pickle.dumps(database))
        assert copy.get_topology("hcb").name == "hcb"

    @pytest.mark.parametrize("mark", ["", "\ufeff"])
    @pytest.mark.parametrize("end_of_line", ["\n", "\r\n"])
    def test_a_file_saved_by_an_editor_keeps_all_nets(
        self, tmp_path, mark, end_of_line
    ):
        """Such a mark hid the first record."""
        text = mark + HCB.replace("\n", end_of_line)
        path = tmp_path / "saved.txt"
        path.write_bytes(text.encode())
        for files in (text, path):
            database = pormake.Database(rcsr_files=files)
            assert database.rcsr_topology_list == ["hcb"]

    @pytest.mark.parametrize(
        "text, reason",
        [
            ("<html>\n<h1>404: Not Found</h1>\n</html>\n", "no end marker"),
            ("", "no end marker"),
            (HCB[:-10], "no end marker"),
            ("CRYSTAL\n  NAME pcu\nEND\n", "no end marker"),
            ("start\n-1\n", "no readable net"),
            ("start\n1\nodd\n0\nstart\n-1\n", "no readable net"),
        ],
    )
    def test_other_files_are_refused(self, tmp_path, text, reason):
        """The message names the file and says what is expected."""
        path = tmp_path / "wrong.txt"
        path.write_text(text)
        for files, name in ((text, "the given text"), (path, "wrong.txt")):
            with pytest.raises(NetFormatError, match=reason) as caught:
                pormake.Database(rcsr_files=files)
            assert name in str(caught.value)
            assert "3dall.txt, 2dall.txt or 1dall.txt" in str(caught.value)

    def test_the_same_file_twice_is_an_error(self):
        """Silently, one of two versions would be lost."""
        with pytest.raises(ValueError, match=r"2dall\.txt of RCSR was given"):
            pormake.Database(rcsr_files=[HCB, RCSR / "2dall.txt"])

    def test_a_missing_file_is_named(self, tmp_path):
        with pytest.raises(FileNotFoundError, match=r"3dall\.txt"):
            pormake.Database(rcsr_files=tmp_path / "3dall.txt")


class TestFindTopologies:
    """Whoever has blocks asks first which nets take them."""

    @staticmethod
    def names(database, *arguments, **options):
        found = database.find_topologies(*arguments, **options)
        return [net.name for net in found]

    def test_simple_nets_come_first(self, database):
        """The nets of well-known materials are at the top of the list."""
        for numbers, name, n_first in [
            (6, "pcu", 6),
            ([3, 4], "tbo", 5),
            (4, "dia", 5),
            ([12], "fcu", 3),
            ([4, 8], "csq", 4),
        ]:
            assert name in self.names(database, numbers)[:n_first]

    def test_every_node_has_one_of_the_numbers(self, database):
        found = database.find_topologies([4, 4])
        assert found
        for net in found:
            assert set(net.coordination_numbers) == {4}
            assert len(net.coordination_numbers) >= 2
        # One kind of block can go on nodes of several types.
        assert {net.name for net in found} < set(self.names(database, 4))

    def test_the_numbers_are_those_of_the_topology(self, database):
        """The file is read without building the net, so compare the two."""
        for net in database.find_topologies([3, 4])[::40]:
            topology = database.get_topology(net.name)
            assert topology.unique_cn.tolist() == [*net.coordination_numbers]
            assert topology.periodicity == net.periodicity

    def test_nets_of_rcsr_are_found_as_well(self, topo_dir):
        database = pormake.Database(topo_dir=topo_dir, rcsr_files=HCB)
        [hcb] = database.find_topologies(3)
        # Its record does not list the edges.
        assert (hcb.name, hcb.n_edge_types, hcb.periodicity) == ("hcb", 1, 2)
        assert self.names(database, 3, periodicity=2) == ["hcb"]
        assert self.names(database, 3, periodicity=3) == []
        assert "pcu" in self.names(database, 6)

    @pytest.mark.parametrize(("old", "name"), BUNDLED_TWICE)
    def test_a_net_with_two_names_is_found_once(self, database, old, name):
        """Scripts load it by both, but who looks for a net needs only one."""
        net = database.get_topology(old)
        assert is_net(graph_from_topology(net), name, database)
        found = self.names(database, net.unique_cn.tolist())
        assert name in found
        assert old not in found

    def test_an_old_name_stays_where_the_other_is_missing(self, database):
        """RCSR has it as mhq-z, which does not come with PORMAKE."""
        assert "mhq" in self.names(database, [3, 4])

    def test_a_net_of_ones_own_keeps_an_old_name(self, database, topo_dir):
        """Only its name is that of a net with two names."""
        shutil.copy(database.topo_dir / "raa.cgd", topo_dir)
        text = (topo_dir / "pcu.cgd").read_text()
        (topo_dir / "raf.cgd").write_text(text.replace("pcu", "raf"))
        assert "raf" in self.names(pormake.Database(topo_dir=topo_dir), 6)

    def test_a_warning_tells_what_was_not_searched(self, database, caplog):
        """Without network, layers would seem not to exist."""
        assert "hcb" not in self.names(database, 3)
        assert "Not all nets of RCSR are searched" in caplog.text
        caplog.clear()
        self.names(pormake.Database(download=False), 3)
        assert not caplog.messages

    def test_a_file_that_cannot_be_read_does_not_matter(self, topo_dir, caplog):
        database = pormake.Database(topo_dir=topo_dir, download=False)
        assert "pcu" in self.names(database, 6)
        (topo_dir / "broken.cgd").write_text("CRYSTAL")
        for _ in range(2):
            caplog.clear()
            assert "pcu" in self.names(database, 6)
            assert "broken.cgd is skipped" in caplog.text

    def test_a_record_that_contradicts_itself_is_left_out(self):
        """Such nets do not load, so nobody could build on them."""
        node = NetNode("V1", 3, (1 / 3, 2 / 3, 0.0))
        cell = (1.0, 1.0, 10.0, 90.0, 90.0, 120.0)
        good = NetDescription("good", "P6/mmm", cell, (node,), (), 2)
        bad = replace(
            good, name="bad", nodes=(replace(node, coordination_number=5),)
        )
        assert [n.name for n in search({"bad": bad, "good": good}, [3])] == [
            "good"
        ]
        assert search({"bad": bad}, [5]) == []

    @pytest.mark.parametrize(
        ("numbers", "options"),
        [
            ([], {}),
            (0, {}),
            ([3, -1], {}),
            ([2.5], {}),
            (6, {"periodicity": 4}),
        ],
    )
    def test_what_makes_no_sense_is_refused(self, database, numbers, options):
        with pytest.raises(ValueError, match="must be"):
            database.find_topologies(numbers, **options)

    def test_a_number_may_come_from_numpy(self, database):
        found = database.find_topologies(np.int64(6))
        assert found == database.find_topologies(6)
        with pytest.raises(TypeError):
            database.find_topologies(2.5)


def test_wrong_name_of_a_single_atom_lists_the_coordinations(database):
    """The names of other files are no help for it."""
    with pytest.raises(KeyError) as caught:
        database.get_bb("N_octahedron_Fe")
    assert "octahedral" in str(caught.value)
    assert "Did you mean" not in str(caught.value)
    with pytest.raises(KeyError, match="radius of Bk is not known"):
        database.get_bb("N_octahedral_Bk")
    # Names of another form still get similar ones.
    with pytest.raises(KeyError, match="Did you mean"):
        database.get_bb("N_tetrahedral-Zn")


class TestEndlessBlocks:
    """Rods, sheets and their linkers are found by name like other blocks."""

    @pytest.mark.parametrize("name", ["Zn-MOF-74", "Zn2-bdc2", "dabco", "R1"])
    def test_bundled_ones(self, database, name):
        block = database.get_bb(name)
        assert type(block) is type(load_periodic_block(name))
        assert block.atoms == load_periodic_block(name).atoms

    def test_own_files(self, tmp_path):
        """A rod in the folder of the user is recognized by its lattice."""
        load_periodic_block("Al-MIL-53").write(tmp_path / "my-rod.xyz")
        rod = pormake.Database(bb_dir=tmp_path).get_bb("my-rod")
        assert isinstance(rod, pormake.PeriodicBlock)
        assert rod.periodicity == 1

    def test_misspelled_names(self, database):
        with pytest.raises(BuildingBlockNotFoundError, match="Al-MIL-53"):
            database.get_bb("Al-MIL53")

    def test_names_that_were_taken_out(self, database):
        """The error says what was wrong and which block is right."""
        with pytest.raises(BuildingBlockNotFoundError, match="Use 'R13'"):
            database.get_bb("R55")
        with pytest.raises(BuildingBlockNotFoundError, match="O-O of"):
            database.get_bb("R664")


@pytest.mark.parametrize("error", [ValueError("bad vertex"), OSError()])
def test_a_skipped_file_keeps_the_reason_even_without_a_message(
    error, monkeypatch, tmp_path
):
    """A reader may report only the kind of failure."""

    def fail(path):
        """Simulate a parser or file error."""
        raise error

    monkeypatch.setattr(net_search, "read_cgd_nets", fail)
    reason = net_search._read(tmp_path / "broken.cgd")
    assert reason == (
        "bad vertex" if isinstance(error, ValueError) else "OSError"
    )
