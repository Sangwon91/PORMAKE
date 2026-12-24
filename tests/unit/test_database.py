import pickle
import shutil
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest

import pormake
from pormake.net import NetConnectivityError
from pormake.rcsr import RcsrClient, RcsrOfflineError, TopologyNotFoundError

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


@pytest.mark.parametrize("name", ["lcw_component_3", "mtn-e-a", "srs-c**"])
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
