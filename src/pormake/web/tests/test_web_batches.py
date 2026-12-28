"""Many structures at once: every combination is built or explained."""

import csv
import functools
import io
import json
import time
import zipfile
from wsgiref.util import setup_testing_defaults

import pytest

from pormake.web import batches
from pormake.web.app import Application, Limits
from pormake.web.combinations import Combinations
from pormake.web.nets import Net
from pormake.web.selection import Selection

from .cif_tools import assert_same_file
from .test_web_code import CROSSED, TWO_ARMS

#: On a net of three- and four-connected nodes; N16 has six points.
TBO = {
    "topology": "tbo",
    "nodes": {"0": ["N10", "N16"], "1": ["N409"]},
    "edges": {"0-1": ["", "E41"]},
}


@pytest.fixture
def client(app):
    """Return a function that sends a request to the page."""
    return functools.partial(request, app)


def request(app, path, body=None):
    """Send a request to an application and return the whole answer."""
    data = json.dumps(body).encode()
    environ = {
        "REQUEST_METHOD": "GET" if body is None else "POST",
        "PATH_INFO": path,
        "HTTP_HOST": "localhost",
        "HTTP_X_PORMAKE": "1",
        "CONTENT_TYPE": "application/json",
        "CONTENT_LENGTH": str(len(data)),
        "wsgi.input": io.BytesIO(data),
    }
    setup_testing_defaults(environ)
    return b"".join(app(environ, lambda *args: None))


def finish(client, order):
    """Build a batch; return its description, outcomes and end."""
    batch_id = json.loads(client("/api/batches", order))["id"]
    return read(client(f"/api/batches/{batch_id}"))


def read(data):
    """Take the lines about a batch apart."""
    head, *rows, end = [json.loads(x) for x in data.splitlines() if x.strip()]
    return head, {row["number"]: row for row in rows}, end["end"]


def test_what_fails_does_not_stop_the_rest(client):
    """The table has a row for every combination and says what is wrong."""
    head, rows, end = finish(client, TBO)
    assert end == ""
    assert head["places"] == [["nodes", "0"], ["nodes", "1"], ["edges", "0-1"]]
    assert head["combinations"] == [
        ["tbo_N10_N409_none", "N10", "N409", ""],
        ["tbo_N10_N409_E41", "N10", "N409", "E41"],
        ["tbo_N16_N409_none", "N16", "N409", ""],
        ["tbo_N16_N409_E41", "N16", "N409", "E41"],
    ]
    assert sorted(rows) == [1, 2, 3, 4]
    assert rows[1]["n_atoms"] == 624
    assert rows[1]["max_rmsd"] < 0.1
    assert 0 <= rows[1]["joint_strain"] < 1
    assert rows[1]["density"] == pytest.approx(0.88, abs=0.02)  # as HKUST-1
    assert rows[1]["warnings"] == []
    for number in (3, 4):
        assert "N16 has 6 connection points" in rows[number]["error"]

    one = json.loads(client(f"/api/batches/{head['id']}/2"))
    alone = [
        json.loads(x)
        for x in client(
            "/api/builds",
            {
                "topology": "tbo",
                "nodes": {"0": "N10", "1": "N409"},
                "edges": {"0-1": "E41"},
            },
        ).splitlines()
        if x.strip()
    ][-1]
    assert one["title"] == "tbo_N10_N409_E41"
    assert_same_file(
        one["cif"].replace(one["title"], alone["title"]), alone["cif"]
    )


def test_results_can_be_saved_in_any_choice_and_order(client):
    """The archive holds what the table on the page shows."""
    head, _, _ = finish(client, TBO)
    path = f"/api/batches/{head['id']}"
    data = client(f"{path}/files", {"numbers": [2, 3, 99]})
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == ["structures.csv", "tbo_N10_N409_E41.cif"]
        table = archive.read("structures.csv").decode()
        cif = archive.read("tbo_N10_N409_E41.cif").decode()
    assert cif == json.loads(client(f"{path}/2"))["cif"]
    rows = list(csv.DictReader(io.StringIO(table)))
    assert [row["name"] for row in rows] == [
        "tbo_N10_N409_E41",
        "tbo_N16_N409_none",
    ]
    assert rows[0]["edge 0-1"] == "E41"
    assert int(rows[0]["n_atoms"]) > 624
    assert "6 connection points" in rows[1]["problem"]
    everything = json.loads(client(f"{path}/table", {}))["csv"]
    assert len(everything.splitlines()) == 5


@pytest.mark.parametrize(
    "order",
    [
        {
            "topology": "pcu",
            "nodes": {"0": ["N16", "N10"]},  # the latter fails
            "edges": {"0-0": ["", "E14"]},
            "slots": {"1": ["E1", ""], "4": ["N9"]},
            "supercell": "2x1x1",
            "accuracy": 5,
        },
        {
            "topology": "pcu",
            "nodes": {"0": ["N16", "N_octahedral_Fe"]},
            "edges": {"0-0": ["", "E14", "E41"]},  # nothing is drawn first
            "slots": {"1": ["E1"]},
            "supercell": "2x2x1",
            "removed": [1],
            "drawn": {"0-0": "30%"},
            "turns": {"5": [1, 0]},
            "cap": "F",
            "metal_cap": "methyl.xyz",
            "uploads": {
                "methyl.xyz": "5\n\nC 0 0 0\nH 0.363 1.028 0\n"
                "H 0.363 -0.514 0.89\nH 0.363 -0.514 -0.89\nX -0.75 0 0\n"
            },
        },
        {
            "topology": "pcu",
            "supercell": "2",
            "symmetry": "0.0",
            "nodes": {"0": ["N16", "N_octahedral_Fe"], "1": ["N16"]},
            # How many are drawn differs between the combinations.
            "edges": {"-1": ["E14"], "-2": ["", "E1"]},
            "drawn": {"-1": "15%", "-2": "15%"},
        },
        {
            "topology": "hcb",
            "nodes": {"0": ["Zn-dobpdc", "Al-MIL-53"]},  # the latter fails
            "edges": {"0-0": ["", "phenylene"]},
            "mirror": "forbid",
        },
        {
            "topology": "pcu",
            "nodes": {"0": ["N16"]},
            "edges": {"0-0": ["", "E14", "E41"]},  # no room without a linker
            "nets": 2,
        },
        {
            "topology": "crossed.cgd",
            "supercell": "2x1x1",
            "nodes": {"0": ["one.xyz", "two.xyz"]},
            "edges": {"-3": ["", "E14"]},
            "follows": {"nodes": {"1": 0}, "edges": {"-1": 0, "-2": 0}},
            "drawn": {"-3": "1"},
            "uploads": {
                "crossed.cgd": CROSSED,
                "one.xyz": TWO_ARMS,
                "two.xyz": TWO_ARMS.replace("Zn", "Mg"),
            },
            "endless": ["one.xyz", "two.xyz"],
        },
    ],
    ids=[
        "ordinary blocks and slots",
        "missing linkers",
        "a share of two classes",
        "rods",
        "nets",
        "rods on strands",
    ],
)
def test_code_builds_the_same_files(
    client, tmp_path, monkeypatch, capsys, order
):
    """Whoever goes on in Python gets the structures of the page."""
    code = json.loads(client("/api/batches/code", order))["code"]
    monkeypatch.chdir(tmp_path)
    for file, text in order.get("uploads", {}).items():
        (tmp_path / file).write_text(text)
    exec(compile(code, "code", "exec"), {})
    head, rows, _ = finish(client, order)
    built = {n for n, row in rows.items() if "error" not in row}
    assert built
    expected = {head["combinations"][n - 1][0]: n for n in built}
    assert {path.stem for path in tmp_path.glob("*.cif")} == set(expected)
    for title, number in expected.items():
        result = json.loads(client(f"/api/batches/{head['id']}/{number}"))
        [best] = result.get("arrangements", [result])
        assert_same_file((tmp_path / f"{title}.cif").read_text(), best["cif"])
    n_failed = len(rows) - len(built)
    assert capsys.readouterr().out.count(" failed: ") == n_failed


def test_batch_can_be_stopped_and_seen_again(monkeypatch):
    """A page that is loaded again finds what is finished."""
    client = functools.partial(request, Application())
    monkeypatch.setattr(batches, "build_each", slow_each)
    order = TBO | {"nodes": {"0": ["N10"], "1": ["N409", "N17", "N13"]}}
    batch_id = json.loads(client("/api/batches", order))["id"]
    answer = json.loads(client("/api/batches", order))
    assert "Other structures are being built" in answer["error"]
    rows = []
    while not rows:
        time.sleep(0.05)
        table = json.loads(client(f"/api/batches/{batch_id}/table", {}))["csv"]
        _, *rows = table.splitlines()
    client(f"/api/batches/{batch_id}/stop", {})
    _, rows, end = read(client(f"/api/batches/{batch_id}"))
    assert end == "stopped"
    assert 0 < len(rows) < 6


def slow_each(jobs, *args):
    """Yield an outcome from time to time."""
    for number, _ in jobs:
        time.sleep(0.4)
        yield {"number": number, "error": "It was too slow."}


def endless_second(jobs, *args):
    """Get stuck at the second structure."""
    for number, _ in jobs:
        if number == 2:
            time.sleep(60)
        yield {"number": number, "error": f"This was number {number}."}


def test_batch_goes_on_after_a_build_that_was_stopped(monkeypatch):
    """Only the structure that takes too long is lost."""
    monkeypatch.setattr(batches, "build_each", endless_second)
    app = Application(limits=Limits(seconds=3))
    _, rows, end = finish(functools.partial(request, app), TBO)
    assert end == ""
    assert [rows[n]["error"] for n in (1, 2, 3, 4)] == [
        "This was number 1.",
        "The build was stopped after 3 seconds. To allow more, start the "
        "page with 'pormake web --max-seconds'.",
        "This was number 3.",
        "This was number 4.",
    ]


def test_too_many_combinations_are_refused(client):
    """The number is known before anything is built."""
    blocks = [f"N{i}" for i in range(50)]
    order = {"topology": "tbo", "nodes": {"0": blocks, "1": blocks}}
    answer = json.loads(client("/api/batches", order))
    assert "2500 combinations. At most 2000" in answer["error"]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"nodes": {"0": ["N10"]}}, "Node type 1 of tbo needs"),
        ({"nodes": {"0": "N10"}}, "lists of names"),
        ({"nodes": {"0": []}}, "lists of names"),
        ({"edges": {"0-0": ["E1"]}}, "no edge type 0-0"),
        ({"edges": {"0-1": ["E1", "NOPE"]}}, "no building block called 'NOPE'"),
        ({"edges": {"0-1": ["mine.xyz"]}}, "was not sent"),
        ({"follows": {"edges": {"0-1": 7}}}, "can only follow a node type"),
    ],
)
def test_impossible_batches_are_explained(client, change, expected):
    """What is wrong with all combinations is said at once."""
    answer = json.loads(client("/api/batches", TBO | change))
    assert expected in answer["error"]


def test_batches_that_are_gone_are_explained(client):
    """The page may remember one of an earlier start of PORMAKE."""
    answer = json.loads(client("/api/batches/nope"))
    assert "Build them again" in answer["error"]


def test_titles_tell_all_combinations_apart():
    """Names that would be equal or too long get numbers."""
    selection = Selection(Net("a b.cgd"))
    combinations = Combinations(
        selection,
        nodes={0: ("x y.xyz", "x_y.xyz", "=z", "none")},
        edges={(0, 0): ("", "E1"), -1: ("E1 (mirror image)",)},
    )
    titles = [each.title() for each in combinations.iter_selections()]
    assert titles[0] == "a_b_x-y_none_E1-mirrored"
    assert len(set(titles)) == len(titles) == len(combinations) == 8
    many = Combinations(selection, slots=dict.fromkeys(range(200), ("N10",)))
    assert [each.title() for each in many.iter_selections()] == ["a_b_1"]


def test_table_starts_no_formula():
    """A spreadsheet runs what looks like one."""
    combinations = Combinations(
        Selection(Net("tbo")), nodes={0: ("=cmd()|x.xyz",)}
    )
    batch = batches.Batch(combinations, {})
    batch.add({"number": 1, "error": "=cmd()|x.xyz has 2 connection points"})
    batch.finish()
    [_, *row] = csv.reader(io.StringIO(batch.table()))
    assert not any(cell.startswith(("=", "+", "-", "@")) for cell in row[0])
    batch.discard()


@pytest.mark.parametrize("width", [15, 16, 17])
def test_the_longest_possible_batch_title_decides_for_every_file(width):
    """At most 120 characters fit, including the separators and net name."""
    long = "x" * width
    order = Combinations(
        Selection(Net("pcu")),
        nodes={0: ("A", long)},
        slots=dict.fromkeys(range(4), ("y" * 24,)),
    )
    titles = [each.title() for each in order.iter_selections()]
    if width > 16:
        assert titles == ["pcu_1", "pcu_2"]
    else:
        assert titles[0].startswith("pcu_A_")
        assert len(titles[1]) == 104 + width


def test_closing_batches_removes_all_their_structures():
    """Closing twice is safe even if one batch never finished."""
    book = batches.Batches(max_bytes=10**6, max_seconds=1, max_atoms=100)
    order = Combinations(Selection(Net("pcu")))
    pair = [batches.Batch(order, {}) for _ in range(2)]
    pair[0].finish()
    for batch in pair:
        book._batches[batch.id] = batch
        (batch.directory / "1.cif").write_text("data_pcu")
    book.close()
    book.close()
    for batch in pair:
        assert book.get(batch.id) is None
        assert not batch.directory.exists()
        assert batch.is_stopping


def test_the_size_limit_counts_all_rows_and_allows_an_exact_fit(monkeypatch):
    """Errors and successful results both use space on disk."""
    monkeypatch.setattr(batches, "_MAX_BATCH_BYTES", 100)
    batch = batches.Batch(Combinations(Selection(Net("pcu"))), {})
    try:
        batch.add({"number": 1, "bytes": 60, "error": "no fit"})
        batch.add({"number": 2, "bytes": 40})
        assert not batch.is_full
        batch.add({"number": 3, "bytes": 1})
        assert batch.is_full
    finally:
        batch.discard()
