"""Which known net a file holds, as the page says it."""

import functools
import io
import json
import time
from wsgiref.util import setup_testing_defaults

import pytest

import pormake
from pormake.web import identity
from pormake.web.app import Application, Limits

#: Three or five diamond nets, which the file leaves open.
DIAMONDS = """CRYSTAL
  NAME mine
  GROUP I41/amd:2
  CELL 1.633 1.633 0.4619 90 90 90
  NODE V1 4 0 0.75 0.125
  EDGE_CENTER 0.5 0 0
END
"""
#: Sheets of squares, each with chains next to it. It has no name.
UNKNOWN = """CRYSTAL
  NAME mine
  GROUP P1
  CELL 1 3 3 90 90 90
  NODE 1 5 0.0 0.0 0.0
  NODE 2 3 0.0 0.4 0.1
  EDGE 1 0.0 0.4 0.1
  EDGE 1 1.0 0.0 0.0
  EDGE 1 0.0 0.0 1.0
  EDGE 2 1.0 0.4 0.1
END
"""


@pytest.fixture(scope="module")
def ask(app):
    """Return a function that asks which net a file holds."""
    return functools.partial(request, app)


def request(app, text, **options):
    """Send the text of a file and return the last line of the answer."""
    body = {"topology": "mine.cgd", "uploads": {"mine.cgd": text}} | options
    data = json.dumps(body).encode()
    environ = {
        "REQUEST_METHOD": "POST",
        "PATH_INFO": "/api/topologies/identity",
        "HTTP_HOST": "localhost",
        "HTTP_X_PORMAKE": "1",
        "CONTENT_TYPE": "application/json",
        "CONTENT_LENGTH": str(len(data)),
        "wsgi.input": io.BytesIO(data),
    }
    setup_testing_defaults(environ)
    lines = b"".join(app(environ, lambda *args: None)).splitlines()
    return json.loads(lines[-1])


def test_known_net_is_named(ask, database, tmp_path):
    """The names do not depend on what the file calls the net."""
    path = tmp_path / "net.cgd"
    database.get_topology("tbo").write_cgd(path)
    answer = ask(path.read_text())
    [piece] = answer["pieces"]
    assert piece["names"][0] == "tbo"
    assert piece["count"] == 1
    assert answer["rcsr"]


def test_separate_nets_are_counted(ask):
    """An interpenetrated net is several of a known one."""
    [piece] = ask(DIAMONDS, copies=3)["pieces"]
    assert (piece["names"][0], piece["count"]) == ("dia", 3)


def test_unknown_net_has_no_name(ask):
    """That is an answer, too."""
    [piece] = ask(UNKNOWN)["pieces"]
    assert piece == {"count": 1, "names": [], "undecided": []}


def test_nets_of_rcsr_may_be_missing(monkeypatch, tmp_path):
    """The bundled nets are compared all the same."""
    monkeypatch.setenv("PORMAKE_CACHE_DIR", str(tmp_path))
    known = identity.known_nets(pormake.Database())
    assert not known.download
    answer = identity.describe_identity(known.get_topology("pcu"), known)
    assert not answer["rcsr"]
    assert answer["pieces"][0]["names"][0] == "pcu"


def endless(*args):
    """Stand in for a comparison that takes too long."""
    time.sleep(60)


def test_comparison_has_limits(monkeypatch):
    """A net that is hard to compare does not keep the computer busy."""
    monkeypatch.setattr("pormake.web.app.describe_identity", endless)
    app = Application(limits=Limits(seconds=1))
    # Opening the net has the same limit, too short for a busy computer.
    monkeypatch.setattr(app._catalog._runner, "_max_seconds", 60)
    answer = request(app, DIAMONDS, copies=3)
    assert "The comparison was stopped after 1 seconds" in answer["error"]
