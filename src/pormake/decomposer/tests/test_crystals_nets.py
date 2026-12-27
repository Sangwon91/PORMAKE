"""Crystals from the literature have the nets that were published for them."""

import functools

import pytest

from .reference_crystals import ANSWERS, FOLDER, crystals
from .reference_crystals import taken_apart as shared

_CONVENTIONS = {
    "single-node": "single-node",
    "all-node": "all-node",
    "points-of-extension": "points-of-extension",
    "rod, points of extension": "points-of-extension",
    "older, rod as a simple helix": "points-of-extension",
}
_EXPECTED_FAILURES = {
    ("NU-1000", "all-node"): "pyrene is one branch point with four arms here, "
    "as every system of fused rings; xly divides it into two halves",
    ("CPO-27-Mg", "rod, points of extension"): "msf counts the phenol oxygen "
    "as a point of extension, too; etb is the older name without it",
}


@functools.lru_cache(maxsize=8)
def taken_apart(*args):
    """Return parts of its own, as they keep the names that are found here."""
    return shared.__wrapped__(*args)


def published(names=None):
    """Return parameters for every published name of a net."""
    parameters = []
    for parameter in crystals(names):
        (name,) = parameter.values
        for source, answer in ANSWERS[name]["net"].items():
            if source not in _CONVENTIONS:
                continue
            marks = list(parameter.marks)
            if (name, source) in _EXPECTED_FAILURES:
                reason = _EXPECTED_FAILURES[name, source]
                marks.append(pytest.mark.xfail(reason=reason, strict=True))
            parameters.append(
                pytest.param(name, source, answer["net"], marks=marks)
            )
    return parameters


@pytest.fixture(autouse=True)
def bpq(tmp_path_factory, layer_cache, monkeypatch):
    """Let RCSR consist of those of these nets that are not bundled."""
    cache = tmp_path_factory.mktemp("bpq")
    data = FOLDER.parent / "rcsr" / "bpq.txt"
    (cache / "3dall.txt").write_text(data.read_text() + "start\n-1\n")
    for name in ("2dall.txt", "1dall.txt"):
        (cache / name).write_text((layer_cache / name).read_text())
    monkeypatch.setenv("PORMAKE_CACHE_DIR", str(cache))


@pytest.mark.parametrize(("name", "source", "net"), published())
def test_net(name, source, net):
    convention = _CONVENTIONS[source]
    if convention == "points-of-extension":
        found = taken_apart(name).nets()[convention]
    else:
        found = taken_apart(name, convention).net
    assert net in found.names


@pytest.mark.parametrize("name", crystals())
def test_number_of_nets(name):
    expected = ANSWERS[name]["interpenetrating_nets"]["number"]
    assert taken_apart(name).n_frameworks == expected
