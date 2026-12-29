"""Choices for packing a finished structure, and the builds that are kept."""

import dataclasses

import pytest

from pormake.packing.packing import STACKINGS
from pormake.web import kept
from pormake.web.kept import Kept, key_of
from pormake.web.messages import SelectionError
from pormake.web.packings import Packing


@pytest.mark.parametrize(
    ("choices", "expected"),
    [
        ({"stacking": "upright"}, "must be one of eclipsed"),
        ({"stacking": "abc", "slip": 2.0}, "only for layers that are inclined"),
        ({"stacking": "eclipsed", "slip": 1.7}, "only for layers that are"),
        ({"direction": 0.0}, "only for layers that are inclined"),
        ({"spacing": 3.4}, "also choose how they are stacked"),
        ({"inverted": True}, "at least 2 nets"),
        ({"stacking": "abc", "nets": 2}, "cannot be combined in one structure"),
    ],
)
def test_choices_that_would_do_nothing_are_refused(choices, expected):
    with pytest.raises(SelectionError, match=expected):
        Packing(**choices)


@pytest.mark.parametrize(
    ("choices", "name", "call"),
    [
        (
            {"stacking": "abc"},
            "abc",
            'pm.stack_layers(framework, "abc")',
        ),
        (
            {
                "stacking": "inclined",
                "slip": 2.0,
                "direction": -30.123456789,
                "spacing": 3.46,
            },
            "inclined-3.46A",
            'pm.stack_layers(framework, "inclined", slip=2, '
            "direction=-30.123456789, spacing=3.46)",
        ),
        (
            {"nets": 3, "inverted": True},
            "3-inverted-nets",
            "pm.interpenetrate(framework, 3, inverted=True)",
        ),
    ],
)
def test_choices_show_in_the_name_and_the_code(choices, name, call):
    packing = Packing(**choices)
    assert packing
    assert (packing.describe(), packing.call()) == (name, call)


def test_nothing_happens_by_default():
    assert not Packing()
    assert Packing().most_copies == 1


@pytest.mark.parametrize("stacking", STACKINGS)
def test_the_number_of_layers_is_known_before(stacking):
    """The size of a structure is checked before it is built."""
    n_layers = 2 if stacking in ("serrated", "staggered") else 1
    assert Packing(stacking=stacking).most_copies == n_layers


def test_only_the_packing_leaves_the_build_as_it_is():
    """A request with anything else changed needs a build of its own."""
    body = {"topology": "pcu", "nodes": {"0": "N16"}, "gap": 3.4}
    packing = {f.name: 1 for f in dataclasses.fields(Packing)}
    assert key_of(body | packing | {"taken": ["a"]}) == key_of(body)
    assert key_of(dict(reversed(body.items()))) == key_of(body)
    a, b = {"0": "N16", "1": "N9"}, {"1": "N9", "0": "N16"}
    assert key_of({"nodes": a}) == key_of({"nodes": b})
    assert key_of({"nodes": a}) != key_of({"nodes": {"0": "N9", "1": "N16"}})
    for change in (
        {"topology": "dia"},
        {"nodes": {"0": "N9"}},
        {"gap": 3.5},
        {"uploads": {"N16.xyz": ""}},
        {"removed": [1]},
    ):
        assert key_of(body | change) != key_of(body)


def test_the_builds_kept_do_not_pile_up(monkeypatch):
    """The one that was used the longest ago goes first."""
    monkeypatch.setattr(kept, "_MAX_BUILDS", 2)
    monkeypatch.setattr(kept, "_MAX_BYTES", 10)
    builds = Kept()
    builds.put("a", b"123")
    builds.put("b", b"123")
    assert builds.get("a") == b"123"
    builds.put("c", b"123")
    assert [builds.get(key) for key in "abc"] == [b"123", None, b"123"]
    builds.put("large", b"x" * 11)
    assert [builds.get(key) for key in ("a", "c", "large")] == [None] * 3
    builds.put("a", b"123")
    builds.clear()
    assert builds.get("a") is None
