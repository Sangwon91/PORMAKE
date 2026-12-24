"""Searches that take no limit of their own end when the time is over."""

import time

import pytest

import pormake as pm
from pormake.time_limit import TimeIsOver, check_time, until


def test_nothing_happens_before_the_time_is_over():
    check_time()
    with until(time.monotonic() + 60):
        check_time()


def test_the_limit_ends_with_its_block():
    with pytest.raises(TimeIsOver), until(time.monotonic() - 1):
        check_time()
    check_time()


def test_an_inner_limit_cannot_give_more_time():
    with (
        pytest.raises(TimeIsOver),
        until(time.monotonic() - 1),
        until(time.monotonic() + 60),
    ):
        check_time()


def test_blocks_stop_settling_when_the_time_is_over(database):
    """Everything before that is short and goes on."""
    net = database.get_topo("sod")
    nodes = {0: database.get_bb("N_tetrahedral_Zn")}
    linkers = {(0, 0): database.get_bb("E_imidazolate")}
    builder = pm.Builder()
    with until(time.monotonic() - 1):
        builder.build_by_type(net, nodes, linkers, settle=False)
        with pytest.raises(TimeIsOver):
            builder.build_by_type(net, nodes, linkers)
