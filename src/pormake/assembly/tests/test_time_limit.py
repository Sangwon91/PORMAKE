"""Searches that take no limit of their own end when the time is over."""

import time

import pytest
import scipy.sparse

import pormake as pm
from pormake.assembly.block_images import Shapes
from pormake.assembly.joint_symmetry import Symmetry
from pormake.assembly.rigid_blocks import RigidBlocks
from pormake.platform.time_limit import TimeIsOver, check_time, until

from .settling_tools import build, joined_blocks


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


def test_every_long_step_of_settling_looks_at_the_clock():
    """In a large cell each of them takes seconds."""
    structure = joined_blocks(build("qtz", "N_tetrahedral_Zn", "E_imidazolate"))
    model = RigidBlocks(*structure)
    symmetry, shapes = Symmetry(model), Shapes(model)
    action = symmetry.action(symmetry.full.members, model.placed.cell)
    motions = scipy.sparse.identity(model.n_motions, format="csr")
    for step in (
        lambda: model.relax(model.placed),
        lambda: model.softest_motion(model.placed, motions),
        lambda: shapes.compare(action, model.placed),
    ):
        with pytest.raises(TimeIsOver), until(time.monotonic() - 1):
            step()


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
