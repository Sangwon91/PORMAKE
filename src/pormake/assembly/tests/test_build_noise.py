"""Small errors on the way do not change a structure.

Computers differ by about 1e-5 angstrom in the scaled net. Where a choice depends
on such a digit, one structure becomes two, and nobody can compare results.
"""

import numpy as np
import pytest

from pormake.assembly import scaler

# Mean error of the fractional coordinates, which are multiplied by a cell of
# 20 to 60 angstrom, and of the cell itself (angstrom).
ERROR = 1e-6

CASES = [
    # Many crowded linkers that have to make room for each other.
    ("reo", ["N21"], "E_benzimidazolate"),
    ("bct", ["N663"], "E185"),
    ("reo", ["N370"], "E34"),
    # A twist without any overlap costs more than one with a little.
    ("stp", ["N500", "N354"], "E_benzimidazolate"),
]


@pytest.mark.parametrize(("net", "nodes", "linker"), CASES)
def test_errors_of_the_scaled_net_move_no_atom(
    builder, database, monkeypatch, net, nodes, linker
):
    topology = database.get_topo(net)
    node_bbs = {t: database.get_bb(name) for t, name in enumerate(nodes)}
    edge_bbs = {
        tuple(types): database.get_bb(linker)
        for types in topology.unique_edge_types.tolist()
    }

    def build():
        # The errors would grow while blocks settle, but not into something else.
        return builder.build_by_type(
            topology, node_bbs, edge_bbs, settle=False
        ).atoms

    expected = build()
    resize = scaler._resize
    for seed in range(1, 5):
        rng = np.random.default_rng(seed)

        def disturb(topology, edges, positions, cell, rng=rng):
            positions = positions + ERROR * rng.normal(size=positions.shape)
            cell = cell + ERROR * rng.normal(size=(3, 3))
            return resize(topology, edges, positions, cell)

        with monkeypatch.context() as patch:
            patch.setattr(scaler, "_resize", disturb)
            found = build()
        moved = np.linalg.solve(
            expected.cell[:].T, (found.positions - expected.positions).T
        ).T
        moved = (moved - np.rint(moved)) @ expected.cell[:]
        assert np.linalg.norm(moved, axis=1).max() < 0.05
