import pytest


@pytest.mark.parametrize(
    ("linker", "a"),
    # Crystallography Open Database, entries 4512072 and 4512073 (100 K).
    [("E14", 20.747), ("E34", 26.881)],
    ids=["UiO-66", "UiO-67"],
)
def test_uio_cell_is_cubic_like_the_experiment(database, builder, linker, a):
    fcu = database.get_topo("fcu")
    edge_bbs = {
        tuple(edge): database.get_bb(linker) for edge in fcu.unique_edge_types
    }
    framework = builder.build_by_type(
        fcu, {0: database.get_bb("N419")}, edge_bbs
    )
    assert framework.atoms.cell.cellpar() == pytest.approx(
        [a, a, a, 90, 90, 90], rel=3e-3
    )
