import pytest


@pytest.mark.parametrize(
    ("linker", "a"),
    # Cavka et al., J. Am. Chem. Soc. 2008, 130, 13850.
    [("E14", 20.700), ("E34", 27.094)],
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
        [a, a, a, 90, 90, 90], rel=1e-2
    )
