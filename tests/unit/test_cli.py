"""The command line, run in this process."""

import os
import shutil
from pathlib import Path

import ase.io
import pytest

import pormake
from pormake import cli

BBS = Path(pormake.__file__).parent / "database" / "bbs"


@pytest.fixture(autouse=True)
def quiet_settings_are_undone(monkeypatch):
    """Undo the silencing of warnings that suits a process of its own."""
    monkeypatch.setattr(cli, "_show_only_warnings", lambda: None)


def fail(capsys, *args):
    """Run a command that must fail; return its one-line message."""
    assert cli.main(args) == 1
    message = capsys.readouterr().err.strip().splitlines()[-1]
    assert message.startswith("pormake: error: ")
    return message


def test_build_writes_a_cif_and_reports_it(tmp_path, capsys):
    """Blocks go to the types they are given for; files count as blocks."""
    block = tmp_path / "my node.xyz"
    shutil.copy(BBS / "N10.xyz", block)
    output = tmp_path / "out.cif"

    code = cli.main(
        ["build", "srs", "-n", f"0={block}", "-e", "0-0=E9", "-o", str(output)]
    )

    assert code == 0
    out = capsys.readouterr().out
    # 8 nodes of 9 atoms and 12 linkers of 18, X not counted.
    assert len(ase.io.read(output)) == 288
    assert "atoms: 288 " in out
    assert str(output.resolve()) in out
    assert "BuildingBlock: my node" in output.read_text()


def test_build_uses_the_supercell(tmp_path, capsys):
    """The cell is repeated before the blocks are placed."""
    output = str(tmp_path / "out.cif")
    args = ["build", "srs", "-n", "0=N10", "-o", output]

    cli.main([*args, "-s", "2x1x1"])

    assert "atoms: 144 " in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["tbx", "-n", "0=N10"], "'tbx'"),
        (["../tbo", "-n", "0=N10"], "invalid topology name"),
        (["tbo", "-n", "0=N10"], "Node type 1 of tbo needs a building block"),
        (["tbo", "-n", "0=N10", "-n", "1=N10"], "node type 1 needs 4"),
        (["tbo", "-n", "0=N10", "-n", "1=NOPE"], "called 'NOPE'"),
        (["tbo", "-n", "0=N10", "-n", "1=x/N409"], "called 'x/N409'"),
        (["tbo", "-n", "0=N10", "-n", "1=no.xyz"], "no file 'no.xyz'"),
        (["tbo", "-n", "7=N10"], "no node type 7. Its node types are 0, 1"),
        (["tbo", "-n", "N10"], "TYPE=BLOCK"),
        (["tbo", "-n", "a=N10"], "not a node type"),
        (["tbo", "-n", "0=N10", "-n", "0=N10"], "more than once"),
        (["tbo", "-e", "0-0=E41"], "no edge type 0-0. Its edge types are 0-1"),
        (["tbo", "-e", "01=E41"], "not an edge type"),
        (["tbo", "-s", "0"], "not a supercell"),
        (
            ["tbo", "-n", "0=N10", "-n", "1=N409", "-e", "1-0=N10"],
            "edge type 0-1 needs 2",
        ),
    ],
)
def test_build_explains_a_mistake_without_writing(
    tmp_path, capsys, args, expected
):
    """A wrong choice ends with one sentence, exit code 1 and no file."""
    output = tmp_path / "out.cif"
    assert expected in fail(capsys, "build", *args, "-o", str(output))
    assert not output.exists()


def test_build_checks_the_output_before_anything_else(tmp_path, capsys):
    """Nobody waits for a build whose result cannot be written."""
    missing = tmp_path / "missing" / "out.cif"
    # The net does not exist either, but would only be looked up later.
    message = fail(capsys, "build", "nope", "-o", str(missing))
    assert "no directory" in message
    assert "is a directory" in fail(
        capsys, "build", "nope", "-o", str(tmp_path)
    )


def test_build_suggests_a_net_with_a_similar_name(tmp_path, capsys):
    """A typo is answered with the likely names, even without network."""
    message = fail(capsys, "build", "tboo", "-o", str(tmp_path / "x.cif"))
    assert "Did you mean" in message
    assert "tbo" in message.split("Did you mean")[1]


def test_missing_rcsr_data_is_explained_with_what_to_do(capsys):
    """Unlike the page, the command may name the directories of the user."""
    message = fail(capsys, "topology", "hcb")
    assert "RCSR" in message
    assert os.environ["PORMAKE_CACHE_DIR"] in message


def test_topology_lists_the_best_fitting_blocks(capsys):
    """The description is followed by blocks for every node type."""
    assert cli.main(["topology", "tbo", "--fits", "3"]) == 0
    out = capsys.readouterr().out
    assert "# of slots: 152 (56 nodes, 96 edges)" in out
    fits = out.split("Best fitting building blocks")[1].splitlines()
    first = fits.index("Node type: 0, CN: 3, 78 building blocks")
    second = fits.index("Node type: 1, CN: 4, 179 building blocks")
    assert second - first == 4
    values = [float(line.split()[1]) for line in fits[first + 1 : second]]
    assert values == sorted(values)
    assert values[-1] < 0.01


def test_topology_can_skip_the_comparison(capsys):
    """``--fits 0`` prints only what ``describe()`` prints."""
    assert cli.main(["topology", "tbo", "--fits", "0"]) == 0
    assert "Best fitting" not in capsys.readouterr().out


def test_topology_explains_an_unknown_net(capsys):
    """An unknown net is a mistake of the user, not a traceback."""
    assert "'nope'" in fail(capsys, "topology", "nope")


def test_web_explains_a_port_that_is_taken(capsys):
    """The message names the port and what to do."""
    from pormake.web.server import make_server

    with make_server("127.0.0.1", 0) as server:
        port = str(server.server_port)
        message = fail(capsys, "web", "--no-browser", "--port", port)
    assert port in message
    assert "--port" in message


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["nope"],
        ["build", "tbo"],
        ["topology", "tbo", "--fits", "-1"],
        ["web", "--port", "99999"],
    ],
)
def test_wrong_usage_exits_with_2(args, capsys):
    """Arguments that cannot be parsed follow the convention of argparse."""
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert "usage: pormake" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["topology", "tbo", "--fits", "-1"], "'-1' is not a number of blocks"),
        (["web", "--port", "abc"], "'abc' is not a port from 0 to 65535"),
        (["web", "--port", "99999"], "'99999' is not a port from 0 to 65535"),
    ],
)
def test_wrong_numbers_are_explained(args, expected, capsys):
    """The message is for the user and names no function."""
    with pytest.raises(SystemExit):
        cli.main(args)
    assert expected in capsys.readouterr().err


def test_version_is_the_installed_one(capsys):
    """``--version`` prints the version of the package."""
    with pytest.raises(SystemExit) as error:
        cli.main(["--version"])
    assert error.value.code == 0
    assert capsys.readouterr().out == f"pormake {pormake.__version__}\n"


def test_ctrl_c_ends_quietly(monkeypatch, capsys):
    """An interrupted command shows no traceback."""

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr("pormake.database.Database.get_topology", interrupt)
    assert cli.main(["topology", "tbo"]) == 130
    assert "interrupted" in capsys.readouterr().err
