"""The command line, run in this process."""

import errno
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import ase.io
import pytest
from net_tools import DATA

import pormake
from pormake import cli
from pormake.nets.net import AmbiguousNetError
from pormake.packing.packing import STACKINGS
from pormake.web.selection import MIRRORS

BBS = Path(pormake.__file__).parent / "database" / "bbs"


@pytest.fixture(autouse=True)
def quiet_settings_are_undone():
    """Undo the silencing of warnings that suits a process of its own."""
    with warnings.catch_warnings():
        yield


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


def test_blocks_settle_unless_told_otherwise(tmp_path, capsys):
    """Sodalite gets its real size, and the report says why."""
    output = tmp_path / "out.cif"
    args = ["build", "sod", "-n", "0=N_tetrahedral_Si", "-e", "0-0=E_oxide"]
    lengths = []
    for option in ([], ["--no-settle"]):
        assert cli.main([*args, "-o", str(output), *option]) == 0
        lengths.append(ase.io.read(output).cell.cellpar()[0])
        out = capsys.readouterr().out
        assert ("blocks settled: strain per bond" in out) is (not option)
    # COD 1541168.
    assert lengths[0] == pytest.approx(8.827, rel=0.02)
    assert lengths[1] < lengths[0]


def test_blocks_are_made_symmetric_on_request(tmp_path, capsys):
    args = ["build", "tbo", "-n", "0=N10", "-n", "1=N153"]
    args += ["-o", str(tmp_path / "out.cif")]
    cli.main(args)
    assert "exactly" not in capsys.readouterr().out
    cli.main([*args, "--symmetrize"])
    out = capsys.readouterr().out
    assert "N153 is exactly D4h: atoms moved by up to 0.05 Å" in out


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
        (["tbo", "--remove", "3;4"], "not a slot"),
        (["tbo", "--remove-linkers", "0-1"], "TYPE=AMOUNT"),
        (["tbo", "--remove-linkers", "0-1=x"], "'x' is not a count of linkers"),
        (
            ["tbo", "-n", "0=N10", "-n", "1=N409", "--remove-linkers", "0-1=9"],
            "an edge type without linkers",
        ),
        (
            ["pcu", "-n", "0=N16", "--remove", "0"],
            "Use a larger cell, such as 2x1x1",
        ),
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


@pytest.mark.parametrize("charge", ["nan", "-inf", "1e999", "unknown"])
def test_bad_charge_names_the_line_before_building(tmp_path, capsys, charge):
    node = tmp_path / "potassium.xyz"
    node.write_text(
        f"3\nK\nX 0 0 -1.5 0\nK 0 0 0 {charge}\nX 0 0 1.5 0\n0 1 S\n1 2 S\n"
    )
    output = tmp_path / "previous.cif"
    output.write_text("data_previous\n")
    message = fail(
        capsys, "build", "stack", "-n", f"0={node}", "-o", str(output)
    )
    assert "potassium.xyz" in message and "line 4" in message
    assert "charge" in message and charge in message
    assert output.read_text() == "data_previous\n"


def test_build_checks_the_output_before_anything_else(tmp_path, capsys):
    """Nobody waits for a build whose result cannot be written."""
    missing = tmp_path / "missing" / "out.cif"
    # The net does not exist either, but would only be looked up later.
    message = fail(capsys, "build", "nope", "-o", str(missing))
    assert "no directory" in message
    assert "is a directory" in fail(
        capsys, "build", "nope", "-o", str(tmp_path)
    )


def test_a_slip_that_nothing_uses_is_refused(tmp_path, capsys):
    """This is so for the usual length as well, and the old file stays."""
    path = tmp_path / "layers.cif"
    path.write_text("before")
    args = ["build", "sql", "-n", "0=N12", "--stacking", "eclipsed"]
    message = fail(capsys, *args, "--slip", "1.7", "-o", str(path))
    assert "only for layers that are inclined or serrated" in message
    assert path.read_text() == "before"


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


def test_nets_are_listed_by_connection_points(capsys):
    """The simple ones come first, and what is left out is counted."""
    assert cli.main(["nets", "3", "4", "--show", "5"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("nets whose nodes have 3 and 4 neighbors")
    assert [line.split()[0] for line in lines[2:7]] == [
        *("bor", "ctn", "mhq", "pto", "tbo")
    ]
    assert (
        lines[7].strip()
        == f"and {int(lines[0].split()[0]) - 5} more, see --show"
    )
    assert cli.main(["nets", "47"]) == 0
    assert capsys.readouterr().out == "0 nets whose nodes have 47 neighbors\n"


def test_net_search_counts_symmetry_classes_and_topology_counts_pairs(capsys):
    """In bnn, edges within the honeycomb and between layers both join 0 to 0."""
    assert cli.main(["nets", "5", "--periodicity", "3"]) == 0
    table = capsys.readouterr().out
    assert "symmetry edge classes" in table.splitlines()[1]
    assert re.search(r"(?m)^ +bnn +5 +2 +3 directions$", table)

    assert cli.main(["topology", "bnn", "--fits", "0"]) == 0
    description = capsys.readouterr().out
    assert "# of edge types: 1" in description
    assert "Edge type: (0, 0)" in description


@pytest.fixture
def few_nets(tmp_path, monkeypatch):
    """Let the commands know three nets only.

    The class stays the same, because modules that are imported meanwhile keep it.
    """
    initialize = pormake.Database.__init__
    known = pormake.Database()
    folder = tmp_path / "nets"
    folder.mkdir()
    for name in ("pcu", "acs", "tbo"):
        shutil.copy(known.topo_dir / f"{name}.cgd", folder)
    monkeypatch.setattr(
        pormake.Database,
        "__init__",
        lambda self: initialize(self, topo_dir=folder, download=False),
    )


def test_nets_are_ranked_for_blocks(few_nets, capsys, monkeypatch, tmp_path):
    """The command that it ends with builds what it promises."""
    assert cli.main(["nets", "N16", "--linker", "E14"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "N16 joined by E14" in lines[0]
    assert [line.split()[0] for line in lines[2:4]] == ["pcu", "acs"]
    strain, contact, rmsd, blocks = lines[2].split()[1:]
    assert (strain, rmsd, blocks) == ("0.00", "0.00", "0=N16")
    assert contact.endswith("%")
    program, *command = lines[-1].split()
    assert program == "pormake"
    monkeypatch.chdir(tmp_path)
    assert cli.main(command) == 0
    assert (tmp_path / "pcu.cif").is_file()


def test_nets_name_the_file_of_a_block(few_nets, capsys, tmp_path):
    path = tmp_path / "wheel.xyz"
    pormake.Database().get_bb("N409").write(path)
    assert cli.main(["nets", "N10", str(path)]) == 0
    assert f"-n 0=N10 -n 1={path} -o tbo.cif" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("block", "linker", "net"),
    [("Zn-MOF-74", "dobdc-ring", "hcb"), ("Zn2-bdc2", "dabco", "stack")],
)
def test_build_the_first_periodic_net(
    layers, block, linker, net, capsys, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["nets", block, "--linker", linker]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[2].split()[0] == net
    assert cli.main(lines[-1].split()[1:]) == 0
    assert (tmp_path / f"{net}.cif").is_file()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["N16", "3"], "the names of all blocks, or the number"),
        (["6", "--linker", "E14"], "--linker needs the names"),
        (["0"], "'0' is not a whole number of at least 1"),
        (["E14"], "E14 is a linker"),
        (["N16", "--linker", "N10"], "N10 is not a linker"),
        (["Zn-MOF-74"], "layers of RCSR"),
        (["N16", "--linker", "Zn-MOF-74"], "does not go on an edge"),
        (["N9999"], "no building block called 'N9999'"),
        (["N419"], "there is no net"),
    ],
)
def test_nets_explain_mistakes(few_nets, capsys, args, message):
    assert message in fail(capsys, "nets", *args)


def test_poor_fit_of_a_node_is_told(tmp_path, caplog):
    """The builder says it, and the command shows its warnings."""
    args = ["build", "pcu", "-n", "0=N198", "-o", str(tmp_path / "out.cif")]
    assert cli.main(args) == 0
    (record,) = [r for r in caplog.records if "poorly" in r.message]
    assert record.levelname == "WARNING"
    assert "RMSD 0.42" in record.message


def test_topology_lists_the_best_fitting_blocks(capsys):
    """The description is followed by blocks for every node type."""
    assert cli.main(["topology", "tbo", "--fits", "3"]) == 0
    out = capsys.readouterr().out
    assert "# of slots: 152 (56 nodes, 96 edges)" in out
    fits = out.split("Best fitting building blocks")[1].splitlines()
    first = fits.index("Node type: 0, CN: 3, 83 building blocks")
    second = fits.index("Node type: 1, CN: 4, 187 building blocks")
    assert second - first == 4
    values = [float(line.split()[1]) for line in fits[first + 1 : second]]
    assert values == sorted(values)
    assert values[-1] < 0.01


def test_long_names_of_blocks_stay_apart_from_their_fit(capsys):
    assert cli.main(["topology", "dia", "--fits", "4"]) == 0
    lines = capsys.readouterr().out.split("CN: 4")[-1].splitlines()[1:5]
    assert any("N_tetrahedral_" in line for line in lines)
    assert len({line.rindex(" ") for line in lines}) == 1


def test_topology_can_skip_the_comparison(capsys, monkeypatch):
    """The entry point keeps the subcommand and honors --fits 0."""
    argv = ["pormake", "topology", "tbo", "--fits", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "56 nodes" in out and "96 edges" in out
    assert "Best fitting" not in out


def test_the_number_of_interpenetrating_nets_can_be_chosen(
    capsys, monkeypatch, tmp_path
):
    """RCSR leaves it open for a few nets, and the message says how to choose."""
    load = pormake.Database.get_topology

    def load_or_ask(database, name, *, copies=None):
        if name == "sql-ww" and copies is None:
            raise AmbiguousNetError("choose with copies=2", (2, 4))
        assert (name, copies) == ("sql-ww", 4)
        return load(database, "pcu")

    monkeypatch.setattr(pormake.Database, "get_topology", load_or_ask)
    build = ["build", "sql-ww", "-n", "0=N16", "-o", str(tmp_path / "x.cif")]
    for command in (["topology", "sql-ww", "--fits", "0"], build):
        said = fail(capsys, *command)
        assert "2 or 4 interpenetrating nets" in said
        assert "--copies" in said
        assert cli.main([*command, "--copies", "4"]) == 0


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


@pytest.fixture
def served(monkeypatch):
    """Record how the page is started instead of starting it."""
    calls = []
    monkeypatch.setattr(
        "pormake.web.server.serve",
        lambda *args, **options: calls.append((args, options)),
    )
    # To be restored, as the command sets it.
    monkeypatch.setenv("PORMAKE_OFFLINE", "0")
    return calls


def test_web_starts_with_the_usual_settings(served):
    """Without options the page shows the package with its limits."""
    from pormake.web.app import Limits

    assert cli.main(["web"]) == 0
    [((host, port), options)] = served
    usual = pormake.Database()
    assert (host, port) == ("127.0.0.1", cli.DEFAULT_PORT)
    assert options["open_browser"]
    assert options["limits"] == Limits()
    assert options["database"].topo_dir == usual.topo_dir
    assert options["database"].bb_dir == usual.bb_dir
    assert os.environ["PORMAKE_OFFLINE"] == "0"


def test_web_takes_directories_and_limits(served, tmp_path):
    """Every option reaches the page."""
    directory = str(tmp_path)
    args = ["--nets", directory, "--building-blocks", directory, "--offline"]
    args += ["--max-atoms", "7", "--max-memory", "0.5", "--max-seconds", "9"]
    assert cli.main(["web", *args]) == 0
    [(_, options)] = served
    assert options["database"].topo_dir == tmp_path
    assert options["database"].bb_dir == tmp_path
    limits = options["limits"]
    assert (limits.atoms, limits.bytes, limits.seconds) == (7, 2**29, 9)
    assert os.environ["PORMAKE_OFFLINE"] == "1"


def test_web_help_tells_the_limits_that_hold(capsys):
    """The numbers are written twice, as the help must not load the page."""
    from pormake.web.app import Limits

    with pytest.raises(SystemExit):
        cli.main(["web", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    limits = Limits()
    gigabytes = limits.bytes / 2**30
    for value in (limits.atoms, f"{gigabytes:g}", limits.seconds):
        assert f"(default: {value})" in text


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
    ("option", "words"), [("--stacking", STACKINGS), ("--mirror", MIRRORS)]
)
def test_the_words_of_an_option_are_all_that_there_are(option, words, capsys):
    """The parser has a list of its own, as it starts without the package."""
    with pytest.raises(SystemExit):
        cli.main(["build", "sql", "-o", "x.cif", option, "upright"])
    error = capsys.readouterr().err
    offered = error.rpartition("choose from ")[2].strip(" ()\n")
    assert offered.replace("'", "").split(", ") == [*words]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["topology", "tbo", "--fits", "-1"], "'-1' is not a number of blocks"),
        (["web", "--port", "abc"], "'abc' is not a port from 0 to 65535"),
        (["web", "--port", "99999"], "'99999' is not a port from 0 to 65535"),
        (["web", "--max-memory", "nan"], "'nan' is not a number above 0"),
        (["web", "--max-seconds", "0"], "'0' is not a number above 0"),
        (
            ["web", "--max-atoms", "0"],
            "'0' is not a whole number of at least 1",
        ),
        (["web", "--nets", "no/where"], "there is no directory 'no/where'"),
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


@pytest.mark.parametrize(
    "args", [["--version"], ["topology", "etc", "--fits", "1"]]
)
def test_a_closed_pipe_ends_quietly(args):
    """The reader has left before a buffered or an explicit flush."""
    read, write = os.pipe()
    os.close(read)
    with os.fdopen(write, "wb") as pipe:
        result = subprocess.run(
            [sys.executable, "-m", "pormake", *args],
            stdout=pipe,
            stderr=subprocess.PIPE,
        )
    assert result.stderr == b""
    assert result.returncode == 1


def test_a_bad_file_name_is_reported_even_with_a_pipe(monkeypatch):
    """Windows uses EINVAL for both invalid file names and closed pipes."""

    def bad_name(*args):
        raise OSError(errno.EINVAL, "Invalid argument", "bad?.cif")

    read, write = os.pipe()
    with (
        os.fdopen(read, "rb"),
        os.fdopen(write, "w", encoding="utf-8") as pipe,
        monkeypatch.context() as patch,
    ):
        patch.setattr(sys, "stdout", pipe)
        patch.setattr(sys, "platform", "win32")
        patch.setattr("pormake.cli.program._run", bad_name)
        with pytest.raises(OSError, match="Invalid argument"):
            cli.main()


def test_ctrl_c_ends_quietly(monkeypatch, capsys):
    """An interrupted command shows no traceback."""

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr("pormake.database.Database.get_topology", interrupt)
    assert cli.main(["topology", "tbo"]) == 130
    assert "interrupted" in capsys.readouterr().err


def test_a_larger_cell_is_chosen_or_recommended(tmp_path, capsys):
    """Neighboring blocks can only alternate where there are two of them."""
    path = tmp_path / "x.cif"
    args = ["build", "pcu", "-n", "0=N16", "-o", str(path)]
    cli.main(args)
    out = capsys.readouterr().out
    assert "built on 2x2x2 cells of the net" in out
    assert "bonds between blocks: at most 1.50 Å" in out
    larger = path.read_text()
    cli.main([*args, "--supercell", "2"])
    assert "cells of the net" not in capsys.readouterr().out
    assert path.read_text() == larger
    cli.main([*args, "--max-enlarged-atoms", "183"])
    assert "--supercell 2x2x2" in capsys.readouterr().out
    assert len(ase.io.read(path)) == 23


def test_what_an_enlarged_structure_repeats_is_told(tmp_path, capsys):
    """Neither a packing nor a defect hides that there are several cells."""
    args = ["build", "pcu", "-n", "0=N16", "-o", str(tmp_path / "x.cif")]
    cli.main([*args, "-e", "0-0=E32", "--interpenetrate", "2"])
    assert "built on 2x2x2 cells of the net" in capsys.readouterr().out
    cli.main([*args, "-e", "0-0=E14", "--remove", "3"])
    out = capsys.readouterr().out
    assert "left out: slots 3, in each of 8 repeats" in out


# Rods and sheets


def test_rods_are_built_like_other_blocks(layers, tmp_path, capsys):
    """Their fit is told by gaps, bends and contacts instead of an RMSD."""
    output = tmp_path / "rods.cif"
    args = ["build", "hcb", "-n", "0=Zn-MOF-74", "-e", "0-0=dobdc-ring"]
    assert cli.main([*args, "-o", str(output)]) == 0
    out = capsys.readouterr().out
    assert len(ase.io.read(output)) == 54
    assert "atoms: 54 " in out
    assert "gap 0.00 Å, bend 0.0°" in out
    assert "bonds between blocks: at most 1.52 Å" in out
    assert "contains mirror images of Zn-MOF-74" in out
    assert "arrangement 1 of " in out
    assert "RMSD" not in out


def test_rods_that_need_a_larger_cell_get_it(layers, tmp_path, capsys):
    """Every other row of these rods is turned over."""
    output = tmp_path / "rods.cif"
    args = ["build", "sql", "-n", "0=R101", "-e", "0-0=E14", "-o", str(output)]
    cli.main(args)
    out = capsys.readouterr().out
    assert re.search("built on (1x2x1|2x1x1) cells of the net", out)
    assert len(ase.io.read(output)) == 68
    message = fail(capsys, *args, "--max-enlarged-atoms", "0")
    assert "do not fit together on sql" in message


def test_linkers_between_rods_can_be_left_out(layers, tmp_path, capsys):
    """More cells along c are more periods, which have linkers of their own."""
    output = tmp_path / "rods.cif"
    args = ["build", "sql", "-n", "0=Al-MIL-53", "-e", "0-0=phenylene"]
    args += ["-s", "1x1x3", "-o", str(output)]
    assert cli.main(args) == 0
    whole = ase.io.read(output)
    assert cli.main([*args, "--remove-linkers", "0-0=1"]) == 0
    assert "left out: 1 of 6 linkers" in capsys.readouterr().out
    defective = ase.io.read(output)
    assert len(whole) - len(defective) == 8
    assert whole.symbols.count("C") - defective.symbols.count("C") == 6
    assert defective.cell.cellpar() == pytest.approx(whole.cell.cellpar())


def test_every_arrangement_can_be_written(layers, tmp_path, capsys):
    """The last one of all hands is the only one of a single hand."""
    cells = []
    for options in (["--arrangement", "2"], ["--mirror", "forbid"]):
        output = tmp_path / "rods.cif"
        args = ["build", "hcb", "-n", "0=Zn-dobpdc", "-o", str(output)]
        assert cli.main([*args, *options]) == 0
        out = capsys.readouterr().out
        assert "mirror images" not in out
        if "--arrangement" in options:
            assert "arrangement 2 of 2" in out
            assert "--arrangement" in out
        else:
            assert "--arrangement" not in out
        cells.append(ase.io.read(output).cell.cellpar())
    assert cells[0] == pytest.approx(cells[1])


def test_doubts_about_a_later_arrangement_are_told(layers, tmp_path, capsys):
    """The builder itself warns only about the first."""
    args = ["build", "hcb", "-n", "0=Zn-IRMOF-74", "-e", "0-0=E19"]
    args += ["-o", str(tmp_path / "rods.cif"), "--arrangement"]
    cli.main([*args, "1"])
    n_found = int(capsys.readouterr().out.split(" of ")[-1].split(",")[0])
    cli.main([*args, str(n_found)])
    assert "Atoms overlap" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["hcb", "-n", "0=Zn-dobpdc", "--arrangement", "9"], "found only 2"),
        (["srs", "-n", "0=N10", "--arrangement", "2"], "only rods and sheets"),
        (
            ["srs", "-n", "0=Zn-MOF-74"],
            "no edges of srs repeat in one direction",
        ),
        (["hcb", "-n", "0=Al-MIL-53"], "do not fit together on hcb"),
        (["hcb", "-n", "0=Zn-MOF74"], "Did you mean: Zn-MOF-74"),
    ],
)
def test_impossible_rods_are_explained(
    layers, args, expected, tmp_path, capsys
):
    """Each mistake is answered in one line and writes nothing."""
    output = tmp_path / "x.cif"
    assert expected in fail(capsys, "build", *args, "-o", str(output))
    assert not output.exists()


@pytest.mark.parametrize(
    ("net", "listed", "missing"),
    [
        (
            "hcb",
            r"Zn-MOF-74 +C3O9Zn3 +6 connection points per 6\.80 Å; "
            "builds with dobdc-ring",
            "S",
        ),
        (
            "sql",
            r"Al-MIL-53 +C4H2Al2O10 +4 connection points per 6\.63 Å; "
            "builds with E14, E19",
            "S",
        ),
        (
            "sql",
            r"R11 .* Å; lacks the H atoms of R52, R1009; builds with E14",
            "S",
        ),
        (
            "stack",
            r"S14 +\w+ +2 connection points per [\d.]+ x [\d.]+ Å; "
            "builds with E111, E14",
            "R",
        ),
    ],
)
def test_topology_lists_the_rods_and_sheets_that_fit(
    layers, net, listed, missing, capsys
):
    """Those that are in many crystals come first, and the others are counted."""
    assert cli.main(["topology", net, "--fits", "0"]) == 0
    out = capsys.readouterr().out
    assert re.search(rf"^  {listed}$", out, re.MULTILINE)
    assert not re.search(rf"^  {missing}\d+ ", out, re.MULTILINE)
    assert re.search(
        r"^  and \d+ others, see pormake\.find_", out, re.MULTILINE
    )


@pytest.mark.parametrize("name, degree", [("hcb", 3), ("sql", 4)])
def test_rods_with_equal_numbers_of_arms_per_edge_come_first(
    layers, capsys, name, degree
):
    """An extra arm on just one edge destroys the equal sharing."""
    assert cli.main(["topology", name, "--fits", "10000"]) == 0
    lines = capsys.readouterr().out.split("Bundled rods")[-1].splitlines()
    counts = [
        int(match[1])
        for line in lines
        if (match := re.search(r"(\d+) connection points per", line))
    ]
    equal = [n % degree == 0 for n in counts]
    assert all(n >= degree for n in counts)
    assert set(equal) == {False, True}
    assert equal == sorted(equal, reverse=True)


def test_rods_that_can_be_built_are_listed_first(layers, capsys):
    """The others of crystals with this net may need a second linker."""
    assert cli.main(["topology", "hcb", "--fits", "40"]) == 0
    rods = re.findall(r"^  R\d+ .*$", capsys.readouterr().out, re.MULTILINE)
    can_be_built = ["; builds with " in rod for rod in rods]
    assert can_be_built == sorted(can_be_built, reverse=True)
    assert {True, False} == set(can_be_built)


def test_other_nets_do_not_mention_rods(capsys):
    """Nothing changes for nets in three dimensions."""
    cli.main(["topology", "srs", "--fits", "0"])
    assert "Bundled" not in capsys.readouterr().out


def test_help_does_not_load_the_package():
    """It is shown at once, and the web page or NumPy would take seconds."""
    code = """
import sys
from pormake.cli import main
try:
    main(["build", "--help"])
except SystemExit:
    pass
loaded = {name.partition(".")[0] for name in sys.modules}
folders = {name.split(".")[1] for name in sys.modules if "pormake." in name}
print(sorted(loaded & {"ase", "numpy", "scipy"}), sorted(folders))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "[] ['cli', 'compat', 'platform']"


def test_build_keeps_every_bond_of_a_chelate_in_the_cif(tmp_path):
    parts = pormake.decompose(DATA / "crystals" / "rho-ZMOF-Mg.cif")
    node, linker = parts.units
    node.block.write(tmp_path / "node.xyz")
    linker.block.write(tmp_path / "linker.xyz")
    output = tmp_path / "built.cif"
    args = [
        "build",
        "rho",
        "-n",
        f"0={tmp_path / 'node.xyz'}",
        "-e",
        f"0-0={tmp_path / 'linker.xyz'}",
        "-o",
        str(output),
    ]
    assert cli.main(args) == 0
    crystal = pormake.decompose(output, bonds="file").crystal
    assert {
        len(crystal.graph.neighbors[i])
        for i, element in enumerate(crystal.atoms.symbols)
        if element == "In"
    } == {8}
