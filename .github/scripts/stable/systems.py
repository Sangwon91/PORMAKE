"""Compare fixed builds and rebuilt crystals across Python environments.

Each case is expected to work, so even a documented refusal counts. The file
stores fractional positions, lattice vectors in Å and angles in degrees.
"""

import argparse
import itertools
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import build_cases
import materials
import record
from limits import LIMITS

SCRIPT = Path(__file__)
LIST = SCRIPT.with_suffix(".txt")
CRYSTALS = record.ROOT / "tests/data/crystals"


def cases():
    """Return fixed identifiers. Crystal filenames distinguish recipes by name."""
    recipes = [
        line
        for line in LIST.read_text("utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    return [
        *materials.MATERIALS,
        *recipes,
        *sorted(p.name for p in CRYSTALS.glob("*.cif")),
    ]


def suite():
    """Identify the inputs and program independently of the interpreter."""
    return build_cases.fingerprint(
        [
            SCRIPT,
            Path(materials.__file__),
            LIST,
            # Windows sorts Path objects without regard to case.
            *sorted(CRYSTALS.glob("*.cif"), key=lambda path: path.name),
        ],
        cases(),
    )


def crossing():
    """Use the P1 net of test_mixed_nets with rods along a and b."""
    import pormake as pm
    from pormake.nets.net import NetDescription, NetEdge, NetNode

    a, b = (0, 0, 0), (0, 0, 0.5)
    return pm.Topology.from_net(
        NetDescription(
            name="crossed",
            space_group="P1",
            cell=(1, 1, 2, 90, 90, 90),
            nodes=(NetNode("A", 4, a), NetNode("B", 4, b)),
            edges=(
                NetEdge((0.5, 0, 0), (a, (1, 0, 0))),
                NetEdge((0, 0.5, 0.5), (b, (0, 1, 0.5))),
                NetEdge((0, 0, 0.25), (a, b)),
                NetEdge((0, 0, 0.75), (b, (0, 0, 1))),
            ),
        )
    )


def topology(db, name):
    """Use the layer and crossing nets of the tests without a download."""
    import pormake as pm
    from pormake.nets.net import NetDescription, NetNode

    if name == "stack":
        return pm.stack()
    if name == "crossed":
        return crossing()
    if name == "hcb":
        a, gamma, group = 3**0.5, 120, "P6/mmm"
        node = NetNode("V1", 3, (1 / 3, 2 / 3, 0))
    elif name == "sql":
        a, gamma, group = 1, 90, "P4/mmm"
        node = NetNode("V1", 4, (0, 0, 0))
    elif name == "hxl":
        a, gamma, group = 1, 120, "P6/mmm"
        node = NetNode("V1", 6, (0, 0, 0))
    elif name == "kgm":
        a, gamma, group = 2, 120, "P6/mmm"
        node = NetNode("V1", 4, (0.5, 0, 0))
    else:
        return db.get_topo(name)
    return pm.Topology.from_net(
        NetDescription(
            name=name,
            space_group=group,
            cell=(a, a, 10, 90, 90, gamma),
            nodes=(node,),
            edges=(),
            periodicity=2,
        )
    )


def rods(topo, nodes, linker, operation):
    """Alternate a rod and finite nodes, or put rods on specified strands."""
    import pormake as pm

    builder = pm.PeriodicBuilder()
    rod = nodes[0]
    if operation == "mixed":
        square = topo * (2, 2, 1)
        blocks = [None] * square.n_slots
        for slot, block in zip(
            square.node_indices, (rod, nodes[1], nodes[1], rod), strict=True
        ):
            blocks[slot] = block
        return builder.build(square, blocks)
    if operation == "crossing":
        return builder.build_by_type(
            topo, {0: rod, 1: rod}, {(0, 0): rod, (1, 1): rod}
        )
    edge = pm.Database().get_bb(linker)
    edges = {"etb": {-2: rod, -1: edge}, "sra": {-3: edge, -1: rod, -2: rod}}
    return builder.build_by_type(topo, {0: rod}, edges[topo.name])


def assemble(net, blocks, linker, operation=None):
    """Assign linkers in lexicographic order of their node-type pairs."""
    import pormake as pm

    db = pm.Database()
    topo = topology(db, net)
    nodes = [db.get_bb(name) for name in blocks.split(",")]
    if operation in {"mixed", "crossing", "strands"}:
        return rods(topo, nodes, linker, operation)
    if len(nodes) == 1:
        nodes *= len(topo.unique_node_types)
    edges = {}
    if linker != "-":
        edges = dict(
            zip(
                map(tuple, topo.unique_edge_types),
                map(db.get_bb, linker.split(",")),
                strict=True,
            )
        )
    builder = pm.PeriodicBuilder() if operation == "periodic" else pm.Builder()
    options = {"symmetrize": True} if operation == "symmetric" else {}
    result = builder.build_by_type(
        topo, dict(enumerate(nodes)), edges, **options
    )
    if operation == "stacked":
        return pm.stack_layers(result, "serrated")
    if operation == "interpenetrate":
        return pm.interpenetrate(result)
    if operation == "defects":
        large = pm.make_supercell(result, (2, 1, 1))
        return pm.remove_blocks(
            large, pm.draw_blocks(large, {"E14": "10%"}, seed=1)
        )
    return result


def snapshot(framework):
    """Wrap each atom and carry the image of its bonds across the same faces.

    Compare a bond with its reverse, including self-images. Keep parallel bonds
    and their orders. Allow for noise within 5e-6 of a face as in CIF output.
    """
    import numpy as np

    from pormake.assembly.framework import bond_images_of

    atoms = framework.atoms
    fractional = atoms.get_scaled_positions(wrap=False)
    shifts = np.floor(fractional + 5e-6).astype(int)
    bonds = []
    for (i, j), image, kind in zip(
        framework.bonds,
        bond_images_of(framework),
        framework.bond_types,
        strict=True,
    ):
        delta = image + shifts[j] - shifts[i]
        pair = min(
            (int(i), int(j), *delta.tolist()),
            (int(j), int(i), *(-delta).tolist()),
        )
        bonds.append([*pair, kind])
    if not bonds or not len(atoms) or atoms.cell.volume <= 0:
        raise ValueError("empty framework or cell")
    return {
        "elements": atoms.get_chemical_symbols(),
        "bonds": sorted(bonds),
        "cell": atoms.cell.cellpar().tolist(),
        "lattice": atoms.cell.array.tolist(),
        "positions": (fractional - shifts).tolist(),
    }


def build(name):
    """Return one structure. Keep doubts visible even when a build succeeds."""
    import pormake as pm

    pm.log.disable_print()
    if name.endswith(".cif"):
        return snapshot(
            pm.decompose(CRYSTALS / name, ambiguous="accept").build()
        )
    if name in materials.MATERIALS:
        result = materials.build(materials.MATERIALS[name])
    else:
        result = assemble(*name.split())
    return {**snapshot(result), "doubts": pm.find_doubts(result)}


def write(out, processes, limit):
    """Save all answers, including failed builds, for one environment."""
    env = build_cases.environment()
    identity = suite()
    key = build_cases.fingerprint([], [identity, env, limit])
    structures = build_cases.collect(
        out, SCRIPT, cases()[:limit], key, processes
    )
    result = {
        "environment": env,
        "suite": identity,
        "trial": limit is not None,
        "structures": structures,
    }
    (out / "systems.json").write_text(json.dumps(result), "utf-8")


# A thousandth of an angstrom covers numerical jitter across processors and
# is still hundreds of times smaller than the spacing of distinct sites.
SITE_TOLERANCE = 0.001


def reordered(a, b):
    """Recognize exchanged sites, including bonded neighbors of one element."""
    import numpy as np
    from scipy.spatial import cKDTree

    points = np.asarray(a["positions"])
    other = np.asarray(b["positions"])
    tree = cKDTree((other + 0.5) % 1, boxsize=1)
    _, order = tree.query((points + 0.5) % 1)
    if len(set(order)) != len(order) or np.array_equal(
        order, np.arange(len(order))
    ):
        return False
    delta = points - other[order]
    return np.array_equal(a["elements"], np.asarray(b["elements"])[order]) and (
        np.linalg.norm((delta - np.rint(delta)) @ a["lattice"], axis=1).max()
        <= SITE_TOLERANCE
    )


def aligned_bonds(bonds, shifts):
    """Move each atom by its lattice shift and keep its bond vectors fixed."""
    if not shifts.any():
        return bonds
    return sorted(
        [i, j, *(image[:3] + shifts[i] - shifts[j]).tolist(), image[3]]
        for i, j, *image in bonds
    )


def differences(a, b):
    """Compare ordered sites, bonds and conventional Cartesian cell vectors.

    The lengths and angles determine the cell with a along x and b in xy.
    For displacement, compare fractional points in each lattice and take
    the larger minimum-image distance. Skip unlike element lists.
    """
    import numpy as np
    from ase.geometry import cellpar_to_cell, find_mic

    vectors = cellpar_to_cell(a["cell"]) - cellpar_to_cell(b["cell"])
    length = float(np.linalg.norm(vectors, axis=1).max())
    if a["elements"] != b["elements"]:
        return ["atoms"], length, 0.0

    delta = np.asarray(a["positions"]) - b["positions"]
    distance = 0.0
    changed = []
    if np.any(delta):
        for result in (a, b):
            lattice = result["lattice"]
            _, lengths = find_mic(delta @ lattice, lattice)
            distance = max(distance, float(lengths.max()))
        if distance > SITE_TOLERANCE and reordered(a, b):
            changed.append("atom order")
    # A displacement of exchanged atoms is not a change of wrapping.
    bonds = (
        b["bonds"]
        if changed
        else aligned_bonds(b["bonds"], np.rint(delta).astype(int))
    )
    if a["bonds"] != bonds:
        changed.append("bonds")
    return changed, length, distance


def compare(runs, names):
    """Count each missing, failed or different structure once over all pairs."""
    if not runs or not names:
        raise ValueError("no systems or structures to compare")
    notes = []
    different = set()
    longest = (0.0, "")
    positions = []
    environments = [
        run["environment"] for run in runs.values() if run.get("environment")
    ]
    for label, run in runs.items():
        notes.append(f"{label} {run.get('error') or run['environment']}")
    for name in names:
        available = {}
        for label, run in runs.items():
            result = run.get("structures", {}).get(name)
            if not result or "error" in result or "error" in run:
                different.add(name)
                notes.append(
                    f"{name} in {label} — {(result or {}).get('error', 'missing')}"
                )
                continue
            available[label] = result
            for doubt in result.get("doubts", []):
                notes.append(f"{name} in {label} — {doubt}")
        farthest = (0.0, "")
        for left, right in itertools.combinations(available, 2):
            what, length, shift = differences(available[left], available[right])
            pair = f"{name} in {left} and {right}"
            longest = max(longest, (length, pair))
            farthest = max(farthest, (shift, pair))
            if what:
                different.add(name)
            if what or not LIMITS[5][
                "largest difference of a cell length in Å"
            ].allows(length):
                notes.append(
                    f"{pair} — {', '.join([*what, f'cell {length:.8g} Å'])}, "
                    f"positions {shift:.8g} Å"
                )
        if farthest[1]:
            positions.append(farthest)
    summary = [
        f"Largest position difference {distance:.8g} Å for {pair}"
        for i, (distance, pair) in enumerate(sorted(positions, reverse=True))
        if i == 0 or distance > 1e-6
    ]
    if longest[1]:
        summary.append(
            f"Largest cell vector difference {longest[0]:.8g} Å for {longest[1]}"
        )
    crystals = sum(name.endswith(".cif") for name in names)
    return {
        "builds": len(names) - crystals,
        "crystals": crystals,
        "environments": len(
            {tuple(sorted(env.items())) for env in environments}
        ),
        "operating systems": len({env["os"] for env in environments}),
        "structures with other atoms or bonds": len(different),
        "largest difference of a cell length in Å": longest[0],
    }, summary + notes


def read(path, identity):
    """Treat a missing artifact as a failed system. Refuse stale results."""
    try:
        run = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        return {"error": str(exc)}
    if run["suite"] != identity:
        raise ValueError(f"{path} used different sources, recipes or scripts")
    return run


def main(arguments: Sequence[str]) -> None:
    """Write one system or compare files from several systems."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    writer = modes.add_parser("write")
    writer.add_argument("--out", required=True, type=Path)
    writer.add_argument("--processes", type=int, default=2)
    writer.add_argument("--limit", type=int)
    reader = modes.add_parser("compare")
    reader.add_argument("--out", required=True, type=Path)
    reader.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args(arguments)
    if args.mode == "write":
        if args.limit is not None and args.limit < 1:
            parser.error("give a positive limit")
        write(args.out, args.processes, args.limit)
        return
    identity = suite()
    runs = {str(path): read(path, identity) for path in args.files}
    trial = any(run.get("trial") for run in runs.values())
    names = cases()
    if trial:
        names = [
            name
            for name in names
            if any(name in run.get("structures", {}) for run in runs.values())
        ]
    values, notes = compare(runs, names)
    record.write_outcome(args.out, 5, values, notes, is_trial=trial)


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), allow_nan=False))
