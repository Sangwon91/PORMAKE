"""Try every bundled net and block and check each crystal (limit 4)."""

import argparse
import copy
import hashlib
import itertools
import json
import logging
import multiprocessing
import random
import re
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import ase
import numpy as np
import record
from ase.geometry import find_mic
from limits import LIMITS
from pymatgen.io.cif import CifFile
from pymatgen.optimization.neighbors import find_points_in_spheres
from scipy.spatial import cKDTree

import pormake as pm
from pormake.assembly.contacts import clash_radii, has_room
from pormake.assembly.framework import bond_images_of
from pormake.platform.bounded import memory_of
from pormake.rods_sheets.block_net import PeriodicBuildError

# Small nets with different shapes for each coordination number of a node.
NETS = {
    3: ("srs", "hcb"),
    4: ("dia", "sql"),
    5: ("bnn", "acs-h"),
    6: ("pcu", "acs", "hxl"),
    7: ("kwh", "lll"),
    8: ("bcu", "bcg"),
    9: ("nca", "ncb"),
    10: ("bct", "cco"),
    12: ("fcu", "hcp"),
    24: ("twf", "rht"),
}
SECONDS = LIMITS[4]["longest build in minutes"].bound * 60
GB = LIMITS[4]["largest memory in GB"].bound
ZERO = (0, 0, 0)
# In 48 pilot builds 1,879 joints spanned 0.698 to 3.076 Å. Allow about
# half the minimum and another half of the maximum for strained structures.
MIN_JOINT = 0.30
MAX_JOINT = 4.50
# Twice the typical high end of the footprint after a small build.
IDLE_BYTES = 512 * 2**20


@dataclass(frozen=True)
class Case:
    """One requested build. Several pairs can belong to one rod or sheet."""

    kind: str
    name: str
    net: str = ""
    linker: str = ""


@dataclass
class Result:
    """The outcome of one attempt, including a stopped or failed worker."""

    case: Case
    net: str = ""
    nodes: dict[str, str] = field(default_factory=dict)
    linker: str = ""
    synthetic: int = 0
    state: str = "crash"
    reason: str = ""
    seconds: float = 0
    gb: float = 0


@cache
def database():
    """Share the parsed RCSR files between builds in one process."""
    return pm.Database()


@cache
def by_degree():
    """Index X atoms in the bundled XYZ files without fitting any blocks."""
    groups = defaultdict(list)
    db = database()
    for name in sorted(db.bb_list):
        lines = (db.bb_dir / f"{name}.xyz").read_text().splitlines()
        degree = sum(line.split()[:1] == ["X"] for line in lines[2:])
        groups[degree].append(name)
    return groups


def best_node(shape, rng):
    """Choose the closest of five blocks, or copy the node directions."""
    degree = len(shape.positions)
    names = by_degree()[degree]
    if names:
        candidates = rng.sample(names, min(5, len(names)))
        return min(
            map(database().get_bb, candidates),
            key=lambda b: pm.Locator().calculate_rmsd(shape, b),
        )
    atoms = ase.Atoms(
        f"ZnX{degree}", positions=np.vstack(([0, 0, 0], shape.positions))
    )
    return pm.BuildingBlock.from_atoms(
        atoms, f"artificial-{degree}", [(0, i + 1) for i in range(degree)]
    )


def for_net(name, given=None):
    """Fit node types in their fixed order, with one optional required node."""
    net = database().get_topology(name)
    rng = random.Random(name)
    nodes = {}
    for kind, shape in zip(
        net.unique_node_types.tolist(), net.unique_local_structures, strict=True
    ):
        if given is not None and given.n_connection_points == len(
            shape.positions
        ):
            nodes[kind] = given
        else:
            nodes[kind] = best_node(shape, rng)
    linker = None
    if rng.randrange(2):
        linker = database().get_bb(rng.choice(by_degree()[2]))
    return net, nodes, linker


def for_block(name):
    """Fit a node by RMSD, put a linker on pcu, or cap both ends of E14."""
    db = database()
    block = db.get_bb(name)
    degree = block.n_connection_points
    if degree <= 2:
        edge = pm.cap_ends(db.get_bb("E14"), block) if degree == 1 else block
        return db.get_topology("pcu"), {0: db.get_bb("N16")}, edge
    fits = [
        (pm.Locator().calculate_rmsd(shape, block), net)
        for net in NETS[degree]
        for shape in db.get_topology(net).unique_local_structures
        if len(shape.positions) == degree
    ]
    return for_net(min(fits)[1], block)


def inputs(case):
    """Return the net, node blocks and common edge block for this case."""
    if case.kind == "nets":
        return for_net(case.name)
    if case.kind == "building blocks":
        return for_block(case.name)
    db = database()
    net = pm.stack() if case.net == "stack" else db.get_topology(case.net)
    nodes = dict.fromkeys(net.unique_node_types.tolist(), db.get_bb(case.name))
    return net, nodes, db.get_bb(case.linker)


def periodic_cases(entry):
    """Try the whole indexed product, supplying only absent partners."""
    default = (
        "stack"
        if entry.kind == "sheet"
        else {3: "hcb", 6: "hxl"}.get(entry.n_connection_points, "sql")
    )
    return [
        Case(entry.kind + "s", entry.name, net, linker)
        for net in entry.nets or (default,)
        for linker in entry.linkers or ("E14",)
    ]


class Defect(Exception):
    """A finished structure disagrees with the inputs or its CIF file."""


def check_cif(framework, path):
    """Read P1 sites with pymatgen without merging overlapping sites."""
    atoms = framework.atoms
    path.unlink(missing_ok=True)
    framework.write_cif(path)
    (data,) = CifFile.from_file(path).data.values()
    if data["_symmetry_space_group_name_H-M"] != "P1":
        raise Defect("CIF symmetry changed")
    if data["_atom_site_type_symbol"] != atoms.get_chemical_symbols():
        raise Defect("CIF elements changed")
    cell = [float(data["_cell_length_" + k]) for k in "abc"]
    cell += [
        float(data["_cell_angle_" + k]) for k in ("alpha", "beta", "gamma")
    ]
    if not np.allclose(cell, atoms.cell.cellpar(), atol=0.000500001, rtol=0):
        raise Defect("CIF cell changed")
    xyz = np.array([data["_atom_site_fract_" + k] for k in "xyz"], float).T
    delta = xyz - atoms.get_scaled_positions(wrap=False)
    if not np.allclose(delta, np.rint(delta), atol=0.000005001, rtol=0):
        raise Defect("CIF sites moved")
    check_cif_bonds(framework, data, np.rint(delta).astype(int))


def cif_image(code):
    """Decode a translation of the identity operation in a P1 CIF."""
    if code == ".":
        return ZERO
    if not re.fullmatch(r"1_[0-9]{3}", code):
        raise Defect(f"CIF bond has invalid site symmetry {code}")
    return tuple(int(digit) - 5 for digit in code[2:])


def check_cif_bonds(framework, data, moves):
    """Undo site wrapping and count each undirected bond, including repeats."""
    expected = Counter(
        (bond(i, j, shift), kind)
        for (i, j), shift, kind in zip(
            framework.bonds,
            bond_images_of(framework),
            framework.bond_types,
            strict=True,
        )
    )
    labels = data["_atom_site_label"]
    index = {name: i for i, name in enumerate(labels)}
    if len(index) != len(labels):
        raise Defect("CIF bond labels are ambiguous")
    found = Counter()
    try:
        rows = zip(
            data["_geom_bond_atom_site_label_1"],
            data["_geom_bond_atom_site_label_2"],
            data["_geom_bond_site_symmetry_2"],
            data["_ccdc_geom_bond_type"],
            data["_geom_bond_distance"],
            strict=True,
        )
        for first, second, code, kind, distance in rows:
            i, j = index[first], index[second]
            image = moves[j] - moves[i] + cif_image(code)
            key = bond(i, j, image)
            found[key, kind] += 1
            # Distances are written to three decimal places before sites
            # and the cell are rounded.
            if (
                not abs(float(distance) - length(framework.atoms, key))
                <= 0.000500001
            ):
                raise Defect(f"CIF bond length changed for {first}, {second}")
    except (KeyError, ValueError) as error:
        raise Defect(
            f"CIF bond table is incomplete or invalid: {error}"
        ) from error
    if expected != found:
        raise Defect("CIF bonds differ in atoms, images, counts or types")


def bond(i, j, image):
    """Canonicalize an undirected bond, keeping its full lattice shift."""
    return min((i, j, *image), (j, i, *(-v for v in image)))


def length(atoms, pair):
    """Measure a bond to the specified image in angstroms."""
    i, j, *image = pair
    vector = atoms.positions[j] - atoms.positions[i] + image @ atoms.cell.array
    return np.linalg.norm(vector)


def threes(block):
    """Find atoms with three terminal hydrogen atoms, and their shape.

    Return for each element the pairs of atoms, and how far the hydrogen
    atom is along the axis of its group and from it.
    """
    found = defaultdict(list)
    if block.periodicity:
        return found
    numbers, xyz = block.atoms.numbers, block.atoms.positions
    near = defaultdict(set)
    for i, j in block.bonds.tolist():
        near[i].add(j)
        near[j].add(i)
    for atom, others in near.items():
        light = [k for k in others if numbers[k] == 1 and len(near[k]) == 1]
        if len(others) != 4 or len(light) != 3:
            continue
        [parent] = others - set(light)
        axis = xyz[atom] - xyz[parent]
        axis /= np.linalg.norm(axis)
        arms = xyz[light] - xyz[atom]
        along = arms @ axis
        across = np.linalg.norm(arms - np.outer(along, axis), axis=1)
        for k, *shape in zip(light, along, across, strict=True):
            pair = min(atom, k), max(atom, k)
            found[numbers[atom]].append((pair, shape))
    return found


def averaged(blocks):
    """Bound the lengths of these bonds in a structure from the blocks.

    `Builder` gives equal groups the mean shape that they have in all
    blocks together. So it lies between the smallest and the largest
    values. In N330 the C-H bonds have 0.81 to 1.08 Å.
    """
    shapes = defaultdict(list)
    for block in blocks:
        for element, group in threes(block).items():
            shapes[element] += [shape for _, shape in group]
    return {
        element: tuple(np.linalg.norm([np.min(x, 0), np.max(x, 0)], axis=1))
        for element, x in shapes.items()
    }


def check_rigidity(atoms, block, ids, images, real, bounds):
    """Compare actual distances with the input block before placement.

    Only the bonds of :func:`averaged` may have another length.
    """
    xyz = atoms.positions[ids[real]]
    if cKDTree(xyz).query_pairs(1e-5):
        raise Defect(f"coincident atoms in {block.name}")
    i, j = block.bonds.T
    keep = real[i] & real[j]
    local = block.atoms.positions
    source = block.bond_vectors if block.periodicity else local[j] - local[i]
    actual = atoms.positions[ids[j[keep]]] - atoms.positions[ids[i[keep]]]
    actual += images[keep] @ atoms.cell.array
    lengths = np.linalg.norm(actual, axis=1)
    usual = np.linalg.norm(source[keep], axis=1)
    limits = {
        pair: bounds[element]
        for element, group in threes(block).items()
        for pair, _ in group
    }
    low, high = (
        np.array(
            [
                limits.get(tuple(sorted(pair)), (length, length))
                for pair, length in zip(
                    block.bonds[keep].tolist(), usual, strict=True
                )
            ]
        )
        .reshape(-1, 2)
        .T
    )
    errors = np.maximum(low - lengths, lengths - high)
    # 1e-6 Å covers rigid rotations. At a sheet boundary a rotation of a
    # rounded hexagonal lattice changes the period slightly (0.000023 Å
    # in S251). Allow 0.001 Å there, one unit of the CIF distance field.
    crossing = (block.periodicity == 2) & images[keep].any(axis=1)
    tolerances = np.where(crossing, 1e-3, 1e-6)
    wrong = errors > tolerances
    if wrong.any():
        raise Defect(
            f"internal bond changed in {block.name} "
            f"by {errors[wrong].max():.5f} Å"
        )


def internal(block, placed, atoms, start, periodic, bounds):
    """Translate input atom indices and internal bond images into the cell."""
    real = block.atoms.numbers != 0
    indices = start + np.cumsum(real) - 1
    images = np.zeros((len(block.bonds), 3), int)
    if block.periodicity:
        i, j = block.bonds.T
        xyz = block.atoms.positions
        steps = (block.bond_vectors + xyz[i] - xyz[j]) @ np.linalg.pinv(
            block.lattice
        )
        images = np.rint(
            steps @ placed.lattice @ np.linalg.inv(atoms.cell.array)
        ).astype(int)
    check_rigidity(atoms, block, indices, images, real, bounds)
    bonds = {}
    for (i, j), image, kind in zip(
        block.bonds, images, block.bond_types, strict=True
    ):
        if real[i] and real[j]:
            key = bond(indices[i], indices[j], image)
            # PeriodicBuilder counts both directions in a linker file once.
            if periodic and not block.periodicity and key in bonds:
                continue
            bonds.setdefault(key, []).append(kind)
    return indices, bonds


def pieces(net, nodes, linker, framework, periodic):
    """Enumerate blocks in atom order and check the number of linkers."""
    order = (
        [*net.node_indices, *net.edge_indices]
        if periodic
        else range(net.n_slots)
    )
    points = 0
    for slot in order:
        block = nodes.get(net.node_types[slot], linker)
        if block is None:
            continue
        placed = framework.info["located_bbs"][slot]
        if periodic and not block.periodicity:
            if not placed:
                raise Defect(f"edge {slot} has no linker")
            points -= len(placed) * block.n_connection_points
            for piece in placed:
                yield slot, block, piece
        else:
            points += block.n_connection_points
            yield slot, block, placed
    if periodic and points:
        raise Defect("wrong number of linkers per period")


def contacts(framework, parts, axes, images, doubts):
    """Independently search periodic neighbors outside each rigid part."""
    atoms = framework.atoms
    if not has_room(len(atoms), atoms.cell.array):
        if not any("too small" in note for note in doubts):
            raise Defect("crowded cell without warning")
        return
    radii = clash_radii(atoms.numbers)
    i, j, steps, dist = find_points_in_spheres(
        atoms.positions,
        atoms.positions,
        2 * max(radii),
        np.ones(3, dtype=np.int64),
        atoms.cell.array,
    )
    close = dist < radii[i] + radii[j]
    i, j, steps = i[close], j[close], steps[close].astype(int)
    apart = (parts[i] != parts[j]) | np.any((steps != 0) & ~axes[i], axis=1)
    neighbors = defaultdict(set)
    for (a, b), shift in zip(framework.bonds, images, strict=True):
        neighbors[a].add((b, *shift))
        neighbors[b].add((a, *-shift))
    for a, b, shift in zip(i[apart], j[apart], steps[apart], strict=True):
        if (b, *shift) in neighbors[a]:
            continue
        if any(
            (b, *(shift - offset)) in neighbors[m]
            for m, *offset in neighbors[a]
        ):
            continue
        if not any("overlap" in note.lower() for note in doubts):
            raise Defect(f"unreported overlap of atoms {a} and {b}")
        return


def finite_joints(net, blocks, indices, permutations, actual):
    """Reconstruct bonds from the net and each chosen point permutation."""
    for slot, block in blocks.items():
        order = permutations[slot]
        if order is None or sorted(order) != list(
            range(block.n_connection_points)
        ):
            raise Defect(f"invalid connection point permutation in slot {slot}")

    def ends(slot, number):
        """Map one neighbor to the atoms behind its connection point."""
        block = blocks[slot]
        point = permutations[slot][number]
        return indices[slot][list(block.holders[point])]

    for edge in net.edge_indices:
        _, _, image = net.get_edge_ends(edge)
        sides = []
        for n, neighbor in enumerate(net.neighbor_list[edge]):
            node = neighbor.index
            # A loop occurs twice, in opposite directions.
            _, number = min(
                (other.distance_vector @ neighbor.distance_vector, k)
                for k, other in enumerate(net.neighbor_list[node])
                if other.index == edge
            )
            side = ends(node, number)
            if edge in blocks:
                sides.append((ends(edge, n), side, ZERO if n == 0 else image))
            else:
                sides.append(side)
        if edge not in blocks:
            sides = [(*sides, image)]
        for left, right, shift in sides:
            if min(len(left), len(right)) == 1:
                for a, b in itertools.product(left, right):
                    yield bond(a, b, shift)
            else:
                # Either pairing is valid if every holder has one partner.
                yield from paired(left, right, shift, actual)


def paired(left, right, shift, actual):
    """Check a joint at which both points stand for several bonds."""
    for order in itertools.permutations(right):
        pairs = [bond(a, b, shift) for a, b in zip(left, order, strict=True)]
        if all(actual[pair] for pair in pairs):
            return pairs
    raise Defect(f"unpaired atoms {left} and {right} at image {shift}")


def periodic_joints(net, framework, owners, remaining, anchors, axes):
    """Check each linker against its edge and each period against its sites."""
    actual = Counter()
    used = Counter()
    for (a, b, x, y, z), count in remaining.items():
        if owners[a][0] in net.node_indices:
            a, b, x, y, z = b, a, -x, -y, -z
        shift = np.array([x, y, z])
        # Along the rod or sheet the net does not fix the period. A bond
        # must reach the nearest copy there, with the net image held fixed.
        cell = framework.atoms.cell.array
        vector = (
            framework.atoms.positions[b]
            - framework.atoms.positions[a]
            + shift @ cell
        )
        _, shortest = find_mic(vector, cell, pbc=axes[b])
        if np.linalg.norm(vector) > shortest + 1e-6:
            raise Defect(f"wrong period of bond {a} to {b}")
        shift[axes[b]] = 0
        actual[owners[a], owners[b][0], tuple(shift)] += count
        used[a] += count
        used[b] += count
    if anchors != used:
        raise Defect("wrong atoms joined at periodic connection points")
    return actual


def relative_images(joints):
    """Remove a common translation from the ends of each linker copy."""
    origins = {}
    for linker, _, shift in joints:
        origins[linker] = min(origins.get(linker, shift), shift)
    return Counter(
        {
            (linker, node, tuple(np.subtract(shift, origins[linker]))): count
            for (linker, node, shift), count in joints.items()
        }
    )


def check_lengths(atoms, joints, doubts):
    """A warning about strain alone does not explain an impossible bond.

    One that the cell is too small for its atoms does. It says that the
    structure is not usable.
    """
    notes = " ".join(doubts).lower()
    if "not usable" in notes:
        return
    for pair in joints:
        distance = length(atoms, pair)
        if MIN_JOINT <= distance <= MAX_JOINT:
            continue
        problem = "long" if distance > MAX_JOINT else "short"
        if "unusual length" in notes or f"are {problem}er than" in notes:
            continue
        raise Defect(
            f"unreported {problem} joint {pair[:2]} ({distance:.3f} Å)"
        )


def joint_bonds(remaining):
    """After subtracting each input bond only single joints may remain."""
    joints = Counter()
    for (pair, kind), count in remaining.items():
        if count < 0 or (count and kind != "S"):
            image = tuple(map(int, pair))
            raise Defect(f"wrong internal bond or type, {image} {kind}")
        if count:
            joints[pair] = count
    return joints


def check_bonds(net, nodes, linker, framework, periodic):
    """Account for every atom and every internal and external bond once."""
    atoms = framework.atoms
    images = bond_images_of(framework)
    remaining = Counter()
    for (a, b), shift, kind in zip(
        framework.bonds, images, framework.bond_types, strict=True
    ):
        remaining[bond(a, b, shift), kind] += 1
    blocks, indices, owners, parts, axes = {}, {}, [], [], []
    expected, anchors = Counter(), Counter()
    bounds = averaged(b for b in (*nodes.values(), linker) if b is not None)
    for number, (slot, block, placed) in enumerate(
        pieces(net, nodes, linker, framework, periodic)
    ):
        real = block.atoms.numbers != 0
        start = len(owners)
        end = start + int(real.sum())
        if not np.array_equal(
            atoms.numbers[start:end], block.atoms.numbers[real]
        ):
            raise Defect(f"wrong atoms in slot {slot}")
        ids, inside = internal(block, placed, atoms, start, periodic, bounds)
        for key, types in inside.items():
            for kind in types:
                remaining[key, kind] -= 1
        blocks[slot], indices[slot] = block, ids
        owners.extend([(slot, number)] * (end - start))
        parts.extend((number, part) for part in block.parts[real])
        axes.extend(
            [block.atoms.pbc if block.periodicity else [False] * 3]
            * (end - start)
        )
        if periodic:
            anchors.update(ids[block.anchors])
            if not block.periodicity:
                i, j, image = net.get_edge_ends(slot)
                half = block.n_connection_points // 2
                expected[(slot, number), i, ZERO] += half
                expected[(slot, number), j, tuple(image)] += half
    if len(owners) != len(atoms):
        raise Defect("wrong atom count")
    joints = joint_bonds(remaining)
    axes = np.array(axes)
    if periodic:
        actual = periodic_joints(net, framework, owners, joints, anchors, axes)
        actual, expected = relative_images(actual), relative_images(expected)
    else:
        actual = joints
        expected.update(
            finite_joints(
                net, blocks, indices, framework.info["permutations"], actual
            )
        )
    if actual != expected:
        diff = expected - actual or actual - expected
        raise Defect(
            f"missing or unexpected bond with image {next(iter(diff))}"
        )
    _, groups = np.unique(parts, axis=0, return_inverse=True)
    doubts = pm.find_doubts(framework)
    check_lengths(atoms, joints, doubts)
    contacts(framework, groups, axes, images, doubts)


def check(net, nodes, linker, framework, path):
    """Check an unwrapped framework against the requested inputs."""
    atoms = framework.atoms
    if (
        not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
    ):
        raise Defect("nonfinite position or cell")
    if np.any(framework.bonds < 0) or np.any(framework.bonds >= len(atoms)):
        raise Defect("bond names a missing atom")
    cells = tuple(framework.info["supercell"])
    if cells != (1, 1, 1):
        net = net * cells
    periodic = bool(next(iter(nodes.values())).periodicity)
    check_bonds(net, nodes, linker, framework, periodic)
    check_cif(framework, path)


def attempt(case, path):
    """Treat only a reasoned refusal of a periodic arrangement as expected."""
    result = Result(case)
    try:
        net, nodes, linker = inputs(case)
        original = copy.deepcopy((net, nodes, linker))
        result.net = net.name
        result.nodes = {str(k): b.name for k, b in nodes.items()}
        result.synthetic = sum(
            n.startswith("artificial-") for n in result.nodes.values()
        )
        result.linker = linker.name if linker else ""
        edges = dict.fromkeys(
            map(tuple, net.unique_edge_types.tolist()), linker
        )
        builder = (
            pm.PeriodicBuilder()
            if case.kind in ("rods", "sheets")
            else pm.Builder()
        )
        try:
            framework = builder.build_by_type(net, nodes, edges, wrap=False)
        except PeriodicBuildError as error:
            if not str(error).strip() or not isinstance(
                builder, pm.PeriodicBuilder
            ):
                raise
            result.state, result.reason = "refused", str(error)
            return result
        check(*original, framework, path)
        result.state = "built"
    except Defect as error:
        result.state, result.reason = "defect", str(error)
    except Exception as error:  # noqa: BLE001 - unknown failures are class 2
        result.reason = f"{type(error).__name__}: {error}"
    return result


def serve(pipe, task, path):
    """Run one build at a time, leaving the deadline to the parent."""
    pm.log.console_log_handler.setLevel(logging.ERROR)
    warnings.simplefilter("ignore")
    while True:
        try:
            case = pipe.recv()
        except EOFError:
            return
        pipe.send(task(case, path))


class Worker:
    """Sample a single worker's footprint and replace it on failure."""

    def __init__(self, path, task):
        """Give the worker its own scratch file, cleaned by the parent."""
        self.path, self.task = path, task
        self.process = None
        self.case = None

    def close(self):
        """Reap even a process that stopped responding."""
        if self.process is not None:
            self.process.kill()
            self.process.join()
            self.pipe.close()
            self.process = None

    def start(self, case):
        """Send one case to an idle worker or a fresh process."""
        if (
            self.process is None
            or not self.process.is_alive()
            or memory_of(self.process.pid) > IDLE_BYTES
        ):
            self.close()
            ctx = multiprocessing.get_context("spawn")
            self.pipe, other = ctx.Pipe()
            self.process = ctx.Process(
                target=serve, args=(other, self.task, self.path), daemon=True
            )
            self.process.start()
            other.close()
        self.case = case
        self.start_time = time.monotonic()
        self.peak = 0
        self.pipe.send(case)

    def poll(self, seconds, gb):
        """Return a result when ready or when a limit has been crossed."""
        elapsed = time.monotonic() - self.start_time
        self.peak = max(self.peak, memory_of(self.process.pid) / 2**30)
        if elapsed > seconds or self.peak > gb:
            result = Result(
                self.case,
                state="stopped",
                reason="time" if elapsed > seconds else "memory",
            )
            self.close()
        else:
            # Windows reports a dead worker when it looks into the pipe,
            # the others when they read from it.
            try:
                if not self.pipe.poll():
                    return None
                result = self.pipe.recv()
            except (EOFError, ConnectionError):
                result = Result(
                    self.case, reason=f"worker exited ({self.process.exitcode})"
                )
                self.close()
        self.case = None
        result.seconds, result.gb = elapsed, self.peak
        return result


def run(cases, processes, task=attempt, seconds=SECONDS, gb=GB):
    """Yield completed attempts as they finish, including crashes and hangs."""
    todo = iter(cases)
    with TemporaryDirectory() as folder:
        workers = [
            Worker(Path(folder) / f"{n}.cif", task) for n in range(processes)
        ]
        try:
            active = workers.copy()
            while active:
                for worker in active.copy():
                    if worker.case is None:
                        case = next(todo, None)
                        if case is None:
                            active.remove(worker)
                            continue
                        worker.start(case)
                    result = worker.poll(seconds, gb)
                    if result is not None:
                        yield result
                time.sleep(0.02)
        finally:
            for worker in workers:
                worker.close()


def size(name):
    """Estimate the work from the asymmetric unit and space group."""
    from pormake.nets.space_groups import symmetry_operations

    lines = (database().topo_dir / f"{name}.cgd").read_text().splitlines()
    group = next(
        (
            line.split(maxsplit=1)[1]
            for line in lines
            if line.strip().startswith("GROUP ")
        ),
        "P1",
    )
    try:
        operations = len(symmetry_operations(group)[0])
    except ValueError:
        operations = 1
    return sum(line.strip().startswith("NODE ") for line in lines) * operations


def sample(items, limit):
    """Select distinct names before expanding indexed products."""
    items = sorted(items)
    return (
        random.Random(4).sample(items, limit)
        if limit and limit < len(items)
        else items
    )


def plan(limit):
    """Start with large nets and periodic blocks with many sites."""
    db = database()
    names = sample(db.topology_list, limit)
    blocks = sample(db.bb_list, limit)
    index = {e.name: e for e in pm.find_periodic_blocks()}
    entries = [
        index[n]
        for kind in ("rod", "sheet")
        for n in sample([n for n, e in index.items() if e.kind == kind], limit)
    ]
    nets = [Case("nets", n) for n in sorted(names, key=size, reverse=True)]
    periodic = [
        case
        for e in sorted(
            entries, key=lambda e: e.n_connection_points, reverse=True
        )
        for case in periodic_cases(e)
    ]
    first = [
        case
        for pair in itertools.zip_longest(nets, periodic)
        for case in pair
        if case is not None
    ]
    return first, [Case("building blocks", b) for b in blocks]


def identity(first, blocks, limit):
    """Key the journal on the commit, program, selected cases and RCSR input."""
    if record.git(
        "status", "--porcelain", "--", "src/pormake", "pyproject.toml"
    ):
        raise RuntimeError("commit the changes of the package first")
    key = hashlib.sha256(Path(__file__).read_bytes())
    key.update(record.hash_sources().encode())
    key.update(record.git("rev-parse", "HEAD").encode())
    key.update(repr((first, blocks, limit)).encode())
    layers = database().rcsr.cache_dir / "2dall.txt"
    if layers.exists():
        key.update(layers.read_bytes())
    return key.hexdigest()


def completed(stream):
    """Recover whole lines only. A killed writer may leave one partial line."""
    stream.seek(0)
    done = {}
    while line := stream.readline():
        if not line.endswith(b"\n"):
            stream.truncate(stream.tell() - len(line))
            break
        row = json.loads(line)
        case = Case(**row.pop("case"))
        done[case] = Result(case, **row)
    return done


def covered_blocks(results):
    """Credit linkers on edges and nodes on nodes of successful net builds."""
    covered = set()
    for r in results:
        if r.case.kind == "nets" and r.state == "built":
            covered.update(
                n for n in r.nodes.values() if n not in by_degree()[2]
            )
            if r.linker:
                covered.add(r.linker)
    return covered


def run_twice(cases, processes):
    """Yield completed attempts, and those that took too long once more, alone.

    Others that run at the same time make a build slower than it is for a user.
    """
    late = []
    for result in run(cases, processes):
        if result.state == "stopped" and result.reason == "time":
            late.append(result.case)
        yield result
    if processes > 1:
        for result in run(late, 1):
            if result.state == "stopped":
                result.reason += ", also alone"
            yield result


def measure(out, limit, processes):
    """Try remaining blocks only after all net choices are known."""
    first, blocks = plan(limit)
    # The layer nets for rods and some nodes are in RCSR. Resolve the
    # cache before hashing it, so the first download does not spoil a run.
    if not database().rcsr.offline:
        database().rcsr.descriptions(2)
    key = identity(first, blocks, limit)
    out.mkdir(exist_ok=True, parents=True)
    log = out / f"builds-{key}.jsonl"
    with log.open("a+b") as stream:
        done = completed(stream)
        for group in (first, blocks):
            covered = covered_blocks(done.values())
            todo = [
                c
                for c in group
                if (c not in done or done[c].reason == "time")
                and not (c.kind == "building blocks" and c.name in covered)
            ]
            for result in run_twice(todo, processes):
                done[result.case] = result
                stream.write((json.dumps(asdict(result)) + "\n").encode())
                stream.flush()
    if identity(first, blocks, limit) != key:
        raise RuntimeError("inputs changed during the measurement")
    return list(done.values()), blocks


def describe(r):
    """Identify the requested recipe even if the worker died before fitting."""
    kind = {"crash": "class 2", "defect": "class 1", "stopped": "stopped"}[
        r.state
    ]
    recipe = [r.case.name]
    if r.net and r.net != r.case.name:
        recipe.append(r.net)
    elif r.case.net:
        recipe.append(r.case.net)
    recipe.extend(f"{t}={name}" for t, name in r.nodes.items())
    if r.linker or r.case.linker:
        recipe.append(r.linker or r.case.linker)
    return f"{kind}, {' '.join(recipe)}. {' '.join(r.reason.split())}"


def summary(results, blocks):
    """Count distinct targets, with one successful pair enough for a rod."""
    tried, built = defaultdict(set), defaultdict(set)
    notes = []
    for r in results:
        tried[r.case.kind].add(r.case.name)
        if r.state == "built":
            built[r.case.kind].add(r.case.name)
        elif r.state != "refused":
            notes.append(describe(r))
    wanted = {c.name for c in blocks}
    built["building blocks"].update(covered_blocks(results) & wanted)
    tried["building blocks"].update(built["building blocks"])
    values = {
        "serious defects": sum(r.state in ("defect", "crash") for r in results),
        "longest build in minutes": max((r.seconds for r in results), default=0)
        / 60,
        "largest memory in GB": max((r.gb for r in results), default=0),
    }
    for kind in ("nets", "building blocks", "rods", "sheets"):
        values[kind] = len(tried[kind])
        share = 100 * len(built[kind]) / max(1, values[kind])
        if kind in ("nets", "building blocks"):
            values[kind + " that were built in %"] = share
        else:
            notes.append(
                f"Built {len(built[kind])} of {values[kind]} {kind} "
                f"({share:.2f} %)."
            )
    artificial = sum(r.synthetic for r in results)
    notes.append(f"Used artificial nodes for {artificial} node types.")
    notes.append(
        "Nodes were fitted by RMSD, linkers placed on edges and caps "
        "on the two ends of a missing linker."
    )
    return values, notes


def main(arguments: Sequence[str]) -> None:
    """Measure all builds or a repeatable trial of each group."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument(
        "--limit",
        type=int,
        help="sample N nets, N blocks, N rods and N sheets",
    )
    args = parser.parse_args(arguments)
    if args.processes < 1 or (args.limit is not None and args.limit < 1):
        parser.error("processes and limit must be positive")
    results, blocks = measure(args.out, args.limit, args.processes)
    values, notes = summary(results, blocks)
    is_trial = args.limit is not None
    record.write_outcome(args.out, 4, values, notes, is_trial=is_trial)
