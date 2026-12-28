"""Lower the symmetry of a net so that more blocks can be chosen freely.

A net has one node type (or edge type) per set of slots that its space
group maps onto each other, and a building block is assigned per type. In
``pcu`` every node is equivalent, so every node gets the same block, although
MOF-5 needs its nodes to alternate between two orientations. Removing some
symmetry operations makes slots that were equivalent independent, and each
independent set becomes a type of its own.

This module removes operations one *maximal subgroup* at a time, i.e. by the
smallest possible steps, as in the group-subgroup tables of International
Tables A1. Repeating the step gives a ladder that ends in P1, where every
slot is its own type:

>>> import pormake as pm
>>> database, builder = pm.Database(), pm.Builder()
>>> net = database.get_topology("pcu") * 2  # Pm-3m, 8 nodes per cell
>>> steps = pm.maximal_subgroups(net)
>>> for step in steps:
...     print(step)
Fm-3m (k, index 2): 2 node types, 1 edge type
...
>>> checkerboard = pm.lower_symmetry(net, steps[0])
>>> zinc, copper, linker = map(database.get_bb, ("N16", "N214", "E14"))
>>> nodes = {0: zinc, 1: copper}
>>> mof = builder.build_by_type(checkerboard, nodes, {(0, 1): linker})

Only patterns that repeat with the unit cell of the topology can be described,
so take a supercell first (``net * 2``) to let neighbouring cells differ.

A subgroup does not always split a set of slots: ``P432`` maps the nodes and
edges of ``pcu`` onto each other just as ``Pm-3m`` does. Such a step is listed
because further steps start from it, but it changes no type; see
:attr:`SymmetryReduction.splits`.

Edges split too. Where edges of different symmetry join the same two node
types, name them by their symmetry class instead, a negative number: that of
edge slot ``i`` is ``topology.node_types[i]``.

>>> [step] = [step for step in steps if step.space_group == "P4/mmm"]
>>> layered = pm.lower_symmetry(net, step)
>>> pillar = database.get_bb("E34")
>>> mof = builder.build_by_type(layered, {0: zinc}, {-1: linker, -2: pillar})

``topology.describe(symmetry_edge_type=True)`` lists the classes.

Notes
-----
The symmetry group is handled modulo the lattice of the unit cell, which makes
it finite: ``n_p`` point operations times ``n_t`` translations (centring
translations, and the lost primitive translations in a supercell). By
Hermann's theorem a maximal subgroup keeps either

* all translations (*translationengleiche*, ``t``) and loses point operations:
  these are the maximal subgroups of the point group, found by exhaustive
  search (at most 48 elements); or
* all point operations (*klassengleiche*, ``k``) and loses translations: the
  translations kept form a maximal sublattice invariant under the point group,
  and the subgroups with that sublattice are the solutions of a linear system
  over the integers modulo a prime.

Both searches are complete, so :func:`maximal_subgroups` returns *every*
maximal subgroup that contains the lattice of the cell, one representative per
conjugacy class.
"""

import itertools
from dataclasses import dataclass, field
from typing import override

import numpy as np
from numpy.typing import NDArray

from ..platform.input_checks import check_type
from .group_names import name_space_group
from .operations import (
    IDENTITY,
    NetGroup,
    NetSlots,
    NotASymmetry,
    OperationArrays,
    Operations,
    subgroups_of,
)
from .topology import Topology, check_topology

# Key in ``atoms.info`` under which a lowered net stores its symmetry group.
INFO_KEY = "symmetry_operations"


class _StoredGroup(OperationArrays):
    """What a lowered net stores: operations, and the cell they refer to."""

    cell: NDArray[np.float64]
    n_slots: int


@dataclass(frozen=True)
class SymmetryReduction:
    """One step down in symmetry, from a net to a maximal subgroup.

    Attributes
    ----------
    space_group : str
        Symbol of the subgroup in its standard setting, e.g. ``"P4/mmm"``.
    space_group_number : int
        Number of the subgroup in International Tables.
    index : int
        Index of the subgroup: how many times fewer operations it has.
    kind : str
        ``"t"`` if the translations are kept, ``"k"`` if the point
        operations are kept.
    n_conjugates : int
        Number of subgroups equivalent to this one by symmetry of the net
        (e.g. 3 for the choice of a tetragonal axis in a cubic net). They
        give the same pattern in another orientation, so only one is listed.
    node_types : tuple of int
        New type of every node slot, in the order of
        ``topology.node_indices``.
    edge_types : tuple of int
        New symmetry class (negative) of every edge slot, in the order of
        ``topology.edge_indices``.
    splits : bool
        Whether the step creates any new node or edge type.
    operations : dict of str to numpy.ndarray
        The subgroup itself, relative to the cell of the topology. Kept for
        :func:`lower_symmetry`.
    """

    space_group: str
    space_group_number: int
    index: int
    kind: str
    n_conjugates: int
    node_types: tuple[int, ...]
    edge_types: tuple[int, ...]
    splits: bool
    operations: OperationArrays = field(repr=False, compare=False)

    @override
    def __str__(self) -> str:
        """Return a one-line summary, e.g. to list the options."""
        n = len(set(self.node_types))
        e = len(set(self.edge_types))
        return (
            f"{self.space_group} ({self.kind}, index {self.index}): "
            f"{n} node type{'s' * (n != 1)}, {e} edge type{'s' * (e != 1)}"
        )


def maximal_subgroups(topology: Topology) -> list[SymmetryReduction]:
    """List the smallest possible steps down in symmetry.

    Starts from the group stored by :func:`lower_symmetry` or, for a net that
    was never lowered, from all symmetry operations that keep the cell, the
    connectivity and the slot types.

    Parameters
    ----------
    topology : Topology
        Net to lower. Take a supercell first to allow longer repeats. If the
        supercell is less symmetric than the net (``pcu * (2, 1, 1)`` is
        tetragonal), the operations it breaks are already lost, and each
        step contains the splitting this causes.

    Returns
    -------
    list of SymmetryReduction
        One entry per conjugacy class of maximal subgroups; steps that split
        slots come first, then by increasing index. Empty if no symmetry
        is left.
    """
    check_topology(topology)
    net = NetSlots(topology)
    group = _current_group(topology, net)

    reductions = []
    for kind, members, n_conjugates in subgroups_of(group):
        operations = group.subset(members)
        node_types, edge_types = _split_types(topology, group, members)
        name, number = name_space_group(topology.atoms.cell.array, operations)
        n_old = len(set(topology.atoms.get_tags()))
        n_new = len(set(node_types)) + len(set(edge_types))
        reductions.append(
            SymmetryReduction(
                space_group=name,
                space_group_number=number,
                index=group.order // len(members),
                kind=kind,
                n_conjugates=n_conjugates,
                node_types=node_types,
                edge_types=edge_types,
                splits=n_new > n_old,
                operations=operations.arrays(),
            )
        )

    reductions.sort(
        key=lambda r: (not r.splits, r.index, -r.space_group_number)
    )
    return reductions


def lower_symmetry(
    topology: Topology, reduction: SymmetryReduction
) -> Topology:
    """Return the net with the slot types of a lower symmetry.

    Slots, their order, positions and neighbours stay as they are; only the
    types and the space-group symbol change. The result remembers its
    symmetry group (in ``atoms.info``), so the function can be applied again
    to a reduction of the result.

    Parameters
    ----------
    topology : Topology
        The net that was given to :func:`maximal_subgroups`. Not modified.
    reduction : SymmetryReduction
        One of the steps returned for it.

    Returns
    -------
    Topology
        The lowered net.

    Raises
    ------
    ValueError
        If the reduction was computed for a different net.

    Examples
    --------
    In ``pcu`` all nodes are equivalent. After this step, neighbors can get
    different blocks:

    >>> import pormake as pm
    >>> net = pm.Database().get_topo("pcu") * 2
    >>> steps = pm.maximal_subgroups(net)
    >>> print(steps[0])
    Fm-3m (k, index 2): 2 node types, 1 edge type
    >>> net.unique_node_types, pm.lower_symmetry(net, steps[0]).unique_node_types
    (array([0]), array([0, 1]))
    """
    check_topology(topology)
    check_type(
        reduction, SymmetryReduction, "one of maximal_subgroups(topology)"
    )
    tags = np.empty(topology.n_slots, dtype=int)
    n_types = (len(reduction.node_types), len(reduction.edge_types))
    if n_types != (topology.n_nodes, topology.n_edges):
        raise ValueError(
            f"The reduction to {reduction.space_group} belongs to a net with "
            f"{n_types[0]} nodes and {n_types[1]} edges, but {topology.name} "
            f"has {topology.n_nodes} and {topology.n_edges}."
        )
    tags[topology.node_indices] = reduction.node_types
    tags[topology.edge_indices] = reduction.edge_types

    old_type_of = dict(zip(tags, topology.atoms.get_tags(), strict=True))
    if any(
        old_type_of[new] != old
        for new, old in zip(tags, topology.atoms.get_tags(), strict=True)
    ):
        raise ValueError(
            f"The reduction to {reduction.space_group} merges slots that have "
            f"different types in {topology.name}. Use a reduction computed "
            "for this topology."
        )
    # The same types can belong to several groups, so they do not tell all.
    if not _is_subgroup(
        Operations(**reduction.operations),
        _current_group(topology, NetSlots(topology)).operations,
    ):
        raise ValueError(
            f"{reduction.space_group} is not a subgroup of "
            f"{topology.spacegroup}, the current symmetry of {topology.name}. "
            "Use a reduction computed for this topology."
        )
    return _with_types(
        topology, tags, reduction.space_group, reduction.operations
    )


def to_p1(topology: Topology) -> Topology:
    """Return the net without symmetry, where every slot is its own type.

    Parameters
    ----------
    topology : Topology
        Any net. Not modified.

    Returns
    -------
    Topology
        The same net in P1. Nodes are numbered 0, 1, ... and edges -1,
        -2, ..., grouped by their former types.
    """
    check_topology(topology)
    slots = np.arange(topology.n_slots)
    node_types, edge_types = _refine_types(topology, slots)
    tags = np.empty(topology.n_slots, dtype=int)
    tags[topology.node_indices] = node_types
    tags[topology.edge_indices] = edge_types
    return _with_types(topology, tags, "P1", IDENTITY.arrays())


def _with_types(
    topology: Topology,
    tags: NDArray[np.int64],
    space_group: str,
    operations: OperationArrays,
) -> Topology:
    """Copy a net and give the copy new tags and a new symmetry group."""
    lowered = topology.copy()
    lowered.atoms.set_tags(tags)
    lowered.atoms.info["spacegroup"] = space_group
    # ``atoms.info`` is the one place that Topology.copy, pickling and
    # supercells all carry along. The cell tells later whether the operations
    # still refer to the current axes.
    stored: _StoredGroup = {
        "cell": lowered.atoms.cell.array.copy(),
        "n_slots": lowered.n_slots,
        "rotations": operations["rotations"].copy(),
        "offsets": operations["offsets"].copy(),
        "translations": operations["translations"].copy(),
    }
    lowered.atoms.info[INFO_KEY] = stored
    lowered.spacegroup = space_group
    lowered.calculate_properties()
    return lowered


def _split_types(
    topology: Topology, group: NetGroup, members: NDArray[np.int64]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the types that a subgroup gives to nodes and to edges."""
    # The images of a slot under a group are its orbit, so the smallest image
    # is a label shared by exactly the equivalent slots.
    return _refine_types(topology, group.slot_permutations[members].min(axis=0))


def _refine_types(
    topology: Topology, labels: NDArray[np.integer]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Number the classes of slots that share both old type and label.

    Classes are numbered in the order of the old types and then of their
    first slot, so types keep their order when they split.
    """
    tags = topology.atoms.get_tags()

    def number(
        slots: NDArray[np.int64], old_types: NDArray[np.int64]
    ) -> list[int]:
        keys = list(
            zip(old_types.tolist(), labels[slots].tolist(), strict=True)
        )
        first: dict[tuple[int, int], int] = {}
        for slot, key in zip(slots.tolist(), keys, strict=True):
            first.setdefault(key, slot)
        order = sorted(first, key=lambda key: (key[0], first[key]))
        rank = {key: i for i, key in enumerate(order)}
        return [rank[key] for key in keys]

    nodes, edges = topology.node_indices, topology.edge_indices
    node_types = tuple(number(nodes, tags[nodes]))
    edge_types = tuple(-1 - i for i in number(edges, -tags[edges]))
    return node_types, edge_types


def _is_subgroup(operations: Operations, group: Operations) -> bool:
    """Return whether a group contains all operations of another."""
    index = {r.tobytes(): i for i, r in enumerate(group.rotations)}
    keys = [r.tobytes() for r in operations.rotations]
    if any(key not in index for key in keys):
        return False
    found = [index[key] for key in keys]
    shifts = np.vstack(
        [operations.offsets - group.offsets[found], operations.translations]
    )
    differences = shifts[:, None] - group.translations
    differences -= np.rint(differences)
    # Both come from the same positions, so only rounding errors differ.
    return bool((np.abs(differences).max(axis=2).min(axis=1) < 1e-6).all())


def _current_group(topology: Topology, net: NetSlots) -> NetGroup:
    """Return the stored group of a lowered net, or else find the group."""
    stored = topology.atoms.info.get(INFO_KEY)
    if stored is not None:
        operations = _for_current_cell(stored, net)
        if operations is not None:
            try:
                return NetGroup(operations, net)
            except NotASymmetry:
                # The types or positions were edited after lowering.
                pass
    return NetGroup(net.symmetry(), net)


def _for_current_cell(stored: _StoredGroup, net: NetSlots) -> Operations | None:
    """Express stored operations in the cell of ``net``.

    Returns None unless that is the cell they were stored for or a supercell
    of it along the same axes. Operations that do not keep the
    supercell are left out; the translations that it no longer contains are
    added.
    """
    operations = Operations(
        stored["rotations"], stored["offsets"], stored["translations"]
    )
    multiple = net.cell @ np.linalg.inv(stored["cell"])
    m = np.rint(np.diag(multiple))
    if not np.allclose(multiple, np.diag(m), atol=1e-6):
        return None  # The axes were changed, e.g. scaled to building blocks.
    if (m < 1).any() or stored["n_slots"] * m.prod() != net.n_slots:
        return None  # Scaled by a whole number, but not repeated.

    rotations = operations.rotations * m / m[:, None]
    keep = (rotations == np.rint(rotations)).all(axis=(1, 2))
    lost = np.array(list(itertools.product(*(range(int(k)) for k in m))))
    translations = (operations.translations + lost[:, None]).reshape(-1, 3)
    return Operations(
        rotations[keep].astype(int),
        operations.offsets[keep] / m,
        translations / m,
    )
