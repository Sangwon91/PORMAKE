"""Find nets by the numbers of neighbors of their nodes.

Whoever has building blocks asks first which nets take them, and that depends
on their connection points. The files of the nets tell these numbers, so no net
has to be built to compare them.
"""

import functools
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

from ..nets.cgd import read_cgd_nets
from ..nets.net import AmbiguousNetError, NetDescription
from ..nets.topology import Topology
from ..platform.log import logger, only_warnings

# Bundled nets whose names RCSR does not use (December 2026), and the names of the same
# nets in RCSR. Scripts load them by both. src/pormake/database/net_identity.py proves
# that they are the same. RCSR does not have elv at all.
RCSR_NAMES = {
    "ast-a": "ats-a",
    "bph": "raa",
    "cua-d": "cal-d",
    "cuz": "eye",
    "dnadnj-a": "dna",
    "fff-a": "tfy-a",
    "ftee-a": "tee-a",
    "lcw_component_3": "qka",
    "mhq": "mhq-z",
    "nia-a-d": "nia-d-a",
    "pry": "pyr",
    "raf": "raa",
    "rag": "rab",
    "test-": "dnb",
    "twf-t": "ftw-t",
}


@dataclass(frozen=True)
class NetSummary:
    """Overview of a net, to choose one.

    Attributes
    ----------
    name : str
        Name for :meth:`Database.get_topology
        <pormake.database.Database.get_topology>`.
    coordination_numbers : tuple of int
        Number of neighbors of the nodes of type 0, 1, and so on.
    n_edge_types : int or None
        Number of symmetry edge classes. Edges joining the same node types
        can belong to different classes.
        ``None`` if the source leaves out the edges, and they depend on the
        number of interpenetrating nets, ``copies``.
    periodicity : int
        3 for nets, 2 for layers, 1 for rods.
    """

    name: str
    coordination_numbers: tuple[int, ...]
    n_edge_types: int | None
    periodicity: int


class NetFiles:
    """Read the ``.cgd`` files of a directory, each one once."""

    def __init__(self, directory: Path) -> None:
        """Read nothing yet."""
        self._directory = directory
        self._known: dict[tuple[str, int], NetDescription | str] = {}

    def descriptions(self) -> dict[str, NetDescription]:
        """Return the nets by name, and warn of files without a readable one."""
        known, nets = {}, {}
        for path in sorted(self._directory.glob("*.cgd")):
            try:
                key = path.stem, path.stat().st_mtime_ns
            except FileNotFoundError:
                continue  # It was deleted in the meantime.
            known[key] = net = self._known.get(key) or _read(path)
            if isinstance(net, str):
                logger.warning("The net in %s is skipped: %s", path.name, net)
            else:
                nets[path.stem] = net
        self._known = known
        return nets


def _read(path: Path) -> NetDescription | str:
    """Return the net in a file, or why there is none."""
    try:
        (net,) = read_cgd_nets(path)
    except (OSError, ValueError) as error:
        return str(error) or type(error).__name__
    return net


def search(
    nets: Mapping[str, NetDescription],
    coordination_numbers: Iterable[int],
    periodicity: int | None = None,
) -> list[NetSummary]:
    """Return the nets whose nodes have the wanted numbers of neighbors.

    See :meth:`Database.find_topologies
    <pormake.database.Database.find_topologies>`.
    """
    numbers = list(coordination_numbers)
    if not numbers or not all(
        isinstance(n, Integral) and n > 0 for n in numbers
    ):
        raise ValueError(
            f"coordination numbers must be positive integers: {numbers}"
        )
    if periodicity not in (None, 1, 2, 3):
        raise ValueError(f"periodicity must be 1, 2, or 3: {periodicity!r}")
    wanted = Counter(map(int, numbers))
    found = []
    for name, net in nets.items():
        present = Counter(node.coordination_number for node in net.nodes)
        if (
            periodicity not in (None, net.periodicity)
            or present.keys() != wanted.keys()
            or not present >= wanted
        ):
            continue
        n_edge_types: int | None = len(net.edges)
        # Every fourth record of a rod contradicts itself, and rods are few.
        if not net.edges or net.periodicity == 1:
            n_edge_types = _count_edge_types(net)
        if n_edge_types != 0:
            by_type = tuple(node.coordination_number for node in net.nodes)
            found.append(
                NetSummary(name, by_type, n_edge_types, net.periodicity)
            )
    numbers_of = {net.name: sorted(net.coordination_numbers) for net in found}
    return sorted(
        # A file with an old name can also be a net of the user.
        (
            net
            for net in found
            if numbers_of.get(RCSR_NAMES.get(net.name, ""))
            != numbers_of[net.name]
        ),
        key=_complexity,
    )


def _complexity(net: NetSummary) -> tuple[bool, bool, int, int, str]:
    """Return what to sort by, so that the nets of most materials come first.

    RCSR names a net after another one if it was derived from it: ``pcu-a``
    has a polyhedron in place of each node, ``pcu-c`` is two nets.
    """
    is_known = net.n_edge_types is not None
    return (
        not is_known,
        "-" in net.name,
        len(net.coordination_numbers),
        net.n_edge_types or 0,
        net.name,
    )


@functools.lru_cache(maxsize=4096)
def _count_edge_types(net: NetDescription) -> int | None:
    """Build a net to count its kinds of edges.

    Returns
    -------
    int or None
        0 if the description contradicts itself, ``None`` if it fits several
        numbers of interpenetrating nets.
    """
    try:
        with only_warnings():
            topology = Topology.from_net(net)
    except AmbiguousNetError:
        return None
    except ValueError:
        return 0
    return len(set(topology.node_types[topology.edge_indices].tolist()))
