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

from ..log import logger, only_warnings
from ..nets.cgd import read_cgd_nets
from ..nets.net import NetDescription
from ..nets.topology import Topology


@dataclass(frozen=True)
class NetSummary:
    """What to know about a net before it is chosen.

    Attributes
    ----------
    name : str
        Name for :meth:`Database.get_topology
        <pormake.database.Database.get_topology>`.
    coordination_numbers : tuple of int
        Number of neighbors of the nodes of type 0, 1, and so on.
    n_edge_types : int or None
        How many kinds of edges the symmetry of the net tells apart. ``None``
        if the source leaves out the edges and they cannot be found.
    periodicity : int
        3 for nets, 2 for layers, 1 for rods.
    """

    name: str
    coordination_numbers: tuple[int, ...]
    n_edge_types: int | None
    periodicity: int


class NetFiles:
    """Read the ``.cgd`` files of a directory, each one once."""

    def __init__(self, directory: Path):
        """Read nothing yet."""
        self._directory = directory
        self._known: dict[tuple[str, int], NetDescription | None] = {}

    def descriptions(self) -> dict[str, NetDescription]:
        """Return the nets by name. Files without one readable net are left out."""
        known = {}
        for path in sorted(self._directory.glob("*.cgd")):
            key = path.stem, path.stat().st_mtime_ns
            if key not in self._known:
                self._known[key] = _read(path)
            known[key] = self._known[key]
        self._known = known
        return {name: net for (name, _), net in known.items() if net}


def _read(path: Path) -> NetDescription | None:
    """Read the net in a file, or say why it is left out."""
    try:
        (net,) = read_cgd_nets(path)
    except (OSError, ValueError) as error:
        logger.warning("The net in %s is left out: %s", path.name, error)
        return None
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
            periodicity in (None, net.periodicity)
            and present.keys() == wanted.keys()
            and present >= wanted
        ):
            found.append(
                NetSummary(
                    name,
                    tuple(node.coordination_number for node in net.nodes),
                    len(net.edges) or _count_edge_types(net),
                    net.periodicity,
                )
            )
    return sorted(found, key=_complexity)


def _complexity(net: NetSummary) -> tuple:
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
    """Count the kinds of edges of a net whose source leaves out the edges."""
    try:
        with only_warnings():
            topology = Topology.from_net(net)
    except ValueError:
        return None
    return len(set(topology.node_types[topology.edge_indices].tolist()))
