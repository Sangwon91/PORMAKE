"""Tell which known nets a net from a file consists of."""

from collections import Counter

from ..database import Database
from ..database.net_identity import components, graph_from_topology, identify
from ..nets.rcsr import RcsrError
from ..nets.topology import Topology
from .messages import Facts


def known_nets(database: Database) -> Database:
    """Return a database that holds all nets to compare with.

    It downloads nothing any more, so it can be handed to a process that may
    be stopped at any moment. If the nets of RCSR are not available, it has
    ``download`` switched off.
    """
    if database.download:
        try:
            # Reads the data, downloading what is missing.
            database.rcsr_topology_list  # noqa: B018
        except RcsrError:
            return Database(database.topo_dir, database.bb_dir, download=False)
    return database


def describe_identity(topology: Topology, database: Database) -> Facts:
    """Name the separate nets that a net consists of.

    Comparing takes seconds, and longer for large nets, so call this in a
    process with limits.

    Returns
    -------
    dict
        ``pieces`` has an entry for each net that differs from the others:
        how many there are (``count``), its ``names``, the common one first,
        and the names of nets that could not be ruled out (``undecided``).
        ``rcsr`` tells whether the nets of RCSR were among the known ones.
    """
    counts = Counter[tuple[tuple[str, ...], tuple[str, ...]]]()
    for piece in components(graph_from_topology(topology)):
        known = identify(piece.graph, database)
        counts[known.names, known.undecided] += piece.copies
    return {
        "pieces": [
            {"count": count, "names": names, "undecided": undecided}
            for (names, undecided), count in counts.most_common()
        ],
        "rcsr": database.download,
    }
