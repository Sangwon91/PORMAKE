"""Access to the bundled topology and building-block libraries.

This module exposes :class:`Database`, the lookup layer that lets users
fetch reference nets and molecular fragments by name instead of dealing
with raw ``.cgd``/``.xyz`` files. It is usually the first object a caller
touches: the topologies and building blocks it returns are the inputs the
:class:`~pormake.builder.Builder` assembles into a framework. Topologies that
are not on disk come from RCSR through :mod:`pormake.rcsr`.
"""

import threading
import warnings
from pathlib import Path

from . import single_atoms
from .building_block import BuildingBlock
from .log import logger
from .rcsr import (
    RcsrClient,
    RcsrError,
    TopologyNotFoundError,
    did_you_mean,
)
from .topology import Topology

# Not part of the database, which could not be pickled with a lock.
_CREATING_CLIENT = threading.Lock()


class BuildingBlockNotFoundError(KeyError):
    """No building block has the requested name."""

    def __str__(self) -> str:
        """Return the message; ``KeyError`` would return its ``repr``."""
        return str(self.args[0])


def _check_topology_name(name: str) -> None:
    """Refuse names that would address a file outside the directory.

    Raises
    ------
    ValueError
        If ``name`` is empty or contains a path.
    """
    # The colon would select a drive on Windows.
    if not name or ".." in name or not set(name).isdisjoint("/\\:\0"):
        raise ValueError(f"invalid topology name: {name!r}")


class Database:
    """Load the bundled topology and building-block libraries by name.

    PORMAKE ships a ``database/`` directory containing abstract nets as
    ``.cgd`` files and molecular building blocks as ``.xyz`` files.
    ``Database`` is the central registry that resolves names to fully
    constructed :class:`~pormake.topology.Topology` and
    :class:`~pormake.building_block.BuildingBlock` objects, so the rest
    of the assembly pipeline can request components by short name
    instead of file path.

    By default it points at the packaged ``database/topologies`` and
    ``database/bbs`` folders, but custom directories may be supplied to
    work with user-provided libraries.

    Parameters
    ----------
    topo_dir : str or pathlib.Path, optional
        Directory holding topology ``.cgd`` files. If ``None``, the bundled
        ``database/topologies`` directory is used.
    bb_dir : str or pathlib.Path, optional
        Directory holding building-block ``.xyz`` files. If ``None``,
        the bundled ``database/bbs`` directory is used.
    download : bool, optional
        Whether :meth:`get_topology` may take a net that is not in
        ``topo_dir`` from RCSR, downloading its data on first use. See
        :class:`~pormake.rcsr.RcsrClient` for the cache and offline
        settings.

    Attributes
    ----------
    topo_dir : pathlib.Path
        Resolved directory of topology files.
    bb_dir : pathlib.Path
        Resolved directory of building-block files.

    Raises
    ------
    FileNotFoundError
        If either resolved directory does not exist.
    """

    def __init__(self, topo_dir=None, bb_dir=None, download=True):
        """Resolve and validate the topology/building-block directories."""
        db_path = Path(__file__).parent / "database"

        if topo_dir is None:
            self.topo_dir = db_path / "topologies"
            logger.debug("Default topology DB is loaded.")
        else:
            self.topo_dir = Path(topo_dir)
            logger.debug(f"topo_dir type is changed to {type(self.topo_dir)}")

        if bb_dir is None:
            self.bb_dir = db_path / "bbs"
            logger.debug("Default building block DB is loaded.")
        else:
            self.bb_dir = Path(bb_dir)
            logger.debug(f"bb_dir type is changed to {type(self.bb_dir)}")

        for directory in (self.topo_dir, self.bb_dir):
            if not directory.exists():
                raise FileNotFoundError(f"{directory} does not exist.")

        self.download = download
        self._rcsr_client = None

    @property
    def _rcsr(self):
        """RcsrClient: Created on first use, as most sessions need none."""
        with _CREATING_CLIENT:
            if self._rcsr_client is None:
                self._rcsr_client = RcsrClient()
            return self._rcsr_client

    def _get_topology_list(self):
        """Return the names of all topologies in ``topo_dir``.

        Returns
        -------
        list of str
            Sorted stems (names without extension) of every ``.cgd`` file
            in the topology directory.
        """
        return sorted(p.stem for p in self.topo_dir.glob("*.cgd"))

    @property
    def topology_list(self):
        """list of str: Names of the topologies in ``topo_dir``."""
        return self._get_topology_list()

    @property
    def topo_list(self):
        """list of str: Convenience alias for :attr:`topology_list`."""
        return self._get_topology_list()

    def _get_bb_list(self):
        """Return the names of all building blocks in ``bb_dir``.

        Returns
        -------
        list of str
            Sorted stems (names without extension) of every ``.xyz`` file
            in the building-block directory.
        """
        return sorted(p.stem for p in self.bb_dir.glob("*.xyz"))

    @property
    def building_block_list(self):
        """list of str: Names of all available building blocks."""
        return self._get_bb_list()

    @property
    def bb_list(self):
        """list of str: Convenience alias for :attr:`building_block_list`."""
        return self._get_bb_list()

    @property
    def rcsr_topology_list(self):
        """list of str: Names of the topologies available from RCSR.

        Downloads the RCSR data that is not cached yet.
        """
        return self._rcsr.names()

    def update_topologies(self):
        """Download the RCSR data that changed since it was cached.

        Raises
        ------
        pormake.rcsr.RcsrError
            If offline, or the data cannot be downloaded.
        """
        self._rcsr.update()

    def serialize(self):
        """Do nothing; kept so that old scripts keep running.

        Topologies used to be pickled next to their ``.cgd`` files. Parsing
        is fast enough now, and stale pickles were loaded silently.
        """
        warnings.warn(
            "Database.serialize() does nothing and will be removed.",
            DeprecationWarning,
            stacklevel=2,
        )

    def get_topology(self, name, *, copies=None):
        """Load a topology by name.

        ``<name>.cgd`` in ``topo_dir`` is used if it exists, otherwise the
        RCSR net of that name (unless ``download`` is false).

        Parameters
        ----------
        name : str
            Topology name without extension (e.g. ``"pcu"``).
        copies : int, optional
            Number of interpenetrating nets, for the few sources that fit
            several and do not say which. The error message lists them.

        Returns
        -------
        pormake.topology.Topology
            The requested topology.

        Raises
        ------
        ValueError
            If ``name`` contains a path, or the net is malformed or does
            not reproduce its declared connectivity.
        pormake.rcsr.TopologyNotFoundError
            If no net has that name. This is a ``KeyError``.
        pormake.rcsr.RcsrError
            If the RCSR data is needed but cannot be provided.
        """
        _check_topology_name(name)
        path = self.topo_dir / (name + ".cgd")
        if path.is_file():
            try:
                return Topology(path, copies=copies)
            except Exception as error:
                error.add_note(f"While loading the topology file {path}")
                raise

        known = self.topology_list
        place = f"in {self.topo_dir}"
        if self.download:
            try:
                return self._get_rcsr_topology(name, copies)
            except TopologyNotFoundError:
                known += self._rcsr.names()
                place += " or in RCSR"
            except RcsrError as error:
                # Without the RCSR names, a typo is the likelier cause.
                if hint := did_you_mean(name, known):
                    error.add_note(hint.strip())
                raise
        raise TopologyNotFoundError(
            f"there is no topology {name!r} {place}.",
            did_you_mean(name, known),
        )

    def _get_rcsr_topology(self, name, copies):
        """Build the RCSR net called ``name``."""
        net = self._rcsr.get(name)
        try:
            return Topology.from_net(net, copies=copies)
        except Exception as error:
            error.add_note(f"While building the RCSR net {name!r}")
            raise

    def get_topo(self, name, *, copies=None):
        """Convenience alias for :meth:`get_topology`."""
        return self.get_topology(name, copies=copies)

    def get_building_block(self, name):
        """Return a building block by name.

        It comes from the ``.xyz`` library. Names like ``N_octahedral_Fe`` that
        are not there describe a single atom as a node, see
        :mod:`pormake.single_atoms`.

        Parameters
        ----------
        name : str
            Building-block name (with or without ``.xyz`` extension);
            only the stem is used to locate the file.

        Returns
        -------
        pormake.building_block.BuildingBlock
            The requested building block.

        Raises
        ------
        BuildingBlockNotFoundError
            If ``bb_dir`` has no such building block. This is a
            ``KeyError``.
        """
        # Add .xyz to the building block name.
        stem = Path(name).stem
        path = self.bb_dir / (stem + ".xyz")

        if not path.is_file():
            atom = single_atoms.from_name(stem)
            if atom is not None:
                return atom
            raise BuildingBlockNotFoundError(
                f"there is no building block {stem!r} in {self.bb_dir}."
                + did_you_mean(stem, self.bb_list)
            )

        try:
            return BuildingBlock(path)
        except Exception as error:
            error.add_note(f"While loading the building block file {path}")
            raise

    def get_bb(self, name):
        """Convenience alias for :meth:`get_building_block`."""
        return self.get_building_block(name)
