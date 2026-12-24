"""Access to the bundled topology and building-block libraries.

This module exposes :class:`Database`, the lookup layer that lets users
fetch reference nets and molecular fragments by name instead of dealing
with raw ``.cgd``/``.xyz`` files. It is usually the first object a caller
touches: the topologies and building blocks it returns are the inputs the
:class:`~pormake.builder.Builder` assembles into a framework. Topologies that
are not on disk come from RCSR through :mod:`pormake.rcsr`.
"""

import difflib
import warnings
from pathlib import Path

from .building_block import BuildingBlock
from .log import logger
from .rcsr import RcsrClient, RcsrError, TopologyNotFoundError
from .topology import Topology


class BuildingBlockNotFoundError(KeyError):
    """No building block has the requested name."""

    def __str__(self) -> str:
        # KeyError would print the message as a quoted literal.
        return str(self.args[0])


def _check_topology_name(name: str) -> None:
    """Refuse names that would address a file outside the directory.

    Raises
    ------
    ValueError
        If ``name`` is empty or contains a path.
    """
    if (
        not name
        or name != Path(name).name
        or "\\" in name
        or ".." in name
        or "\0" in name
    ):
        raise ValueError(f"invalid topology name: {name!r}")


def _close_names(name: str, known: list[str]) -> str:
    matches = difflib.get_close_matches(name, known, n=5)
    return ", ".join(matches)


class Database:
    """Load the bundled topology and building-block libraries by name.

    PORMAKE ships a ``database/`` directory containing abstract nets as
    ``.cgd`` files and molecular building blocks as ``.xyz`` files. ``Database`` is the
    central registry that resolves names to fully constructed
    :class:`~pormake.topology.Topology` and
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
        self._rcsr = RcsrClient()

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
            If offline, or the data cannot be downloaded or cached.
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

    def get_topology(self, name):
        """Load a topology by name.

        ``<name>.cgd`` in ``topo_dir`` is used if it exists, otherwise the
        RCSR net of that name (unless ``download`` is false).

        Parameters
        ----------
        name : str
            Topology name without extension (e.g. ``"pcu"``).

        Returns
        -------
        pormake.topology.Topology
            The requested topology.

        Raises
        ------
        ValueError
            If ``name`` contains a path, or the net is malformed.
        pormake.rcsr.TopologyNotFoundError
            If no net has that name. This is a ``KeyError``.
        pormake.rcsr.RcsrError
            If the RCSR data is needed but cannot be provided.
        """
        _check_topology_name(name)
        path = self.topo_dir / (name + ".cgd")
        if path.is_file():
            try:
                return Topology(path)
            except Exception as error:
                error.add_note(f"While loading the topology file {path}")
                raise

        if not self.download:
            raise TopologyNotFoundError(
                name,
                self.topology_list,
                f"there is no {path} and download=False",
            )

        net = self._get_rcsr_net(name)
        try:
            return Topology.from_net(net)
        except Exception as error:
            error.add_note(f"While building the RCSR net {name!r}")
            raise

    def _get_rcsr_net(self, name):
        """Look ``name`` up in RCSR, adding local names to the errors."""
        try:
            return self._rcsr.get(name)
        except TopologyNotFoundError:
            # A failed lookup has loaded every RCSR file, so this is local.
            raise TopologyNotFoundError(
                name,
                self.topology_list + self._rcsr.names(),
                f"it is neither in {self.topo_dir} nor in RCSR",
            ) from None
        except RcsrError as error:
            if close := _close_names(name, self.topology_list):
                error.add_note(f"Close names in {self.topo_dir}: {close}")
            raise

    def get_topo(self, name):
        """Convenience alias for :meth:`get_topology`."""
        return self.get_topology(name)

    def get_building_block(self, name):
        """Load a building block by name from the ``.xyz`` library.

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
            message = f"unknown building block {stem!r}: there is no {path}."
            if close := _close_names(stem, self.bb_list):
                message += f" Did you mean: {close}?"
            raise BuildingBlockNotFoundError(message)

        try:
            return BuildingBlock(path)
        except Exception as error:
            error.add_note(f"While loading the building block file {path}")
            raise

    def get_bb(self, name):
        """Convenience alias for :meth:`get_building_block`."""
        return self.get_building_block(name)
