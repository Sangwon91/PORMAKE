"""Access to the bundled topology and building-block libraries.

This module exposes :class:`Database`, the lookup layer that lets users
fetch reference nets and molecular fragments by name instead of dealing
with raw ``.cgd``/``.xyz`` files. It is usually the first object a caller
touches: the topologies and building blocks it returns are the inputs the
:class:`~pormake.assembly.builder.Builder` assembles into a framework. Topologies that
are not on disk come from RCSR through :mod:`pormake.nets.rcsr`.
"""

import os
import threading
import warnings
from collections.abc import Iterable
from numbers import Integral
from pathlib import Path
from typing import override

from ..blocks import single_atoms
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import PeriodicBlock, is_periodic_file
from ..blocks.periodic_index import (
    load_periodic_block,
    periodic_block_names,
    why_removed,
)
from ..nets.net import NetDescription
from ..nets.rcsr import (
    RcsrClient,
    RcsrError,
    TopologyNotFoundError,
    did_you_mean,
)
from ..nets.topology import Topology
from ..platform.input_checks import check_type
from ..platform.log import logger
from .net_search import NetFiles, NetSummary, search

# What other folders and scripts may use: names of this module, and modules.
__all__ = [
    "BuildingBlockNotFoundError",
    "Database",
    "check_database",
    "graph_placement",
    "net_identity",
]

# Not part of the database, which could not be pickled with a lock.
_CREATING_CLIENT = threading.Lock()


class BuildingBlockNotFoundError(KeyError):
    """No building block has the requested name."""

    @override
    def __str__(self) -> str:
        """Return the message; ``KeyError`` would return its ``repr``."""
        return str(self.args[0])


def _check_topology_name(name: str) -> None:
    """Refuse names that would address a file outside the directory.

    Raises
    ------
    TypeError
        If ``name`` is something else than a name.
    ValueError
        If ``name`` is empty or contains a path.
    """
    check_type(name, str, 'the name of a net, such as "pcu"')
    # The colon would select a drive on Windows.
    if not name or ".." in name or not set(name).isdisjoint("/\\:\0"):
        raise ValueError(f"invalid topology name: {name!r}")


class Database:
    """Load the bundled topology and building-block libraries by name.

    PORMAKE ships a ``database/`` directory containing abstract nets as
    ``.cgd`` files and molecular building blocks as ``.xyz`` files.
    ``Database`` is the central registry that resolves names to fully
    constructed :class:`~pormake.nets.topology.Topology` and
    :class:`~pormake.blocks.building_block.BuildingBlock` objects, so the rest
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
        :class:`~pormake.nets.rcsr.RcsrClient` for the cache and offline
        settings.
    rcsr_files : str, os.PathLike or iterable of them, optional
        Local RCSR data files: ``3dall.txt`` (3D nets), ``2dall.txt`` (layers),
        or ``1dall.txt`` (rods), each given as a file path or its full text, in
        any order and under any name. When provided, neither the cache nor
        downloads are used, regardless of ``download``. Files in ``topo_dir``
        still come first.
    repaired : bool, optional
        Some bundled building blocks had no hydrogen atoms on water, hydroxide,
        carbon or nitrogen up to version 0.2, and two had too few oxygen atoms.
        They are complete now. With ``False``, :meth:`get_building_block` takes
        them without the atoms that were added, for structures that must have
        the composition of older ones. The names and the connection points are
        the same. Ignored if ``bb_dir`` is given.

    Attributes
    ----------
    topo_dir : pathlib.Path
        Resolved directory of topology files.
    bb_dir : pathlib.Path
        Resolved directory of building-block files. The unrepaired blocks that
        ``repaired=False`` gives are not in this directory.

    Raises
    ------
    FileNotFoundError
        If either resolved directory or one of ``rcsr_files`` does not exist.
    ValueError
        If one of ``rcsr_files`` is not one of RCSR's data files, or is not
        complete.
    """

    def __init__(
        self,
        topo_dir: str | Path | None = None,
        bb_dir: str | Path | None = None,
        download: bool = True,
        *,
        rcsr_files: str
        | os.PathLike[str]
        | Iterable[str | os.PathLike[str]]
        | None = None,
        repaired: bool = True,
    ) -> None:
        """Resolve and validate the topology/building-block directories."""
        db_path = Path(__file__).parent

        if topo_dir is None:
            self.topo_dir = db_path / "topologies"
            logger.debug("Default topology DB is loaded.")
        else:
            self.topo_dir = Path(topo_dir)
            logger.debug(f"topo_dir type is changed to {type(self.topo_dir)}")

        self._older_bb_dir: Path | None = None
        if bb_dir is None:
            self.bb_dir = db_path / "bbs"
            if not repaired:
                self._older_bb_dir = db_path / "bbs_before_repair"
            logger.debug("Default building block DB is loaded.")
        else:
            self.bb_dir = Path(bb_dir)
            logger.debug(f"bb_dir type is changed to {type(self.bb_dir)}")

        for directory in (self.topo_dir, self.bb_dir):
            if not directory.exists():
                raise FileNotFoundError(f"{directory} does not exist.")

        self._net_files = NetFiles(self.topo_dir)
        # Others ask this whether nets of RCSR belong to the database.
        self.download = download or rcsr_files is not None
        self._rcsr_client: RcsrClient | None = None
        if rcsr_files is not None:
            self._rcsr_client = RcsrClient(files=rcsr_files)

    @property
    def rcsr(self) -> RcsrClient:
        """RcsrClient: The nets of RCSR, loaded on demand."""
        with _CREATING_CLIENT:
            if self._rcsr_client is None:
                self._rcsr_client = RcsrClient()
            return self._rcsr_client

    def _get_topology_list(self) -> list[str]:
        """Return the names of all topologies in ``topo_dir``.

        Returns
        -------
        list of str
            Sorted stems (names without extension) of every ``.cgd`` file
            in the topology directory.
        """
        return sorted(p.stem for p in self.topo_dir.glob("*.cgd"))

    @property
    def topology_list(self) -> list[str]:
        """list of str: Names of the topologies in ``topo_dir``."""
        return self._get_topology_list()

    @property
    def topo_list(self) -> list[str]:
        """list of str: Convenience alias for :attr:`topology_list`."""
        return self._get_topology_list()

    def _get_bb_list(self) -> list[str]:
        """Return the names of all building blocks in ``bb_dir``.

        Returns
        -------
        list of str
            Sorted stems (names without extension) of every ``.xyz`` file
            in the building-block directory.
        """
        return sorted(p.stem for p in self.bb_dir.glob("*.xyz"))

    @property
    def building_block_list(self) -> list[str]:
        """list of str: Names of all available building blocks."""
        return self._get_bb_list()

    @property
    def bb_list(self) -> list[str]:
        """list of str: Convenience alias for :attr:`building_block_list`."""
        return self._get_bb_list()

    @property
    def rcsr_topology_list(self) -> list[str]:
        """list of str: Names of the topologies available from RCSR.

        Downloads the RCSR data that is not cached yet, or lists the nets of
        ``rcsr_files``.
        """
        return self.rcsr.names()

    def find_topologies(
        self,
        coordination_numbers: int | Integral | Iterable[int],
        *,
        periodicity: int | None = None,
    ) -> list[NetSummary]:
        """Find nets compatible with the given node coordination numbers.

        A block requires a node with as many neighbors as it has connection
        points. Whether a net fits its geometry is a separate check; see
        :meth:`~pormake.assembly.locator.Locator.calculate_rmsd`.

        Like :attr:`rcsr_topology_list`, this downloads RCSR data if needed and
        not yet cached. If downloading fails, a warning is logged and only the
        locally available nets are searched.

        Parameters
        ----------
        coordination_numbers : int or iterable of int
            The number of neighbors for every type of node: ``6`` for one kind
            of block with six connection points, ``[3, 4]`` for two kinds. Every
            node in a matching net has one of these coordination numbers. A net
            may have more node types than listed, as long as each listed number
            maps to a distinct node type (so ``[4, 4]`` finds nets with at least
            two 4-coordinated node types).
        periodicity : int, optional
            3 for nets, 2 for layers, 1 for rods. All of them by default.

        Returns
        -------
        list of pormake.database.net_search.NetSummary
            Name, coordination numbers by node type, number of edge types and
            periodicity of each net. Those with the fewest types of nodes and
            then of edges come first, since most materials have such nets. Nets
            that RCSR names after another one, such as ``pcu-a``, follow, and at
            the end those that need the option ``copies`` of
            :meth:`get_topology`. A net with two names, such as ``raf`` and
            ``raa``, appears once, under its primary RCSR name.

        Raises
        ------
        ValueError
            If any coordination number is not positive, or if
            ``coordination_numbers`` is empty.

        Examples
        --------
        >>> import pormake as pm
        >>> found = pm.Database().find_topologies([3, 4], periodicity=3)
        >>> [net.name for net in found[:5]]
        ['bor', 'ctn', 'mhq', 'pto', 'tbo']
        """
        match coordination_numbers:
            case int() | Integral():
                coordination_numbers = [int(coordination_numbers)]
            case Iterable():
                pass
        nets: dict[str, NetDescription] = {}
        if self.download:
            try:
                nets, errors = self.rcsr.descriptions(periodicity)
            except RcsrError as failure:
                errors = [failure]
            for error in errors:
                logger.warning("Not all nets of RCSR are searched: %s", error)
        # Those of the directory take the place of others with the same name.
        return search(
            nets | self._net_files.descriptions(),
            coordination_numbers,
            periodicity,
        )

    def update_topologies(self) -> None:
        """Download the RCSR data that changed since it was cached.

        Raises
        ------
        pormake.nets.rcsr.RcsrError
            If offline, if the data cannot be downloaded, or if ``rcsr_files``
            was provided.
        """
        self.rcsr.update()

    def serialize(self) -> None:
        """Do nothing; kept so that old scripts keep running.

        Topologies used to be pickled next to their ``.cgd`` files. Parsing
        is fast enough now, and stale pickles were loaded silently.
        """
        warnings.warn(
            "Database.serialize() does nothing and will be removed.",
            DeprecationWarning,
            stacklevel=2,
        )

    def get_topology(self, name: str, *, copies: int | None = None) -> Topology:
        """Load a topology by name.

        ``<name>.cgd`` in ``topo_dir`` is used if it exists, otherwise the
        RCSR net of that name (unless ``download`` is false), from
        ``rcsr_files`` if they were given.

        Parameters
        ----------
        name : str
            Topology name without extension (e.g. ``"pcu"``).
        copies : int, optional
            Number of interpenetrating nets, needed for the few sources
            compatible with multiple counts without specifying which. When
            omitted, the error message lists the valid counts.

        Returns
        -------
        pormake.nets.topology.Topology
            The requested topology.

        Raises
        ------
        ValueError
            If ``name`` contains a path, or the net is malformed or does
            not reproduce its declared connectivity.
        pormake.nets.rcsr.TopologyNotFoundError
            If no net has that name. This is a ``KeyError``.
        pormake.nets.rcsr.RcsrError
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
                known += self.rcsr.names()
                place += self._rcsr_place()
            except RcsrError as error:
                # Without the RCSR names, a typo is the likelier cause.
                if hint := did_you_mean(name, known):
                    error.add_note(hint.strip())
                raise
        raise TopologyNotFoundError(
            f"there is no topology {name!r} {place}.",
            did_you_mean(name, known),
        )

    def _rcsr_place(self) -> str:
        """Say in which data of RCSR a name was sought."""
        if self.rcsr.given is None:
            return " or in RCSR"
        files = ", ".join(self.rcsr.given) or "none"
        return f" or in the given files of RCSR ({files})"

    def _get_rcsr_topology(self, name: str, copies: int | None) -> Topology:
        """Build the RCSR net called ``name``."""
        net = self.rcsr.get(name)
        try:
            return Topology.from_net(net, copies=copies)
        except Exception as error:
            error.add_note(f"While building the RCSR net {name!r}")
            raise

    def get_topo(self, name: str, *, copies: int | None = None) -> Topology:
        """Convenience alias for :meth:`get_topology`."""
        return self.get_topology(name, copies=copies)

    def get_building_block(self, name: str) -> BuildingBlock | PeriodicBlock:
        """Return a building block by name.

        It comes from the ``.xyz`` library. Names like ``N_octahedral_Fe`` that
        are not found as files describe a single-atom node; see
        :mod:`pormake.blocks.single_atoms`. Rods, sheets, and their associated
        linkers can be loaded as well. They are not in ``bb_list``, but in
        :func:`~pormake.blocks.periodic_index.periodic_block_names`.

        Parameters
        ----------
        name : str
            Building-block name (with or without ``.xyz`` extension);
            only the stem is used to locate the file.

        Returns
        -------
        BuildingBlock or PeriodicBlock
            The requested building block. A rod or sheet is a
            :class:`~pormake.blocks.periodic_block.PeriodicBlock`, which only
            :class:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder` can
            build with.

        Raises
        ------
        BuildingBlockNotFoundError
            If ``bb_dir`` has no such building block. This is a
            ``KeyError``.
        """
        # Add .xyz to the building block name.
        stem = Path(name).stem
        path = self.bb_dir / (stem + ".xyz")
        if self._older_bb_dir is not None:
            older = self._older_bb_dir / path.name
            path = older if older.is_file() else path

        if not path.is_file():
            atom = single_atoms.from_name(stem)
            if atom is not None:
                return atom
            endless = periodic_block_names()
            if stem in endless:
                return load_periodic_block(stem)
            hint = did_you_mean(stem, [*self.bb_list, *endless])
            if advice := why_removed(stem) or single_atoms.explain(stem):
                hint = f" {advice}"
            raise BuildingBlockNotFoundError(
                f"there is no building block {stem!r} in {self.bb_dir}." + hint
            )

        try:
            if is_periodic_file(path):
                return PeriodicBlock(path)
            return BuildingBlock(path)
        except Exception as error:
            error.add_note(f"While loading the building block file {path}")
            raise

    def get_bb(self, name: str) -> BuildingBlock | PeriodicBlock:
        """Convenience alias for :meth:`get_building_block`."""
        return self.get_building_block(name)


def check_database(given: object) -> None:
    """Refuse what is no database, such as the name of a folder.

    Raises
    ------
    TypeError
        If it is something else than a :class:`Database`.
    """
    check_type(given, Database, 'a Database, such as Database(topo_dir="nets")')
