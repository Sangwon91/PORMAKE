"""PORMAKE: a builder for porous crystalline materials.

PORMAKE ("porous material maker") assembles periodic reticular
structures -- primarily Metal-Organic Frameworks (MOFs) and related
porous crystals -- by placing molecular building blocks onto the
vertices and edges of an abstract topology (a "net").

The high-level workflow combines an abstract net, real molecular
fragments, a geometric alignment step, and a unit-cell rescaling step
to emit a chemically reasonable periodic framework:

1. A :class:`Topology` describes how vertices (nodes) and edge centers
   connect, read from a ``.cgd`` net file.
2. A :class:`BuildingBlock` is a molecular fragment read from an
   ``.xyz`` file, where dummy "X" atoms mark connection points.
3. A :class:`Database` loads the bundled topology and building-block
   libraries by name.
4. A :class:`Locator` aligns a building block onto a topology slot by
   minimizing the RMSD between connection-point directions.
5. A :class:`Scaler` rescales the topology unit cell so node-to-node
   distances match the real building-block sizes.
6. A :class:`Builder` orchestrates the assembly and produces the final
   periodic framework, writable to CIF.

Public API
----------
Builder
    Orchestrates assembly of building blocks onto a topology.
BuildingBlock
    Molecular fragment with marked connection points.
Database
    Loader for the bundled topology/building-block libraries.
Decomposition
    The parts of a crystal, which :func:`decompose` returns.
Framework
    A finished structure, which the builders return.
Library
    The distinct blocks of many crystals, collected in a folder.
Locator
    Aligns building blocks onto topology slots by RMSD minimization.
PeriodicBlock, PeriodicBuilder
    Rods and sheets as building blocks, and their assembly.
Scaler
    Rescales the topology cell to fit the chosen building blocks.
Topology
    Abstract net of nodes and edge centers with connectivity.
cap_ends, vacancy, remove_linkers, remove_nodes
    Leave out linkers and clusters, and cap what they were bonded to.
cut_blocks, find_periodic_blocks, load_periodic_block, stack
    Make a rod or sheet from a crystal, find and load bundled ones, and
    arrange sheets without connection points.
decompose
    Take a crystal apart into building blocks and their net. It raises
    DecompositionError if the file does not tell enough.
draw_linkers, draw_nodes
    Choose at random what to leave out.
find_doubts
    Tell what speaks against a framework.
find_strands
    Find the edges of a net on which rods or sheets can lie.
lower_symmetry, maximal_subgroups, to_p1
    Split the slot types of a net by removing symmetry.
make_supercell, draw_blocks, remove_blocks
    Repeat the cell of a finished framework, choose some of its blocks, and leave
    them out.
interpenetrate, max_interpenetration
    Put copies of a finished framework into each other, and count how many
    have room.
log
    Switches for the messages, such as ``log.disable_print()``.
rank_nets
    Find the nets that suit the shapes of building blocks.
read_cgd_nets
    Read all nets of a file, for ``Topology.from_net``.
stack_layers
    Stack the layers of a finished framework in another way.
utils
    Readers of block files and geometry helpers.
"""

import importlib
from typing import TYPE_CHECKING

from .compat.old_addresses import install as _install_old_addresses
from .platform.version import package_version as _package_version

if TYPE_CHECKING:
    from .assembly.builder import Builder
    from .assembly.capping import (
        cap_ends,
        remove_linkers,
        remove_nodes,
        vacancy,
    )
    from .assembly.defects import remove_blocks
    from .assembly.doubts import find_doubts
    from .assembly.draws import draw_linkers, draw_nodes
    from .assembly.framework import Framework
    from .assembly.framework_draws import draw_blocks
    from .assembly.locator import Locator
    from .assembly.scaler import Scaler
    from .blocks.building_block import BuildingBlock
    from .blocks.periodic_block import PeriodicBlock, cut_blocks
    from .blocks.periodic_index import find_periodic_blocks, load_periodic_block
    from .blocks.single_atoms import single_atom
    from .compat import utils
    from .database import Database
    from .decomposer import (
        Decomposition,
        DecompositionError,
        Library,
        decompose,
    )
    from .nets.cgd import read_cgd_nets
    from .nets.subgroups import lower_symmetry, maximal_subgroups, to_p1
    from .nets.topology import Topology
    from .packing.packing import (
        interpenetrate,
        max_interpenetration,
        stack_layers,
    )
    from .packing.supercells import make_supercell
    from .platform import log
    from .ranking.nets import rank_nets
    from .rods_sheets.mixed_nets import find_strands
    from .rods_sheets.periodic_builder import PeriodicBuilder, stack

__version__ = _package_version()

_install_old_addresses()

_MODULE_OF = {
    "Builder": "assembly.builder",
    "BuildingBlock": "blocks.building_block",
    "Database": "database",
    "Decomposition": "decomposer",
    "DecompositionError": "decomposer",
    "Framework": "assembly.framework",
    "Library": "decomposer",
    "Locator": "assembly.locator",
    "PeriodicBlock": "blocks.periodic_block",
    "PeriodicBuilder": "rods_sheets.periodic_builder",
    "Scaler": "assembly.scaler",
    "Topology": "nets.topology",
    "cap_ends": "assembly.capping",
    "cut_blocks": "blocks.periodic_block",
    "decompose": "decomposer",
    "draw_blocks": "assembly.framework_draws",
    "draw_linkers": "assembly.draws",
    "draw_nodes": "assembly.draws",
    "find_doubts": "assembly.doubts",
    "find_periodic_blocks": "blocks.periodic_index",
    "find_strands": "rods_sheets.mixed_nets",
    "interpenetrate": "packing.packing",
    "load_periodic_block": "blocks.periodic_index",
    "lower_symmetry": "nets.subgroups",
    "make_supercell": "packing.supercells",
    "max_interpenetration": "packing.packing",
    "maximal_subgroups": "nets.subgroups",
    "rank_nets": "ranking.nets",
    "read_cgd_nets": "nets.cgd",
    "remove_blocks": "assembly.defects",
    "remove_linkers": "assembly.capping",
    "remove_nodes": "assembly.capping",
    "single_atom": "blocks.single_atoms",
    "stack": "rods_sheets.periodic_builder",
    "stack_layers": "packing.packing",
    "to_p1": "nets.subgroups",
    "vacancy": "assembly.capping",
}

__all__ = [
    "Builder",
    "BuildingBlock",
    "Database",
    "Decomposition",
    "DecompositionError",
    "Framework",
    "Library",
    "Locator",
    "PeriodicBlock",
    "PeriodicBuilder",
    "Scaler",
    "Topology",
    "cap_ends",
    "cut_blocks",
    "decompose",
    "draw_blocks",
    "draw_linkers",
    "draw_nodes",
    "find_doubts",
    "find_periodic_blocks",
    "find_strands",
    "interpenetrate",
    "load_periodic_block",
    # Scripts use this and ``utils`` after ``from pormake import *``.
    "log",
    "lower_symmetry",
    "make_supercell",
    "max_interpenetration",
    "maximal_subgroups",
    "rank_nets",
    "read_cgd_nets",
    "remove_blocks",
    "remove_linkers",
    "remove_nodes",
    "single_atom",
    "stack",
    "stack_layers",
    "to_p1",
    "utils",
    "vacancy",
]


def __getattr__(name: str) -> object:
    """Import classes and submodules on first use, so that ``pormake --help`` is quick."""
    if name in _MODULE_OF:
        value = getattr(
            importlib.import_module(f".{_MODULE_OF[name]}", __name__), name
        )
        globals()[name] = value
        return value
    if not name.startswith("_"):
        try:
            return importlib.import_module(f".{name}", __name__)
        except ModuleNotFoundError as error:
            if error.name != f"{__name__}.{name}":
                raise
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the public names, loaded or not."""
    return sorted({*globals(), *__all__})
