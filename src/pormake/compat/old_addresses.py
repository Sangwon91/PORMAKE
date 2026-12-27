"""Find the modules of version 0.2 under the addresses that they had there.

Scripts import from these addresses, replace things in the modules, and load
pickled objects that name them. So an old address has to give the module itself
and not a copy. An address whose module is gone says what to use instead.
"""

import importlib
import sys
from collections.abc import Sequence
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import override

NEW_ADDRESSES = {
    "pormake.builder": "pormake.assembly.builder",
    "pormake.building_block": "pormake.blocks.building_block",
    "pormake.framework": "pormake.assembly.framework",
    "pormake.local_structure": "pormake.platform.local_structure",
    "pormake.locator": "pormake.assembly.locator",
    "pormake.log": "pormake.platform.log",
    "pormake.neighbor_list": "pormake.nets.neighbor_list",
    "pormake.scaler": "pormake.assembly.scaler",
    "pormake.topology": "pormake.nets.topology",
    "pormake.utils": "pormake.compat.utils",
}
# Packages that are gone, and what does the same now.
REMOVED = {
    "pormake.experimental": "pormake.decompose takes crystals apart now",
}


class _MovedModule(Loader):
    """Put a module that exists elsewhere under the name that was asked for."""

    @override
    def exec_module(self, module: ModuleType) -> None:
        """Replace the empty module of the old name by the real one.

        ``create_module`` cannot return the real one, because the import system
        would write the old name into its ``__spec__``. It takes what it finds
        in ``sys.modules`` afterwards as the result and leaves that alone.
        """
        old = module.__name__
        sys.modules[old] = importlib.import_module(NEW_ADDRESSES[old])


class OldAddresses(MetaPathFinder):
    """Answer for ``NEW_ADDRESSES`` and ``REMOVED``, and for no others."""

    @override
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        """Return how to load an old address, or None if it is not one.

        The module itself is not imported before somebody loads the address.

        Raises
        ------
        ModuleNotFoundError
            If the module was removed, with what to use instead.
        """
        if fullname in REMOVED:
            # Without ``name``: ``from pormake import experimental`` hides an
            # error that names what it looks for, and with it this message.
            raise ModuleNotFoundError(
                f"{fullname} was removed in version 1.0: {REMOVED[fullname]}. "
                "CHANGELOG.md explains how to change a script"
            )
        if fullname not in NEW_ADDRESSES:
            return None
        return ModuleSpec(fullname, _MovedModule())


def install() -> None:
    """Let ``import`` know the old addresses. Doing so again changes nothing.

    They come last, so that no other import takes longer.
    """
    if OldAddresses not in map(type, sys.meta_path):
        sys.meta_path.append(OldAddresses())
