"""Many structures at once: several blocks to choose from at every place.

The combinations are counted from 1, in the order of
:func:`itertools.product`. Their titles tell them apart, and the Python code
gives the same titles.
"""

import functools
import itertools
import math
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field, replace

from .blocks import short_name
from .defects import Missing
from .selection import Selection, edge_order, plain_text

#: Longest name of a structure, and longest part of it for one block.
_MAX_TITLE = 120
_MAX_LABEL = 24
#: What stands for an edge without a linker.
NO_LINKER = "none"

_GROUPS = ("nodes", "edges", "slots")


@dataclass(frozen=True)
class Combinations:
    """A selection with several blocks to choose from.

    Attributes
    ----------
    selection : Selection
        Everything that all structures have in common.
    nodes, edges, slots : dict
        Block references by node type, edge type or slot, as in
        :class:`~pormake.web.selection.Selection`, but a sequence of them.
    follows : dict
        Maps other places, given as ``("nodes", 1)`` or ``("edges", -2)``, to
        the node type whose block they always share. These are the places of
        one rod.
    """

    selection: Selection
    nodes: dict = field(default_factory=dict)
    edges: dict = field(default_factory=dict)
    slots: dict = field(default_factory=dict)
    follows: dict = field(default_factory=dict)

    @property
    def first(self) -> Selection:
        """Selection: The first combination, which has all places."""
        return next(self.iter_selections())

    @property
    def with_most_linkers(self) -> Selection:
        """Selection: Has a linker wherever one of the combinations has."""
        return replace(
            self.selection,
            **self._with_followers(
                {
                    group: {
                        key: next(filter(None, references), "")
                        for key, references in getattr(self, group).items()
                    }
                    for group in _GROUPS
                }
            ),
        )

    def _with_followers(self, groups: dict[str, dict]) -> dict[str, dict]:
        """Add the places that share the block of a node type."""
        for (group, key), node_type in self.follows.items():
            groups[group][key] = groups["nodes"][node_type]
        return groups

    @functools.cached_property
    def places(self) -> list[tuple[str, object]]:
        """list: Group and key of every place, in the order of the names."""
        orders = {"nodes": None, "edges": edge_order, "slots": None}
        return [
            (group, key)
            for group in _GROUPS
            for key in sorted(getattr(self, group), key=orders[group])
        ]

    @functools.cached_property
    def references(self) -> list[tuple[str, ...]]:
        """list: The blocks to choose from at every place."""
        return [getattr(self, group)[key] for group, key in self.places]

    def without_idle(self, missing: Missing | None) -> "Combinations":
        """Return the same with titles that name only what is really out.

        ``missing`` is that of :attr:`with_most_linkers`.
        """
        return replace(self, selection=self.selection.without_idle(missing))

    def __len__(self) -> int:
        """Return the number of combinations."""
        return math.prod(map(len, self.references))

    @functools.cached_property
    def labels(self) -> dict[str, str]:
        """dict: A short name for every block, different from the others.

        Underscores are for joining them, so a title is never ambiguous.
        """
        labels = {}
        taken = {NO_LINKER}
        for reference in dict.fromkeys(itertools.chain(*self.references)):
            if not reference:
                labels[reference] = NO_LINKER
                continue
            stem = plain_text(short_name(reference)).replace("_", "-")
            stem = stem.lstrip("+-.")[:_MAX_LABEL] or "block"
            labels[reference] = label = _unused(stem, taken)
            taken.add(label)
        return labels

    @functools.cached_property
    def prefix(self) -> str:
        """str: What the titles have in common."""
        return self.selection.title()

    @functools.cached_property
    def is_numbered(self) -> bool:
        """bool: Whether titles have numbers, as names would be too long."""
        longest = sum(
            max(len(self.labels[r]) for r in references) + 1
            for references in self.references
        )
        return len(self.prefix) + longest > _MAX_TITLE

    def title(self, number: int, references: Collection[str]) -> str:
        """Return the title of a combination, usable as a file name."""
        if self.is_numbered:
            return f"{self.prefix}_{number}"
        return "_".join([self.prefix, *(self.labels[r] for r in references)])

    def iter_references(self) -> Iterator[tuple[str, ...]]:
        """Yield the blocks of every combination in the order of places."""
        return itertools.product(*self.references)

    def iter_selections(self) -> Iterator[Selection]:
        """Yield every combination as a selection with a title."""
        for number, references in enumerate(self.iter_references(), 1):
            groups = {group: {} for group in _GROUPS}
            for (group, key), reference in zip(
                self.places, references, strict=True
            ):
                groups[group][key] = reference
            yield replace(
                self.selection,
                name=self.title(number, references),
                **self._with_followers(groups),
            )


def _unused(name: str, taken: Collection[str]) -> str:
    """Return a name, with a number if it is taken."""
    number = 1
    unused = name
    while unused in taken:
        number += 1
        unused = f"{name}-{number}"
    return unused
