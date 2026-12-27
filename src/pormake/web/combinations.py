"""Many structures at once: several blocks to choose from at every place.

The combinations are counted from 1, in the order of
:func:`itertools.product`. Their titles tell them apart, and the Python code
gives the same titles.
"""

import functools
import itertools
import math
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, get_args

from .blocks import short_name
from .defects import Missing
from .nets import EdgeType
from .selection import Selection, edge_order, plain_text

#: Longest name of a structure, and longest part of it for one block.
_MAX_TITLE = 120
_MAX_LABEL = 24
#: What stands for an edge without a linker.
NO_LINKER = "none"

#: What has a block of its own: types of nodes, types or classes of edges, or slots.
type Group = Literal["nodes", "edges", "slots"]
GROUPS: tuple[Group, ...] = get_args(Group.__value__)
#: A group of places, and one in it: a type of nodes, a type or class of edges, or a
#: slot.
type Place = tuple[Group, EdgeType | int]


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
    nodes: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    edges: Mapping[EdgeType | int, tuple[str, ...]] = field(
        default_factory=dict
    )
    slots: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    follows: Mapping[Place, int] = field(default_factory=dict)

    @property
    def first(self) -> Selection:
        """Selection: The first combination, which has all places."""
        return next(self.iter_selections())

    @property
    def with_most_linkers(self) -> Selection:
        """Selection: Has a linker wherever one of the combinations has."""
        return self._select(
            [next(filter(None, found), "") for found in self.references],
            self.selection.name,
        )

    def _select(self, references: Iterable[str], name: str) -> Selection:
        """Return the selection with one block for every place."""
        chosen = dict(zip(self.places, references, strict=True))
        for place, node_type in self.follows.items():
            chosen[place] = chosen["nodes", node_type]
        nodes, slots = (
            {
                key: reference
                for (each, key), reference in chosen.items()
                if each == group and isinstance(key, int)
            }
            for group in ("nodes", "slots")
        )
        edges = {
            key: reference
            for (group, key), reference in chosen.items()
            if group == "edges"
        }
        return replace(
            self.selection, name=name, nodes=nodes, edges=edges, slots=slots
        )

    @functools.cached_property
    def places(self) -> list[Place]:
        """list: Group and key of every place, in the order of the names."""
        return [
            *(("nodes", key) for key in sorted(self.nodes)),
            *(("edges", key) for key in sorted(self.edges, key=edge_order)),
            *(("slots", key) for key in sorted(self.slots)),
        ]

    @functools.cached_property
    def references(self) -> list[tuple[str, ...]]:
        """list: The blocks to choose from at every place."""
        return [
            *(self.nodes[key] for key in sorted(self.nodes)),
            *(self.edges[key] for key in sorted(self.edges, key=edge_order)),
            *(self.slots[key] for key in sorted(self.slots)),
        ]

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
        labels: dict[str, str] = {}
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
            yield self._select(references, self.title(number, references))


def _unused(name: str, taken: Collection[str]) -> str:
    """Return a name, with a number if it is taken."""
    number = 1
    unused = name
    while unused in taken:
        number += 1
        unused = f"{name}-{number}"
    return unused
