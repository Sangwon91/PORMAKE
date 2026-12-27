"""Tell whether units with the same bonds have the same form.

The bonds alone do not tell isomers apart: two groups on the same side of a ring or
on opposite sides, cis and trans at a double bond, a metal atom in a square or in a
tetrahedron. They are other building blocks, because no turn about a single bond
makes one of the other.

Parts that are turned about single bonds, like the two rings of a biphenyl, make no
other block. So the forms of two units are compared where they are stiff: the angles
between the bonds of every atom, the sense in which its neighbors follow each other,
and the sides of double bonds.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from ase.data import covalent_radii
from numpy.typing import NDArray

from .elements import HYDROGEN, is_metal
from .matching import Shape, isomorphism, to_nearest_image

# The angle between two bonds differs by less than this (degrees) in units of the same
# form. From a tetrahedron to a square it is 70, from an octahedron to a prism 45.
_SAME_ANGLE = 40.0
# Three unit vectors along bonds with a smaller volume are too flat to have a sense. It
# is 0.77 in a tetrahedron and 1 in an octahedron.
_FLAT = 0.3
# Shorter bonds (in units of the covalent radii) between atoms with at most three
# neighbors do not turn. Those of aromatic rings and amides have 0.91, single bonds
# between two rings 0.97.
_DOUBLE_BOND = 0.93
# Atoms whose bonds along the double bond are at a smaller cosine are on no side.
_ON_A_SIDE = 0.5


#: How the form of a unit is related to that of another one with the same bonds.
type Form = Literal["same", "mirrored"]

# The sense in which neighbors follow each other in one of them, and in both.
_SENSES: tuple[tuple[int, Form], ...] = ((1, "same"), (-1, "mirrored"))


def compare_forms(a: Shape, b: Shape) -> Form | None:
    """Compare the forms of two units with the same bonds.

    Parameters
    ----------
    a, b : Shape
        Units painted by the same :class:`~pormake.decomposer.matching.Colors`.

    Returns
    -------
    {"same", "mirrored"} or None
        Whether the first unit has the form of the second one or of its mirror image,
        up to turns about single bonds. ``None`` if it has neither, or if the bonds
        are not the same.
    """
    one, other = _Stiff(a), _Stiff(b)
    for sense, name in _SENSES:

        def agrees(
            i: int, j: int, partners: Mapping[int, int], sense: int = sense
        ) -> bool:
            return _agree(one, other, i, j, partners, sense)

        if isomorphism(a, b, agrees=agrees) is not None:
            return name
    return None


class _Stiff:
    """What cannot change in a unit without breaking a bond.

    Attributes
    ----------
    directions : list of dict
        For every atom the unit vectors to its neighbors.
    doubles : set of (int, int)
        Bonds that do not turn, in both directions.
    """

    def __init__(self, shape: Shape) -> None:
        self.directions: list[dict[int, NDArray[np.float64]]] = []
        self.doubles: set[tuple[int, int]] = set()
        numbers = shape.numbers.tolist()
        degrees = [len(near) for near in shape.neighbors]
        for i, near in enumerate(shape.neighbors):
            directions = {}
            for j, count in Counter(near).items():
                vector = to_nearest_image(
                    shape.positions[j] - shape.positions[i], shape.lattice
                )
                length = np.linalg.norm(vector)
                # A neighbor in two images has two directions.
                if count > 1 or length < 1e-6:
                    continue
                directions[j] = vector / length
                radii = covalent_radii[[numbers[i], numbers[j]]].sum()
                if (
                    length < _DOUBLE_BOND * radii
                    and max(degrees[i], degrees[j]) <= 3
                    and not any(
                        n <= HYDROGEN or is_metal(n)
                        for n in (numbers[i], numbers[j])
                    )
                ):
                    self.doubles.add((i, j))
            self.directions.append(directions)


def _agree(
    one: _Stiff,
    other: _Stiff,
    i: int,
    j: int,
    partners: Mapping[int, int],
    sense: int,
) -> bool:
    """Return whether an atom may correspond to another one, given the partners.

    Everything is checked in which the new pair of atoms takes part.
    """
    known = {**partners, i: j}
    near = [k for k in one.directions[i] if k in known]
    return (
        _has_same_angles(one, other, i, near, None, known, sense)
        and all(
            _has_same_angles(
                one,
                other,
                k,
                [m for m in one.directions[k] if m in known and m != i],
                i,
                known,
                sense,
            )
            for k in near
        )
        and all(
            _has_same_sides(one, other, *bond, known)
            for k in near
            for bond in [(i, k), *((k, m) for m in one.directions[k] if m != i)]
            if bond in one.doubles and bond[1] in known
        )
    )


def _has_same_angles(
    one: _Stiff,
    other: _Stiff,
    center: int,
    near: Sequence[int],
    new: int | None,
    known: Mapping[int, int],
    sense: int,
) -> bool:
    """Compare the angles at an atom and the sense of its neighbors.

    With a `new` neighbor, only angles are compared in which it takes part.
    """
    everything = [*near] if new is None else [new, *near]
    if len(everything) < 2:
        return True
    our_bonds, their_bonds = [], []
    for k in everything:
        their = other.directions[known[center]].get(known[k])
        if their is None:
            return True
        our_bonds.append(one.directions[center][k])
        their_bonds.append(their)
    ours, theirs = np.array(our_bonds), np.array(their_bonds)
    angles = [
        np.degrees(np.arccos(np.clip(x @ x.T, -1.0, 1.0)))
        for x in (ours, theirs)
    ]
    if np.abs(angles[0] - angles[1]).max() > _SAME_ANGLE:
        return False
    # Three neighbors can swing through the plane, as those of an amine.
    if len(one.directions[center]) < 4 or len(everything) < 3:
        return True
    volumes = [_volumes(x, only_first=new is not None) for x in (ours, theirs)]
    has_sense = np.minimum(*np.abs(volumes)) > _FLAT
    return bool((volumes[0] * volumes[1] * sense >= 0)[has_sense].all())


def _volumes(
    vectors: NDArray[np.float64], only_first: bool
) -> NDArray[np.float64]:
    """Return the volumes spanned by all triples of vectors.

    With `only_first`, those that contain the first vector.
    """
    n = len(vectors)
    first, second, third = np.array(
        [
            (i, j, k)
            for i in range(1 if only_first else n)
            for j in range(i + 1, n)
            for k in range(j + 1, n)
        ]
    ).T
    volumes: NDArray[np.float64] = np.einsum(
        "ij,ij->i",
        vectors[first],
        np.cross(vectors[second], vectors[third]),
    )
    return volumes


def _has_same_sides(
    one: _Stiff, other: _Stiff, a: int, b: int, known: Mapping[int, int]
) -> bool:
    """Return whether atoms are on the same sides of a double bond."""
    if (known[a], known[b]) not in other.doubles:
        return True
    axis = one.directions[a][b], other.directions[known[a]][known[b]]
    for i, first in one.directions[a].items():
        for j, second in one.directions[b].items():
            if i in (a, b) or j in (a, b) or i not in known or j not in known:
                continue
            their_first = other.directions[known[a]].get(known[i])
            their_second = other.directions[known[b]].get(known[j])
            if their_first is None or their_second is None:
                continue
            sides = (
                _cosine_across(axis[0], first, second),
                _cosine_across(axis[1], their_first, their_second),
            )
            if min(map(abs, sides)) > _ON_A_SIDE and sides[0] * sides[1] < 0:
                return False
    return True


def _cosine_across(
    axis: NDArray[np.float64],
    first: NDArray[np.float64],
    second: NDArray[np.float64],
) -> float:
    """Return the cosine of the angle between two vectors along an axis."""
    first = first - (first @ axis) * axis
    second = second - (second @ axis) * axis
    lengths = np.linalg.norm(first) * np.linalg.norm(second)
    return float(first @ second / lengths) if lengths > 1e-3 else 0.0
