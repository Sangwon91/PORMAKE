"""Calculate with the elements of a group by their numbers.

The elements of a :class:`~pormake.nets.operations.NetGroup` are counted by
rotation first and by translation second, so that no operation has to be
multiplied out.
"""

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..nets.operations import NetGroup


def _codes(vectors: NDArray[np.int64], modulus: int) -> NDArray[np.int64]:
    """Return one integer for each translation modulo the cell."""
    codes: NDArray[np.int64] = (vectors % modulus) @ np.array(
        [modulus**2, modulus, 1]
    )
    return codes


def _element(
    group: NetGroup,
    rotations: NDArray[np.int64],
    translations: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Return the numbers of elements given by rotation and translation."""
    codes = _codes(group.t, group.modulus)
    order = np.argsort(codes)
    found = order[
        np.searchsorted(
            codes, _codes(translations, group.modulus), sorter=order
        )
    ]
    return rotations * group.n_t + found


def product_table(
    group: NetGroup, first: ArrayLike, second: ArrayLike
) -> NDArray[np.int64]:
    """Return the elements that act like one element after another one.

    Parameters
    ----------
    group : pormake.nets.operations.NetGroup
        The group.
    first, second : array_like of int, shapes (a,) and (b,)
        Elements. Those of ``second`` act before those of ``first``.

    Returns
    -------
    numpy.ndarray of int, shape (a, b)
    """
    (p, t), (q, s) = (np.divmod(x, group.n_t) for x in (first, second))
    pairs = np.ix_(p, q)
    return _element(
        group,
        group.product[pairs],
        group.t[group.excess[pairs]]
        + group.t[group.rotated[np.ix_(p, s)]]
        + group.t[t][:, None],
    )


def generated_by(
    group: NetGroup, generators: Iterable[int]
) -> NDArray[np.int64]:
    """Return the numbers of all elements of the group that some generate."""
    found = np.zeros(group.order, dtype=bool)
    found[0] = True
    elements, used = np.zeros(1, dtype=int), []
    for generator in generators:
        if found[generator]:
            continue
        used.append(generator)
        # The new group consists of parts as large as the old one.
        parts, smaller = [0], elements
        for part in parts:
            for image in product_table(group, used, [part])[:, 0].tolist():
                if not found[image]:
                    parts.append(image)
                    found[product_table(group, [image], smaller)[0]] = True
        elements = np.flatnonzero(found)
    return elements


def inverse_of(group: NetGroup, element: int) -> int:
    """Return the element that undoes another one."""
    back = int(np.argmin(group.product[element // group.n_t]))
    candidates = back * group.n_t + np.arange(group.n_t)
    left_over = product_table(group, [element], candidates)[0]
    return int(candidates[np.argmin(left_over)])


def is_closed(group: NetGroup, members: NDArray[np.int64]) -> bool:
    """Return whether the products of some elements are among them."""
    if len(members) in (1, group.order):
        return True
    # A table of all products takes hundreds of megabytes for a large group.
    return len(generated_by(group, members)) == len(members)


def subset_elements(
    group: NetGroup, members: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Return the elements in the order of ``group.subset(members)``."""
    p, t = np.divmod(members, group.n_t)
    rotations, first = np.unique(p, return_index=True)
    translations = group.t[t[first]][:, None] + group.t[t[p == 0]]
    return _element(group, rotations[:, None], translations).ravel()
