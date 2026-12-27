"""The options of the decomposer and the values that they take."""

import inspect
from collections.abc import Callable, Iterable, Mapping
from typing import Literal, TypedDict, get_args

#: Where linkers and nodes are separated.
type Convention = Literal["blocks", "single-node", "all-node", "ligand"]
#: Where the bonds come from.
type Bonds = Literal["auto", "file", "distances"]
#: What becomes of molecules that are not bonded to the framework.
type Solvent = Literal["keep", "remove"]
#: What is done about hydrogen atoms that the file lacks.
type Hydrogen = Literal["report", "add"]
#: What is done if the file leaves room for several structures.
type Ambiguous = Literal["raise", "accept"]
#: Whose cell and places a crystal with new blocks starts from.
type StartingNet = Literal["crystal", "ideal"]

CONVENTIONS: tuple[Convention, ...] = get_args(Convention.__value__)
STARTING_NETS: tuple[StartingNet, ...] = get_args(StartingNet.__value__)
# Names a net in the results. Its vertices are no building blocks, so it is no option.
POINTS_OF_EXTENSION = "points-of-extension"

_CHOICES = {
    "convention": CONVENTIONS,
    "bonds": get_args(Bonds.__value__),
    "solvent": get_args(Solvent.__value__),
    "hydrogen": get_args(Hydrogen.__value__),
    "ambiguous": get_args(Ambiguous.__value__),
}
_SWITCHES = ("hydrogen_bonds",)


class DecomposeOptions(TypedDict, total=False):
    """The options of :func:`decompose` that can be written down, but its source."""

    convention: Convention
    block: str | int | None
    bonds: Bonds
    solvent: Solvent
    hydrogen: Hydrogen
    hydrogen_bonds: bool
    ambiguous: Ambiguous
    name: str | None


def check_options(options: Mapping[str, object]) -> None:
    """Refuse options with a value that does not exist.

    Parameters
    ----------
    options : dict
        Values by the name of the option. Names without a fixed set of values are
        ignored.

    Raises
    ------
    ValueError
        If a value is not one of those that the option takes.
    """
    if options.get("convention") == POINTS_OF_EXTENSION:
        raise ValueError(
            f"{POINTS_OF_EXTENSION!r} names a net only; its vertices are not "
            "building blocks: decompose with another convention and look at "
            f"nets()[{POINTS_OF_EXTENSION!r}]"
        )
    for name, value in options.items():
        choices = _CHOICES.get(name)
        if choices is not None and value not in choices:
            raise ValueError(
                f"{name} must be one of {', '.join(choices)}, not {value!r}"
            )
        if name in _SWITCHES and not isinstance(value, bool):
            raise ValueError(f"{name} must be True or False, not {value!r}")


def check_names(
    options: Iterable[str], function: Callable[..., object]
) -> None:
    """Refuse options that a function does not have.

    Parameters
    ----------
    options : dict
        Values by the name of the option.
    function : callable
        The function that will get them as keywords.

    Raises
    ------
    TypeError
        If the function has no option with one of the names.
    """
    possible = [
        name
        for name, parameter in inspect.signature(function).parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    ]
    if unknown := sorted(set(options).difference(possible)):
        raise TypeError(
            f"there is no option {', '.join(unknown)}; valid options are "
            f"{', '.join(possible)}"
        )
