"""Pack a finished structure: stack its layers, or put nets into each other.

The choices of the page and the command line, and what they become in the end.
The functions that do it are those of :mod:`pormake.packing.packing`.
"""

from dataclasses import dataclass
from typing import Literal

from ..assembly.contacts import CLASH_FRACTION
from ..assembly.framework import Framework
from ..packing.packing import (
    STACKINGS,
    PackingKind,
    Stacking,
    has_slip,
    interpenetrate,
    layers_per_cell,
    max_interpenetration,
    stack_layers,
)
from .messages import Facts, SelectionError, allow_more

#: Largest number of nets in each other, as far as the functions look for it.
MAX_NETS = 20
#: Stackings in which a layer moves by a length that one can choose.
SLIPPED = tuple(name for name in STACKINGS if has_slip(name))
#: What the functions take if nothing is said.
SLIP = 1.7


@dataclass(frozen=True)
class Packing:
    """How the pieces of a structure are packed after the build.

    Attributes
    ----------
    stacking : Stacking or ""
        One of :data:`pormake.packing.packing.STACKINGS`, empty to leave the layers as
        they are.
    slip, direction, spacing : float or None
        As :func:`pormake.stack_layers` takes them.
    nets : int
        How many copies of the structure are put into each other.
    inverted : bool
        Whether every second one of them is inverted.

    Raises
    ------
    pormake.web.messages.SelectionError
        If the choices do not go together.
    """

    stacking: Stacking | Literal[""] = ""
    slip: float = SLIP
    direction: float | None = None
    spacing: float | None = None
    nets: int = 1
    inverted: bool = False

    def __post_init__(self) -> None:
        """Refuse what the functions would ignore."""
        parse_stacking(self.stacking)
        if self.stacking not in SLIPPED and (
            self.slip != SLIP or self.direction is not None
        ):
            raise SelectionError(
                "A slip and its direction are only for layers that are "
                f"{' or '.join(SLIPPED)}."
            )
        if self.spacing is not None and not self.stacking:
            raise SelectionError(
                "To change the distance between layers, also choose how they "
                "are stacked, such as eclipsed."
            )
        if self.inverted and self.nets == 1:
            raise SelectionError("Inverted nets need at least 2 nets.")
        if self.stacking and self.nets > 1:
            raise SelectionError(
                "Stacking of layers and interpenetration of nets cannot be "
                "combined in one structure."
            )

    def __bool__(self) -> bool:
        """Return whether anything is to be done."""
        return bool(self.stacking) or self.nets > 1

    @property
    def most_copies(self) -> int:
        """int: By how much the number of atoms can grow."""
        return layers_per_cell(self.stacking) if self.stacking else self.nets

    def describe(self) -> str:
        """Return a part for the name of a structure."""
        if self.nets > 1:
            return f"{self.nets}{'-inverted' * self.inverted}-nets"
        spacing = "" if self.spacing is None else f"-{self.spacing:g}A"
        return self.stacking + spacing

    def call(self) -> str:
        """Return the call that does it, for the shown Python code."""
        if self.nets > 1:
            inverted = ", inverted=True" * self.inverted
            return f"pm.interpenetrate(framework, {self.nets}{inverted})"
        options = "".join(
            f", {name}={_shortest(value)}"
            for name, value in self._options().items()
        )
        return f'pm.stack_layers(framework, "{self.stacking}"{options})'

    def _options(self) -> dict[str, float]:
        """Return the arguments for layers that somebody has chosen."""
        options = {} if self.slip == SLIP else {"slip": self.slip}
        for name in ("direction", "spacing"):
            if (value := getattr(self, name)) is not None:
                options[name] = value
        return options

    def apply(self, framework: Framework, max_atoms: int) -> Framework:
        """Return the packed framework.

        Raises
        ------
        pormake.web.messages.SelectionError
            If the framework cannot be packed like that. If fewer nets have
            room, their number is one of the choices, and whether every second
            one has to be inverted.
        """
        if not self:
            return framework
        n_atoms = len(framework.atoms) * self.most_copies
        if n_atoms > max_atoms:
            raise SelectionError(
                f"This packing would have {n_atoms} atoms. The web page "
                f"builds at most {max_atoms}." + allow_more("--max-atoms")
            )
        packed: Framework
        try:
            if self.stacking:
                packed = stack_layers(
                    framework, self.stacking, **self._options()
                )
            else:
                packed = interpenetrate(
                    framework, self.nets, inverted=self.inverted
                )
            return packed
        except ValueError as error:
            raise SelectionError(
                _as_sentences(error), self._fewer_nets(framework)
            ) from error

    def _fewer_nets(self, framework: Framework) -> Facts:
        """Return the most nets with room as a choice, if any."""
        if self.stacking:
            return {}
        try:
            most = max_interpenetration(framework, MAX_NETS)
        except ValueError:
            return {}
        if most.copies == 1:
            return {}
        return {"nets": most.copies, "inverted": most.inverted}


def parse_stacking(text: str) -> Stacking | Literal[""]:
    """Read a way to stack layers, or an empty text to leave them as they are."""
    if not text:
        return ""
    if text in STACKINGS:
        return text
    raise SelectionError(
        f"{text!r} is not a known way to stack layers. It must be one of "
        f"{', '.join(STACKINGS)}."
    )


def name_pieces(kind: PackingKind) -> str:
    """Return the word for what a packing consists of."""
    match kind:
        case "layers":
            return "layers"
        case "interpenetration":
            return "nets"


def _shortest(value: float) -> str:
    """Write a number that Python reads back unchanged."""
    return repr(int(value) if value == int(value) else value)


def count_nets(framework: Framework) -> Facts:
    """Tell as ``room_for`` how many nets like this one have room in each other.

    ``inverted`` tells whether there is room only if every second one is, and
    ``room`` how far they are apart, None for a single one.

    Raises
    ------
    pormake.web.messages.SelectionError
        If the framework is no net.
    """
    try:
        most = max_interpenetration(framework, MAX_NETS)
        return {
            "room_for": most.copies,
            "inverted": most.inverted,
            "room": round(most.room, 4) if most.copies > 1 else None,
        }
    except ValueError as error:
        raise SelectionError(_as_sentences(error)) from error


def describe_packing(framework: Framework) -> Facts | None:
    """Return what the page tells of a packing, ``None`` without one.

    ``copy_of_atom`` follows the atoms of the CIF file.
    """
    packing = framework.info.get("packing")
    if packing is None:
        return None
    room = float(packing["room"])
    described: Facts = {
        "kind": packing["kind"],
        "summary": packing["summary"],
        "copies": packing["copies"],
        # Without a limit if there is nothing else close to a piece.
        "room": round(room, 4) if room < float("inf") else None,
        "overlaps": room < CLASH_FRACTION,
        "copy_of_atom": packing["copy_of_atom"].tolist(),
    }
    if packing.get("slip") is not None:
        described |= {
            "slip": packing["slip"],
            "direction": round(packing["direction"], 1),
        }
    return described


def _as_sentences(error: ValueError) -> str:
    """Write a message of the functions the way the page writes its own."""
    text = str(error)
    text = f"{text[0].upper()}{text[1:].removesuffix('.')}."
    if "shift=" in text:
        text += (
            " (shift is available in Python only; see pormake.interpenetrate.)"
        )
    return text
