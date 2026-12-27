"""Answers to requests about crystals that a visitor uploads."""

from collections.abc import Callable
from http import HTTPStatus

from ..blocks.periodic_block import Block
from . import crystals, decompositions, exchanges
from .answers import (
    RequestError,
    Response,
    Route,
    bad_request,
    json_response,
    stream,
)
from .blocks import resolve_reference
from .messages import BusyError, Facts, Failure, SelectionError
from .processes import Events, Runner
from .request_body import (
    Body,
    read_candidates,
    read_changes,
    read_crystal_name,
    read_cuts,
    read_exchange,
    read_number,
    read_target,
    read_text,
    read_uploads,
    read_ways,
)
from .selection import parse_slot, resolve_cap

#: Crystals that are read or cut at the same time.
MAX_CONCURRENT_CRYSTALS = 3

MAX_CONCURRENT_DECOMPOSITIONS = 2


class CrystalRequests:
    """What the page can ask about a crystal.

    Parameters
    ----------
    load_from : callable
        Takes uploaded files by their names, and returns the function that loads a block
        by its name.
    database : str
        The Python code that makes the database.
    max_bytes, max_seconds : float
        What one request may take of this computer.
    max_atoms : int
        Size of the largest structure that is built.

    Attributes
    ----------
    routes : list of Route
        The addresses that are answered here.
    """

    def __init__(
        self,
        load_from: Callable[[dict[str, str]], Callable[[str], Block]],
        database: str,
        *,
        max_bytes: float,
        max_seconds: float,
        max_atoms: int,
    ) -> None:
        """Prepare the processes that read the crystals."""
        self._load_from = load_from
        self._database = database
        self._max_seconds = max_seconds
        self._max_atoms = max_atoms
        self._crystals = Runner(MAX_CONCURRENT_CRYSTALS, max_bytes, max_seconds)
        self._decompositions = Runner(
            MAX_CONCURRENT_DECOMPOSITIONS, max_bytes, max_seconds
        )
        self.routes: list[Route] = [
            ("POST", r"/api/crystals", self._describe),
            ("POST", r"/api/crystals/blocks", self._cut),
            ("POST", r"/api/crystals/code", self._write_cuts),
            ("POST", r"/api/decompositions", self._take_apart),
            ("POST", r"/api/decompositions/builds", self._rebuild),
            ("POST", r"/api/decompositions/ranking", self._rank),
            ("POST", r"/api/decompositions/code", self._write_parts),
        ]

    def _run[*Arguments](
        self,
        task: Callable[[str, str, *Arguments], Facts | SelectionError],
        body: Body,
        *arguments: *Arguments,
    ) -> Facts:
        """Run a task about an uploaded crystal in a process of its own."""
        name, text = read_crystal_name(body), read_text(body, "text")
        outcome = self._crystals.run(task, name, text, *arguments)
        match outcome:
            case dict():
                return outcome
            case SelectionError():
                raise outcome
            case Failure(what=what, advice=advice):
                raise SelectionError(
                    f"Reading {name} {what}. Use a smaller crystal.{advice}"
                )

    def _describe(self, body: Body) -> Response:
        """Describe a crystal and its bonds."""
        return json_response(self._run(crystals.read_crystal, body))

    def _cut(self, body: Body) -> Response:
        """Cut bonds of a crystal and return the blocks."""
        cuts = read_cuts(body)
        return json_response(self._run(crystals.cut_crystal, body, cuts))

    def _write_cuts(self, body: Body) -> Response:
        """Write the Python code that cuts a crystal and saves blocks."""
        names = body.get("names", {})
        if not isinstance(names, dict):
            raise bad_request("names must be an object.")
        code = crystals.crystal_code(
            read_crystal_name(body),
            read_cuts(body),
            {parse_slot(number): read_text(names, number) for number in names},
        )
        return json_response({"code": code})

    def _take_apart(self, body: Body) -> Response:
        """Find blocks and net of a crystal, and stream what is known.

        One line has the parts, the next one the proof, and the last one what
        takes longer. An object with an ``error`` ends the stream.
        """
        # A part of the task may take somewhat longer than it was told.
        most = min(decompositions.MAX_SECONDS, self._max_seconds * 2 / 3)
        asked = read_number(
            body,
            "seconds",
            decompositions.SECONDS,
            0,
            decompositions.MAX_SECONDS,
        )
        return self._answer_about(
            body,
            lambda name, text, options, max_atoms: self._decompositions.start(
                decompositions.take_apart,
                name,
                text,
                options,
                max_atoms,
                min(asked, most),
                most,
                in_parts=True,
            ),
        )

    def _rebuild(self, body: Body) -> Response:
        """Build a crystal from its parts, some of them exchanged."""
        load = self._load_from(read_uploads(body))
        blocks = {
            name: resolve_reference(reference, load)
            for name, reference in read_exchange(body).items()
        }
        net, framework = read_target(body)
        changes = read_changes(body)
        caps = (
            resolve_cap(changes.cap, load),
            resolve_cap(changes.metal_cap, load) if changes.metal_cap else None,
        )
        return self._answer_about(
            body,
            lambda name, text, options, max_atoms: self._decompositions.start(
                decompositions.rebuild,
                name,
                text,
                options,
                max_atoms,
                blocks,
                net,
                framework,
                changes,
                caps,
            ),
        )

    def _rank(self, body: Body) -> Response:
        """Tell which blocks suit the place of a unit, and stream what is known.

        The first line compares their shapes. Another one follows after every block that
        was built in the crystal.
        """
        load = self._load_from(read_uploads(body))
        unit, names = read_candidates(body)
        candidates = {name: resolve_reference(name, load) for name in names}
        blocks = {
            name: resolve_reference(reference, load)
            for name, reference in read_exchange(body).items()
            if name != unit
        }
        net, framework = read_target(body)
        return self._answer_about(
            body,
            lambda name, text, options, max_atoms: self._decompositions.start(
                exchanges.rank,
                name,
                text,
                options,
                max_atoms,
                exchanges.Place(unit, blocks, net, framework),
                candidates,
                in_parts=True,
            ),
        )

    def _answer_about(
        self,
        body: Body,
        start: Callable[[str, str, decompositions.Options, int], Events[Facts]],
    ) -> Response:
        """Stream what a task finds out about an uploaded crystal.

        ``start`` starts it with the name and the text of the file, the options, and
        the largest number of atoms.
        """
        name, text = read_crystal_name(body), read_text(body, "text")
        options = read_ways(body)
        try:
            events = start(name, text, options, self._max_atoms)
        except BusyError:
            raise RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Other crystals are being taken apart. Try again when they "
                "are done.",
            ) from None
        return stream(events, _explain_stop)

    def _write_parts(self, body: Body) -> Response:
        """Write the Python code that takes a crystal apart."""
        code = decompositions.decomposition_code(
            read_crystal_name(body),
            read_ways(body),
            read_exchange(body),
            *read_target(body),
            read_changes(body),
            database=self._database,
        )
        return json_response({"code": code})


def _explain_stop(failure: Failure) -> Facts:
    """Make the last line of a crystal that was not taken apart."""
    if failure.what.startswith("failed"):
        return {"error": "This crystal cannot be read. The file is damaged."}
    return {
        "error": f"The search {failure.what}. Use a smaller crystal, or the "
        f"Python code instead.{failure.advice}"
    }
