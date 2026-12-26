"""What the application answers with: JSON, streams of it, and errors."""

import json
from collections.abc import Callable, Iterator
from http import HTTPStatus
from typing import Literal

from .messages import Facts, Failure
from .processes import Events


class RequestError(Exception):
    """A request that is answered with an error status and a sentence."""

    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


class Response:
    """Status, content type and body of an answer."""

    def __init__(
        self,
        body: bytes | Iterator[bytes],
        content_type: str = "application/json; charset=utf-8",
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        self.body = body
        self.content_type = content_type
        self.status = status


#: Method, pattern of the path, and what answers it. A POST request gives the answer its
#: body first; the groups of the pattern follow.
type Route = tuple[Literal["GET", "POST"], str, Callable[..., Response]]


def json_response(
    value: object, status: HTTPStatus = HTTPStatus.OK
) -> Response:
    """Answer with a JSON document."""
    return Response(to_json(value), status=status)


def to_json(value: object) -> bytes:
    """Encode a value; NaN is a bug, as browsers cannot read it."""
    return json.dumps(value, allow_nan=False, ensure_ascii=False).encode()


def stream(
    events: Events[Facts],
    explain: Callable[[Failure], Facts],
    keep: Callable[[bytes], None] | None = None,
) -> Response:
    """Answer with the events of a task as JSON lines.

    Blank lines show that it is running. The task ends when the visitor
    leaves. ``keep`` takes the entry ``kept`` of a result, which is not for
    the visitor.
    """

    def lines() -> Iterator[bytes]:
        try:
            yield b"\n"
            for event in events:
                match event:
                    case None:
                        yield b"\n"
                        continue
                    case Failure():
                        facts = explain(event)
                    case dict():
                        facts = event
                kept = facts.pop("kept", None) if keep else None
                if keep and isinstance(kept, bytes):
                    keep(kept)
                yield to_json(facts) + b"\n"
        finally:
            events.close()

    return Response(started(lines()), "application/x-ndjson")


def started(lines: Iterator[bytes]) -> Iterator[bytes]:
    """Run a generator to its first ``yield``.

    Only then does closing it, as servers do when a visitor leaves, run its
    ``finally`` block and give back what it holds.
    """
    next(lines)
    return lines


def bad_request(message: str) -> RequestError:
    """Make the error for a body that the page would never send."""
    return RequestError(HTTPStatus.BAD_REQUEST, message)
