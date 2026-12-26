"""Keep what the last builds brought, for another packing of the same.

A request to build is always complete, so nobody depends on what is here. It
only spares building the same framework again when nothing but its packing has
changed.
"""

import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Mapping

#: Largest number of builds that are kept, and room for them together. One
#: with 30,000 atoms takes about 8 MB.
_MAX_BUILDS = 8
_MAX_BYTES = 100 * 2**20
#: Parts of a request that matter only after the build.
_AFTER_BUILD = {
    "stacking",
    "slip",
    "direction",
    "spacing",
    "nets",
    "inverted",
    "arrangement",
    "taken",
}


def key_of(body: Mapping[str, object]) -> str:
    """Return a text that is equal for requests with the same build."""
    before = {k: v for k, v in body.items() if k not in _AFTER_BUILD}
    text = json.dumps(before, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


class Kept:
    """The last builds, as the bytes that one process hands to the next.

    This process never reads them, so they cost it nothing but their memory.
    """

    def __init__(self) -> None:
        """Start without any."""
        self._builds: OrderedDict[str, bytes] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> bytes | None:
        """Return a build, which counts as used again, if it is here."""
        with self._lock:
            if key in self._builds:
                self._builds.move_to_end(key)
            return self._builds.get(key)

    def put(self, key: str, build: bytes) -> None:
        """Keep a build, and forget those that were used the longest ago."""
        with self._lock:
            self._builds[key] = build
            while (
                len(self._builds) > _MAX_BUILDS
                or sum(map(len, self._builds.values())) > _MAX_BYTES
            ):
                self._builds.popitem(last=False)

    def clear(self) -> None:
        """Forget all, as the nets may be others from now on."""
        with self._lock:
            self._builds.clear()
