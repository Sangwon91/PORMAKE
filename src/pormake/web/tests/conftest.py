"""What the tests of the web page share."""

import pickle

import pytest

from pormake.web.app import Application
from pormake.web.processes import Runner


@pytest.fixture(scope="module")
def app(layer_cache):
    """Share a page that works in this process and finds the layers hcb and sql.

    A new process takes most of a second to import everything, more than most
    builds. The tests of the server and of the limits start real ones.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PORMAKE_CACHE_DIR", str(layer_cache))
        app = Application()
        parts = (app, app._catalog, app._batches, app._crystal_requests)
        for part in parts:
            for value in vars(part).values():
                if isinstance(value, Runner):
                    value.start = start_here
        yield app


def start_here(task, *arguments, in_parts=False):
    """Do what ``Runner.start`` does, without a process."""
    task, arguments = _pickled((task, arguments))

    def events():
        yield None
        outcome = task(*arguments)
        yield from map(_pickled, outcome if in_parts else [outcome])

    running = events()
    next(running)
    return running


def _pickled(value):
    """Return what another process would see of a value."""
    return pickle.loads(pickle.dumps(value))
