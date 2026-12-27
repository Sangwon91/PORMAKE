"""The files that the page consists of."""

from importlib.resources import files

PAGE = "index.html"

#: The only other files served, with their content types.
STATIC_FILES = {
    "app.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "viewer.css": "text/css; charset=utf-8",
    "crystal.js": "text/javascript; charset=utf-8",
    "apart.js": "text/javascript; charset=utf-8",
    "sketch.js": "text/javascript; charset=utf-8",
    "many.js": "text/javascript; charset=utf-8",
    "choices.js": "text/javascript; charset=utf-8",
    "work.js": "text/javascript; charset=utf-8",
    "exchanges.js": "text/javascript; charset=utf-8",
    "changes.js": "text/javascript; charset=utf-8",
    "defects.js": "text/javascript; charset=utf-8",
    "packing.js": "text/javascript; charset=utf-8",
    "common.js": "text/javascript; charset=utf-8",
    "viewer.js": "text/javascript; charset=utf-8",
    "icon.svg": "image/svg+xml",
    **{
        f"render/{file.name}": "text/javascript; charset=utf-8"
        for file in files(__package__).joinpath("static", "render").iterdir()
        if file.name.endswith(".js")
    },
}


def read_asset(name: str) -> bytes:
    """Read a file of the page from the installed package.

    Parameters
    ----------
    name : str
        ``PAGE`` or one of ``STATIC_FILES``. It is not checked.
    """
    return files(__package__).joinpath("static", *name.split("/")).read_bytes()
