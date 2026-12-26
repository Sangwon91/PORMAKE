"""The version of the installed package."""

from importlib.metadata import PackageNotFoundError, version


def package_version() -> str:
    """Return the version of PORMAKE, as ``pormake.__version__`` has it.

    Returns
    -------
    str
        ``"0+unknown"`` in a source tree that is on ``sys.path`` but not installed.
    """
    try:
        return version("pormake")
    except PackageNotFoundError:
        return "0+unknown"
