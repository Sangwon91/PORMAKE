"""The error of the decomposer."""

from typing import override

from .options import DecomposeOptions


class DecompositionError(ValueError):
    """A crystal cannot be read or taken apart; the message says why.

    Parameters
    ----------
    reason : str
        Reason decomposition failed, in complete sentences when advice is
        included.
    options : dict, optional
        Keyword arguments for :func:`decompose` that allow decomposition to
        succeed.
    purpose : str, optional
        What these options do, beginning with "to".

    Attributes
    ----------
    reason : str
        As given. ``str(error)`` adds the advice to it.
    options : dict
        As given, empty if no option helps.
    advice : str
        How to pass the options in Python, empty if there are none.

    Examples
    --------
    >>> import pormake as pm
    >>> try:
    ...     parts = pm.decompose("MOF-177-NH2.cif")
    ... except pm.DecompositionError as error:
    ...     print(error.options)
    ...     parts = pm.decompose("MOF-177-NH2.cif", **error.options)
    {'ambiguous': 'accept'}
    """

    def __init__(
        self,
        reason: str,
        *,
        options: DecomposeOptions | None = None,
        purpose: str = "",
    ) -> None:
        """Keep the reason and the options apart."""
        super().__init__(reason)
        self.reason = str(reason)
        self.options: DecomposeOptions = {}
        self.options.update(options or {})
        self._purpose = purpose

    @property
    def advice(self) -> str:
        """str: How to pass the options in Python."""
        if not self.options:
            return ""
        passed = " and ".join(f"{k}={v!r}" for k, v in self.options.items())
        return " ".join(["Pass", passed, self._purpose]).strip() + "."

    @override
    def __str__(self) -> str:
        """Return the reason and the advice."""
        return " ".join(filter(None, [self.reason, self.advice]))
