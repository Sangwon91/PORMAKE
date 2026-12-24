"""Print the CHANGELOG.md section of one version, for the release notes.

Usage: python3 .github/scripts/changelog_section.py 0.3.0
"""

import re
import sys
from pathlib import Path


def section(changelog, version):
    """Return the text below the heading of ``version``.

    The section ends at the next version heading or at the link
    definitions that close the file.
    """
    match = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## |^\[[^\]\n]+\]: |\Z)",
        changelog,
        flags=re.MULTILINE | re.DOTALL,
    )
    return match.group(1).strip() if match else ""


if __name__ == "__main__":
    notes = section(
        Path("CHANGELOG.md").read_text(encoding="utf-8"), sys.argv[1]
    )
    if not notes:
        sys.exit(f"CHANGELOG.md has no text under '## [{sys.argv[1]}]'")
    print(notes)
