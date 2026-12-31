"""Take the pictures of https://pormake.dartwork.io that the README shows.

``make site-pictures`` runs this with Google Chrome. It opens the public site, so run it again
after the site has changed.
"""

from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

SITE = "https://pormake.dartwork.io"
ASSETS = Path(__file__).parents[2] / "docs/assets"
CHOICES = [
    ("zirconium", "biphenyl"),
    ("zirconium", "tolane"),
    ("copper", "benzene"),
    ("zinc", "biphenyl"),
]
SECONDS_EACH = 2.2


def _shoot(page: Page) -> Image.Image:
    return Image.open(BytesIO(page.screenshot())).convert("RGB")


def _choose(page: Page, kind: str, value: str) -> None:
    page.locator(f'input[name="{kind}"][value="{value}"]').check(force=True)


def main() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        page = browser.new_page(
            viewport={"width": 1200, "height": 740}, device_scale_factor=1.5
        )
        page.goto(SITE, wait_until="networkidle")

        frames = []
        for cluster, linker in CHOICES:
            _choose(page, "cluster", cluster)
            _choose(page, "linker", linker)
            page.wait_for_timeout(4000)  # The crystal moves to its new size.
            frames.append(_shoot(page))
        frames[0].save(
            ASSETS / "site.webp",
            save_all=True,
            append_images=frames[1:],
            duration=int(SECONDS_EACH * 1000),
            loop=0,
            quality=82,
            method=6,
        )

        heading = page.get_by_role("heading", name="A few lines of Python")
        heading.evaluate(
            "it => window.scrollTo(0, it.getBoundingClientRect().top"
            " + window.scrollY - 40)"
        )
        page.wait_for_timeout(4000)
        _shoot(page).save(ASSETS / "site-crystals.webp", quality=85, method=6)
        browser.close()


if __name__ == "__main__":
    main()
