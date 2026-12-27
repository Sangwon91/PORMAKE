"""Draw the picture of the README: a net, two building blocks, and their crystal.

Everything in it is what PORMAKE returns for HKUST-1. Net and crystal are the same cell,
seen from the same side at the same scale, so that each node can be found again.
"""

import itertools
from pathlib import Path

import numpy as np

import pormake as pm

TARGET = Path(__file__).parents[2] / "docs/assets/idea.svg"
WIDTH, HEIGHT, SIDE, TOP = 960, 372, 262, 40
# The two kinds of nodes, in the net and beside the block that takes their places.
NODES = ["#1d5fd1", "#d9730d"]
COLORS = {"H": "#ffffff", "C": "#4a4a4a", "O": "#d92b2b", "Cu": "#c77a3c"}
RADII = {"H": 0.3, "C": 0.42, "O": 0.45, "Cu": 0.75}
FAR = np.array([255, 255, 255])


def fade(color, depth):
    """Return a color as it looks behind mist: 0 is in front, 1 far away."""
    own = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
    mixed = own + (FAR - own) * 0.72 * np.clip(depth, 0, 1)
    return "#" + "".join(f"{round(x):02x}" for x in mixed)


def circle(place, radius, fill, line="#333", width=0.5):
    """Return a circle of SVG."""
    x, y = place[:2]
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{fill}" '
        f'stroke="{line}" stroke-width="{width}"/>'
    )


def line(start, end, color, width):
    """Return a line of SVG."""
    return (
        f'<line x1="{start[0]:.1f}" y1="{start[1]:.1f}" x2="{end[0]:.1f}" '
        f'y2="{end[1]:.1f}" stroke="{color}" stroke-width="{width:.1f}" '
        'stroke-linecap="round"/>'
    )


def text(x, y, words, size=15, color="#222", weight=400):
    """Return centered words of SVG."""
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="middle">{words}</text>'
    )


def draw_block(block, turn, center, scale, depth=None, open_ends=False):
    """Return bonds and atoms of a block as (depth, SVG), the farthest first."""
    places = block.atoms.positions @ turn.T
    symbols = block.atoms.get_chemical_symbols()
    shown = places[:, :2] * [scale, -scale] + center
    mist = np.zeros(len(places)) if depth is None else depth(places[:, 2])
    ends = set(block.connection_point_indices)
    drawn = []
    for i, j in block.bonds:
        is_open = open_ends and {i, j} & ends
        color = "#1d5fd1" if is_open else "#777777"
        far = (mist[i] + mist[j]) / 2
        width = max(0.9, 0.16 * scale)
        drawn.append(
            (
                places[[i, j], 2].mean(),
                line(shown[i], shown[j], fade(color, far), width),
            )
        )
    for i, symbol in enumerate(symbols):
        if i in ends:
            if open_ends:
                mark = circle(shown[i], 4.2, "#ffffff", "#1d5fd1", 2)
                drawn.append((places[i, 2] + 0.1, mark))
            continue
        ball = circle(
            shown[i],
            RADII[symbol] * scale,
            fade(COLORS[symbol], mist[i]),
            fade("#333333", mist[i]),
        )
        drawn.append((places[i, 2] + 0.1, ball))
    return drawn


def images_in(cell, place):
    """Yield the vectors that bring a place to each spot inside of the closed cell."""
    scaled = place @ np.linalg.inv(cell)
    for step in itertools.product((-1, 0, 1), repeat=3):
        moved = scaled + step
        if np.all((moved > -1e-3) & (moved < 1 + 1e-3)):
            yield np.array(step) @ cell


def draw_net(net, left, scale):
    """Return the net as SVG: edges, and nodes in the color of their type."""
    cell, places = net.atoms.cell[:], net.atoms.positions
    height = cell[2, 2]
    drawn = []

    def show(place):
        return place[:2] * [scale, -scale] + [left, TOP + SIDE]

    for slot in net.edge_indices:
        ends = [n.distance_vector for n in net.neighbor_list[slot]]
        for shift in images_in(cell, places[slot]):
            start, end = (places[slot] + shift + each for each in ends)
            middle = (start + end)[2] / 2
            color = fade("#8a94a6", 1 - middle / height)
            drawn.append((middle, line(show(start), show(end), color, 1.8)))
    for slot in net.node_indices:
        color = NODES[net.node_types[slot]]
        for shift in images_in(cell, places[slot]):
            place = places[slot] + shift
            ball = circle(
                show(place), 4.4, fade(color, 1 - place[2] / height), "#ffffff"
            )
            drawn.append((height + place[2], ball))
    return [mark for _, mark in sorted(drawn, key=lambda each: each[0])]


def draw_crystal(framework, net, left, scale):
    """Return every block of the cell as SVG, whole ones on the faces."""
    cell = framework.atoms.cell[:]
    drawn = []
    for slot in net.node_indices:
        block = framework.info["located_bbs"][slot]
        middle = block.connection_points.mean(axis=0)
        for shift in images_in(cell, middle):
            moved = block.copy()
            moved.atoms.positions += shift
            drawn += draw_block(
                moved,
                np.eye(3),
                np.array([left, TOP + SIDE]),
                scale,
                depth=lambda z: 1 - z / cell[2, 2],
            )
    return [mark for _, mark in sorted(drawn, key=lambda each: each[0])]


def main() -> None:
    """Build HKUST-1 and write the picture."""
    database = pm.Database(download=False)
    blocks = [database.get_bb("N10"), database.get_bb("N409")]
    framework = pm.Builder().build_by_type(
        database.get_topo("tbo"), dict(enumerate(blocks)), symmetrize=True
    )
    net = framework.info["topology"]
    scale = SIDE / framework.atoms.cell.lengths()[0]
    lefts = [38, WIDTH - SIDE - 38]
    middle = WIDTH / 2
    tilt, lean = np.radians(-62), np.radians(24)
    about_x = np.array(
        [
            [1, 0, 0],
            [0, np.cos(tilt), -np.sin(tilt)],
            [0, np.sin(tilt), np.cos(tilt)],
        ]
    )
    about_y = np.array(
        [
            [np.cos(lean), 0, np.sin(lean)],
            [0, 1, 0],
            [-np.sin(lean), 0, np.cos(lean)],
        ]
    )
    turns = [np.eye(3), about_y @ about_x]
    parts = draw_net(net, lefts[0], scale)
    for row, (block, turn) in enumerate(zip(blocks, turns, strict=True)):
        block.atoms.positions -= block.connection_points.mean(axis=0)
        center = np.array([middle + 22, TOP + 62 + 138 * row])
        marks = draw_block(block, turn, center, 13.5, open_ends=True)
        parts += [mark for _, mark in sorted(marks, key=lambda each: each[0])]
        parts.append(circle([middle - 74, center[1]], 7, NODES[row], "#fff"))
    parts += draw_crystal(framework, net, lefts[1], scale)
    base = TOP + SIDE + 48
    parts += [
        text(lefts[0] + SIDE / 2, base, "the net tbo", weight=600),
        text(middle, base, "two building blocks", weight=600),
        text(lefts[1] + SIDE / 2, base, "the crystal HKUST-1", weight=600),
        text(
            (lefts[0] + SIDE + middle - 90) / 2, TOP + SIDE / 2, "+", 34, "#888"
        ),
        text((lefts[1] + middle + 90) / 2, TOP + SIDE / 2, "→", 34, "#888"),
    ]
    TARGET.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" '
        'font-family="Helvetica, Arial, sans-serif">\n'
        "<title>A net and two building blocks give the crystal HKUST-1</title>\n"
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="10" fill="#ffffff"/>\n'
        + "\n".join(parts)
        + "\n</svg>\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
