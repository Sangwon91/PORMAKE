// Draws a building block as a small picture, flat from its broadest side.
//
// Lists show many blocks at once, for which the 3D view would be too much.

import { makeSvg } from "./common.js";
import { elementOf } from "./render/elements.js";
import { cross, dot, principalAxes } from "./render/math.js";

const WIDTH = 64;
const HEIGHT = 48;
const MARGIN = 4;
// Hydrogen atoms would only hide the others in blocks with more atoms.
const MANY_ATOMS = 60;

export function sketchBlock({ atoms, bonds }) {
  const svg = makeSvg("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, width: WIDTH, height: HEIGHT, "aria-hidden": "true", class: "sketch" });
  const isShown = ([symbol]) => symbol !== "H" || atoms.length <= MANY_ATOMS;
  if (!atoms.some(isShown)) return svg;
  const positions = atoms.map(([, ...position]) => position);
  const { axes: [right, up] } = principalAxes(positions);
  const toViewer = cross(right, up);
  const flat = positions.map((position) => [dot(position, right), dot(position, up)]);
  const [low, high] = [Math.min, Math.max].map((pick) => [0, 1].map((k) => pick(...flat.map((point) => point[k]))));
  // One angstrom has at most 9 pixels, so that small blocks look small.
  const zoom = Math.min(9, (WIDTH - 2 * MARGIN) / (high[0] - low[0] || 1), (HEIGHT - 2 * MARGIN) / (high[1] - low[1] || 1));
  const place = ([x, y]) => [
    WIDTH / 2 + zoom * (x - (low[0] + high[0]) / 2), HEIGHT / 2 - zoom * (y - (low[1] + high[1]) / 2),
  ].map((value) => value.toFixed(1));
  const points = flat.map(place);
  for (const [i, j] of bonds) {
    if (!isShown(atoms[i]) || !isShown(atoms[j])) continue;
    svg.append(makeSvg("line", { x1: points[i][0], y1: points[i][1], x2: points[j][0], y2: points[j][1] }));
  }
  const fromBack = [...atoms.keys()].filter((i) => isShown(atoms[i]))
    .sort((i, j) => dot(positions[i], toViewer) - dot(positions[j], toViewer));
  for (const i of fromBack) {
    const [symbol] = atoms[i];
    const [cx, cy] = points[i];
    if (symbol === "X") {
      svg.append(makeSvg("circle", { cx, cy, r: 2.2, class: "connection" }));
    } else {
      const { color, covalent } = elementOf(symbol);
      svg.append(makeSvg("circle", { cx, cy, r: Math.max(1.2, Math.min(3.6, 0.42 * covalent * zoom)).toFixed(1), fill: color }));
    }
  }
  return svg;
}
