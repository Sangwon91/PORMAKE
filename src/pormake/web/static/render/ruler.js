// Distances and angles between atoms that are clicked, drawn over the picture.

import { add, cross, distance, dot, scale, subtract, unit } from "./math.js";

const MOST = 4;
const DEGREE = 180 / Math.PI;
const make = (name, attributes = {}) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
};

// The angle at b between a and c, in degrees.
export function angleAt(a, b, c) {
  const cosine = dot(unit(subtract(a, b)), unit(subtract(c, b)));
  return Math.acos(Math.min(1, Math.max(-1, cosine))) * DEGREE;
}

// The angle between the planes a-b-c and b-c-d, with the sign of IUPAC: positive
// if d is turned clockwise from a, looking along b-c.
export function torsion(a, b, c, d) {
  const axis = unit(subtract(c, b));
  const u = cross(subtract(b, a), axis);
  const v = cross(axis, subtract(d, c));
  return Math.atan2(dot(cross(u, v), axis), dot(u, v)) * DEGREE;
}

export class Ruler {
  constructor(element) {
    this.svg = make("svg", { class: "view-ruler", "aria-hidden": "true" });
    element.append(this.svg);
    this.atoms = [];
  }

  // Takes one more atom. A fifth one, or the last one again, starts anew.
  add(atom) {
    const last = this.atoms.at(-1);
    const isAgain = last && distance(last.position, atom.position) < 1e-6;
    this.atoms = isAgain || this.atoms.length === MOST ? [] : this.atoms;
    if (!isAgain) this.atoms.push(atom);
    this.#build();
  }

  clear() {
    this.atoms = [];
    this.#build();
  }

  // What is measured, in words.
  describe() {
    const places = this.atoms.map(({ position }) => position);
    const names = this.atoms.map(({ element, index }) => `${element}${index + 1}`);
    if (!places.length) return "Click two atoms for their distance, a third one for the angle, a fourth one for the torsion.";
    if (places.length === 1) return `${names[0]} – click a second atom.`;
    const parts = places.slice(1).map((p, i) => `${names[i]}–${names[i + 1]} ${distance(places[i], p).toFixed(3)} Å`);
    for (let i = 2; i < places.length; i += 1) {
      parts.push(`${names.slice(i - 2, i + 1).join("–")} ${angleAt(...places.slice(i - 2, i + 1)).toFixed(1)}°`);
    }
    if (places.length === 4) parts.push(`torsion ${torsion(...places).toFixed(1)}°`);
    return parts.join(", ");
  }

  #build() {
    this.lines = this.atoms.slice(1).map((_, i) => ({
      halo: make("line", { class: "view-ruler-halo" }), line: make("line", { class: "view-ruler-line" }), i,
    }));
    this.rings = this.atoms.map(() => make("circle", { r: 5, class: "view-ruler-ring" }));
    const places = this.atoms.map(({ position }) => position);
    this.labels = [
      ...places.slice(1).map((p, i) => ({ at: scale(add(places[i], p), 0.5), text: `${distance(places[i], p).toFixed(2)} Å` })),
      ...places.slice(2).map((p, i) => ({ at: places[i + 1], text: `${angleAt(places[i], places[i + 1], p).toFixed(1)}°`, below: 20 })),
    ].map((label) => {
      const node = make("text", { class: "view-ruler-text", "text-anchor": "middle" });
      node.textContent = label.text;
      return { ...label, node };
    });
    this.svg.replaceChildren(
      ...this.lines.flatMap(({ halo, line }) => [halo, line]), ...this.rings, ...this.labels.map(({ node }) => node),
    );
  }

  // Follows the camera.
  draw(camera) {
    if (!this.atoms.length) return;
    const { clientWidth, clientHeight } = this.svg.parentElement;
    const place = (point) => {
      const [x, y] = camera.project(point);
      return [(0.5 + 0.5 * x) * clientWidth, (0.5 - 0.5 * y) * clientHeight];
    };
    const points = this.atoms.map(({ position }) => place(position));
    for (const { halo, line, i } of this.lines) {
      for (const node of [halo, line]) {
        [["x1", points[i][0]], ["y1", points[i][1]], ["x2", points[i + 1][0]], ["y2", points[i + 1][1]]]
          .forEach(([key, value]) => node.setAttribute(key, value.toFixed(1)));
      }
    }
    this.rings.forEach((ring, i) => {
      ring.setAttribute("cx", points[i][0].toFixed(1));
      ring.setAttribute("cy", points[i][1].toFixed(1));
    });
    for (const { node, at, below = -7 } of this.labels) {
      const [x, y] = place(at);
      node.setAttribute("x", x.toFixed(1));
      node.setAttribute("y", (y + below).toFixed(1));
    }
  }
}
