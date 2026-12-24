// Draws nets, building blocks and structures with 3Dmol.js.

import { createViewer } from "./vendor/3Dmol.es6-min.js";

// Colors that stay apart for color-blind readers (Okabe and Ito).
const TYPE_COLORS = ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#56b4e9", "#d55e00", "#b5a800", "#7a7a7a"];
const CONNECTION_COLOR = "#ff3fa4";
// The default colors make copper look like oxygen.
const COLORS = { colorscheme: "Jmol" };
// Above this number, atoms are drawn without spheres to keep turning smooth.
const MANY_ATOMS = 6000;

export function typeColor(type) {
  return TYPE_COLORS[type % TYPE_COLORS.length];
}

const point = ([x, y, z]) => ({ x, y, z });
const add = (a, b) => a.map((v, i) => v + b[i]);
const toCartesian = (f, cell) => [0, 1, 2].map((k) => f[0] * cell[0][k] + f[1] * cell[1][k] + f[2] * cell[2][k]);

export class Viewer {
  constructor(element) {
    this.element = element;
    this.viewer = createViewer(element, { antialias: true });
    if (!this.viewer) throw new Error("The browser cannot show 3D graphics (WebGL is off).");
    const dark = window.matchMedia("(prefers-color-scheme: dark)");
    dark.addEventListener("change", () => this.#paintBackground());
    this.#paintBackground();
    element.addEventListener("keydown", (event) => this.#onKey(event));
  }

  #paintBackground() {
    // Transparent, so that the color of the page shows.
    this.viewer.setBackgroundColor("#000000", 0);
    this.lineColor = getComputedStyle(this.element).getPropertyValue("--muted").trim();
    this.redraw?.();
  }

  #onKey(event) {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const actions = {
      ArrowLeft: () => this.viewer.rotate(-10, "vy"),
      ArrowRight: () => this.viewer.rotate(10, "vy"),
      ArrowUp: () => this.viewer.rotate(-10, "vx"),
      ArrowDown: () => this.viewer.rotate(10, "vx"),
      "+": () => this.viewer.zoom(1.2),
      "=": () => this.viewer.zoom(1.2),
      "-": () => this.viewer.zoom(1 / 1.2),
      0: () => this.viewer.zoomTo(),
    };
    if (!actions[event.key]) return;
    event.preventDefault();
    actions[event.key]();
    this.viewer.render();
  }

  // Runs `draw` now, and again without moving the camera when colors change.
  #show(draw) {
    this.redraw = () => {
      this.viewer.removeAllModels();
      this.viewer.removeAllShapes();
      draw();
      this.viewer.render();
    };
    this.redraw();
    // Look along b with c upright, then a little from the side and above.
    this.viewer.setView([0, 0, 0, 0, 0, 0, 0, 1]);
    this.viewer.rotate(-90, "vx");
    this.viewer.rotate(18, "vy");
    this.viewer.rotate(12, "vx");
    this.viewer.zoomTo();
    this.viewer.render();
  }

  showNet(net) {
    this.#show(() => {
      const ends = net.edges.map((edge) => edge.map(([, ...position]) => position));
      const lengths = ends.map(([a, b]) => Math.hypot(...a.map((v, i) => v - b[i])));
      const size = Math.min(...lengths);
      const edges = this.viewer.addShape({ color: this.lineColor });
      for (const [a, b] of ends) {
        edges.addCylinder({ start: point(a), end: point(b), radius: 0.035 * size, fromCap: 1, toCap: 1 });
      }
      const shapes = new Map();
      const nodes = new Map(net.edges.flat().map((node) => [node.join(), node]));
      for (const [type, ...position] of nodes.values()) {
        const color = typeColor(type);
        if (!shapes.has(color)) shapes.set(color, this.viewer.addShape({ color }));
        shapes.get(color).addSphere({ center: point(position), radius: 0.14 * size });
      }
      this.#drawCell(net.cell);
    });
  }

  showBlock({ atoms, bonds }) {
    this.#show(() => {
      const model = this.#addModel(atoms, bonds);
      model.setStyle({}, { stick: { radius: 0.12, ...COLORS }, sphere: { scale: 0.25, ...COLORS } });
      model.setStyle({ elem: "X" }, {
        stick: { radius: 0.06, color: CONNECTION_COLOR },
        sphere: { radius: 0.3, color: CONNECTION_COLOR },
      });
    });
  }

  showFramework(cif) {
    const { cell, atoms, bonds } = readCif(cif);
    this.#show(() => {
      const model = this.#addModel(atoms, bonds);
      const style = { stick: { radius: 0.14, ...COLORS } };
      if (atoms.length <= MANY_ATOMS) style.sphere = { scale: 0.22, ...COLORS };
      model.setStyle({}, style);
      this.#drawCell(cell);
    });
  }

  #addModel(atoms, bonds) {
    const partners = atoms.map(() => []);
    for (const [i, j] of bonds) {
      partners[i].push(j);
      partners[j].push(i);
    }
    const model = this.viewer.addModel();
    model.addAtoms(atoms.map(([elem, x, y, z], i) => ({
      elem, x, y, z, serial: i, bonds: partners[i], bondOrder: partners[i].map(() => 1),
    })));
    return model;
  }

  #drawCell(cell) {
    const shape = this.viewer.addShape({ color: this.lineColor, wireframe: true });
    for (const axis of [0, 1, 2]) {
      const [u, v] = [0, 1, 2].filter((k) => k !== axis);
      for (const [i, j] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
        const start = [0, 0, 0];
        start[u] = i;
        start[v] = j;
        const end = [...start];
        end[axis] = 1;
        shape.addLine({ start: point(toCartesian(start, cell)), end: point(toCartesian(end, cell)) });
      }
    }
  }
}

// Reads the CIF files that PORMAKE writes, so that the view shows exactly what
// is downloaded. Atoms bonded across a face of the cell are repeated outside.
export function readCif(text) {
  const lines = text.split("\n").map((line) => line.trim()).filter((line) => line && !line.startsWith("#"));
  const number = (key) => Number(lines.find((line) => line.startsWith(key)).split(/\s+/)[1]);
  const [a, b, c] = ["a", "b", "c"].map((k) => number(`_cell_length_${k}`));
  const [alpha, beta, gamma] = ["alpha", "beta", "gamma"].map((k) => number(`_cell_angle_${k}`) * Math.PI / 180);
  const cx = Math.cos(beta);
  const cy = (Math.cos(alpha) - Math.cos(beta) * Math.cos(gamma)) / Math.sin(gamma);
  const cell = [
    [a, 0, 0],
    [b * Math.cos(gamma), b * Math.sin(gamma), 0],
    [c * cx, c * cy, c * Math.sqrt(1 - cx * cx - cy * cy)],
  ];

  const rows = (first) => {
    const start = lines.indexOf(first);
    if (start < 0) return [];
    let i = start;
    while (lines[i].startsWith("_")) i += 1;
    const found = [];
    for (; i < lines.length && !/^(loop_|_|data_)/.test(lines[i]); i += 1) found.push(lines[i].split(/\s+/));
    return found;
  };

  const index = new Map();
  const fractions = [];
  const atoms = rows("_atom_site_label").map(([label, symbol, ...rest], i) => {
    index.set(label, i);
    fractions.push(rest.slice(0, 3).map(Number));
    return [symbol, ...toCartesian(fractions[i], cell)];
  });

  const outside = new Map();
  const copyOutside = (i, image) => {
    const key = `${i} ${image}`;
    if (!outside.has(key)) {
      outside.set(key, atoms.length);
      atoms.push([atoms[i][0], ...toCartesian(add(fractions[i], image), cell)]);
    }
    return outside.get(key);
  };
  const bonds = [];
  for (const [label1, label2, , symmetry] of rows("_geom_bond_atom_site_label_1")) {
    const [i, j] = [index.get(label1), index.get(label2)];
    if (symmetry === ".") {
      bonds.push([i, j]);
    } else {
      const image = [...symmetry.split("_")[1]].map((digit) => Number(digit) - 5);
      bonds.push([i, copyOutside(j, image)]);
      bonds.push([copyOutside(i, image.map((n) => -n)), j]);
    }
  }
  return { cell, atoms, bonds };
}
