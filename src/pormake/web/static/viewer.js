// Draws nets, building blocks and structures with 3Dmol.js.

import { createViewer } from "./vendor/3Dmol.es6-min.js";

// Colors that stay apart for color-blind readers (Okabe and Ito).
const TYPE_COLORS = ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#56b4e9", "#d55e00", "#b5a800", "#7a7a7a"];
const CONNECTION_COLOR = "#ff3fa4";
const SELECTED_COLOR = "#ff3fa4";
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
    // The library keeps the events of its canvas to itself.
    element.addEventListener("pointerdown", (event) => { this.pressedAt = [event.pageX, event.pageY]; }, true);
    element.addEventListener("pointerup", (event) => this.#pick(event), true);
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
  #show(draw, { alongC = false } = {}) {
    this.redraw = () => {
      this.viewer.removeAllModels();
      this.viewer.removeAllShapes();
      draw();
      this.viewer.render();
    };
    this.redraw();
    this.viewer.setView([0, 0, 0, 0, 0, 0, 0, 1]);
    if (alongC) {
      this.viewer.rotate(6, "vy");
      this.viewer.rotate(-6, "vx");
    } else {
      // Look along b with c upright, then a little from the side and above.
      this.viewer.rotate(-90, "vx");
      this.viewer.rotate(18, "vy");
      this.viewer.rotate(12, "vx");
    }
    this.viewer.zoomTo();
    this.viewer.render();
  }

  showNet(net) {
    this.net = net;
    this.marks = { selected: [], used: new Map(), missing: new Set() };
    this.#show(() => this.#drawNet());
  }

  // Marks slots of the net: the selected ones, others in a color each, and
  // those that are missing, which are only hinted at.
  markSlots(marks) {
    this.marks = marks;
    if (this.net) this.redraw();
  }

  #drawNet() {
    const { net, marks } = this;
    const types = new Map(net.nodes.map(({ slot, type }) => [slot, type]));
    const ends = net.edges.map((edge) => edge.ends.map(({ position }) => position));
    const lengths = ends.map(([a, b]) => Math.hypot(...a.map((v, i) => v - b[i])));
    const size = Math.min(...lengths);
    const shapes = new Map();
    const shapeIn = (color) => {
      if (!shapes.has(color)) shapes.set(color, this.viewer.addShape({ color }));
      return shapes.get(color);
    };
    const selected = new Set(marks.selected);
    const missing = marks.missing ?? new Set();
    const colorOf = (slot) => {
      if (selected.has(slot)) return SELECTED_COLOR;
      return missing.has(slot) ? undefined : marks.used.get(slot);
    };
    net.edges.forEach(({ slot }, i) => {
      const [start, end] = ends[i].map(point);
      const mark = colorOf(slot);
      if (missing.has(slot)) {
        shapeIn(mark ?? this.lineColor).addDashedCylinder({
          start, end, radius: 0.02 * size, dashLength: 0.06 * size, gapLength: 0.06 * size, color: mark ?? this.lineColor,
        });
        return;
      }
      const radius = (mark ? 0.07 : 0.035) * size;
      shapeIn(mark ?? this.lineColor).addCylinder({ start, end, radius, fromCap: 1, toCap: 1 });
    });
    this.targets = net.edges.map(({ slot }, i) => ({
      kind: "edge", slot, position: ends[i][0].map((v, k) => (v + ends[i][1][k]) / 2),
    }));
    const nodes = new Map([...net.nodes, ...net.edges.flatMap((edge) => edge.ends)]
      .map(({ slot, position }) => [`${slot} ${position}`, { slot, position }]));
    for (const { slot, position } of nodes.values()) {
      const mark = colorOf(slot);
      const isOut = missing.has(slot);
      const color = (isOut && mark) || typeColor(types.get(slot));
      shapeIn(color).addSphere({ center: point(position), radius: (isOut ? 0.05 : 0.14) * size });
      if (mark && !isOut) this.viewer.addSphere({ center: point(position), radius: 0.2 * size, color: mark, opacity: 0.5 });
      this.targets.push({ kind: "node", slot, position });
    }
    this.#drawCell(net.cell);
  }

  // Tells `onPick` what is under the pointer when it was not dragged.
  #pick(event) {
    const [x, y] = this.pressedAt ?? [];
    const targets = this.net ? this.targets : this.bondTargets;
    if (Math.hypot(event.pageX - x, event.pageY - y) > 4 || !targets?.length) return;
    const places = this.viewer.modelToScreen(targets.map(({ position }) => point(position)));
    const distances = places.map((place) => Math.hypot(place.x - event.pageX, place.y - event.pageY));
    const nearest = Math.min(...distances);
    const target = targets[distances.indexOf(nearest)];
    if (nearest >= 16) this.onPick?.(null);
    else if (this.net) this.onPick?.({ kind: target.kind, slot: target.slot });
    else this.onPick?.({ kind: "bond", atoms: target.atoms });
  }

  clear() {
    this.net = null;
    this.bondTargets = [];
    this.#show(() => {});
  }

  showBlock({ atoms, bonds, open_bonds: openBonds }) {
    this.net = null;
    this.bondTargets = [];
    this.#show(() => {
      const model = this.#addModel(atoms, bonds);
      model.setStyle({}, { stick: { radius: 0.12, ...COLORS }, sphere: { scale: 0.25, ...COLORS } });
      model.setStyle({ elem: "X" }, {
        stick: { radius: 0.06, color: CONNECTION_COLOR },
        sphere: { radius: 0.3, color: CONNECTION_COLOR },
      });
      if (!openBonds.length) return; // an empty shape would count for the zoom
      // The bonds with which a rod or a sheet goes on.
      const open = this.viewer.addShape({ color: this.lineColor });
      for (const [start, end] of openBonds) {
        open.addDashedCylinder({
          start: point(start), end: point(end), radius: 0.08, dashLength: 0.2, gapLength: 0.15, color: this.lineColor,
        });
      }
    });
  }

  // Structures of rods are seen along the rods, which run along c. What a net
  // of rods or sheets looks like takes more than one cell to see. Returns how
  // many are drawn along each axis.
  showStructure({ cif, kind, repeats: wanted }) {
    this.net = null;
    this.numbers = null;
    let { cell, atoms, bonds, origins } = readCif(cif);
    // A bond is picked at its middle, in all places where it is drawn.
    this.bondTargets = bonds.map(([i, j]) => ({
      atoms: [origins[i], origins[j]], ends: [atoms[i].slice(1), atoms[j].slice(1)],
      position: [1, 2, 3].map((k) => (atoms[i][k] + atoms[j][k]) / 2),
    }));
    this.markedBonds = [];
    if (kind === "rod") ({ cell, atoms } = turnUpright(cell, atoms));
    let repeats = wanted ?? { rod: [2, 2, 1], sheet: [2, 2, 2] }[kind] ?? [1, 1, 1];
    if (8 * atoms.length > MANY_ATOMS) repeats = [1, 1, 1];
    const inCell = atoms.length;
    ({ atoms, bonds } = repeat(atoms, bonds, cell, repeats));
    this.#show(() => {
      const model = this.#addModel(atoms, bonds);
      const { numbers } = this;
      const colors = numbers ? { colorfunc: ({ serial }) => typeColor(numbers[origins[serial % inCell]]) } : COLORS;
      const style = { stick: { radius: 0.14, ...colors } };
      if (atoms.length <= MANY_ATOMS) style.sphere = { scale: 0.22, ...colors };
      model.setStyle({}, style);
      this.#drawCell(cell);
      this.#drawMarkedBonds();
    }, { alongC: kind === "rod" });
    return repeats;
  }

  // Colors the structure by one number per atom of the CIF; null brings the
  // colors of the elements back.
  colorBy(numbers) {
    this.numbers = numbers;
    this.redraw();
  }

  // Marks bonds of the structure, each given by the numbers of its atoms.
  markBonds(pairs) {
    const keyOf = (pair) => [...pair].sort((a, b) => a - b).join();
    const marked = new Set(pairs.map(keyOf));
    this.markedBonds = this.bondTargets.filter(({ atoms }) => marked.has(keyOf(atoms)));
    this.redraw();
  }

  #drawMarkedBonds() {
    if (!this.markedBonds.length) return;
    const shape = this.viewer.addShape({ color: SELECTED_COLOR });
    for (const { ends: [start, end] } of this.markedBonds) {
      shape.addCylinder({ start: point(start), end: point(end), radius: 0.22, fromCap: 1, toCap: 1 });
    }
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

// Turns a cell and its atoms so that c points along z.
function turnUpright(cell, atoms) {
  const cross = ([a, b, c], [d, e, f]) => [b * f - c * e, c * d - a * f, a * e - b * d];
  const unit = (v) => v.map((x) => x / Math.hypot(...v));
  const z = unit(cell[2]);
  const y = unit(cross(z, cell[0]));
  const axes = [cross(y, z), y, z];
  const turn = (v) => axes.map((axis) => axis.reduce((sum, x, k) => sum + x * v[k], 0));
  return { cell: cell.map(turn), atoms: atoms.map(([symbol, ...position]) => [symbol, ...turn(position)]) };
}

function repeat(atoms, bonds, cell, [na, nb, nc]) {
  const all = { atoms: [], bonds: [] };
  for (let i = 0; i < na * nb * nc; i += 1) {
    const shift = toCartesian([i % na, Math.floor(i / na) % nb, Math.floor(i / (na * nb))], cell);
    const first = all.atoms.length;
    for (const [symbol, ...position] of atoms) all.atoms.push([symbol, ...add(position, shift)]);
    for (const [j, k] of bonds) all.bonds.push([first + j, first + k]);
  }
  return all;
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

  const origins = atoms.map((_, i) => i); // of the copies outside, too
  const outside = new Map();
  const copyOutside = (i, image) => {
    const key = `${i} ${image}`;
    if (!outside.has(key)) {
      outside.set(key, atoms.length);
      origins.push(i);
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
  return { cell, atoms, bonds, origins };
}
