// Turns nets, building blocks and structures into spheres, cylinders and what
// they look like. The result does not depend on the camera or the light.

import { elementOf } from "./elements.js";
import { drawNet } from "./pieces.js";
import { findPolyhedra, meshPolyhedron } from "./polyhedra.js";
import {
  add, distance, hexToRgb, luminance, mix, norm, scale, subtract, toCartesian, toLinear, unit,
} from "./math.js";

const PLASTIC = 0;
const METAL = 1;
const GLASS = 2;
const THIN = 3;
// Panes reflect less than bare glass does, as if they were coated like lenses.
// Otherwise the lamps in them would hide the color.
const PANE_INDEX = 1.28;
const PORE_INDEX = 1.22; // there is a lot of it, one behind the other

// Colors that stay apart for color-blind readers (Okabe and Ito).
const TYPE_COLORS = ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#56b4e9", "#d55e00", "#b5a800", "#7a7a7a"];
export const typeColor = (type) => TYPE_COLORS[type % TYPE_COLORS.length];
const CONNECTION_COLOR = "#ff3fa4";
const CUT_COLOR = "#ff2d95"; // of bonds that are marked, on the page "pink"

const BOND_RADIUS = 0.135;
const STICK_RADIUS = 0.17;
// The length that an edge of a net gets, so that all scenes have parts of
// about the same size.
const EDGE_LENGTH = 4;

// Collects primitives. `Scene` is what they are packed into.
export class Parts {
  constructor() {
    this.spheres = [];
    this.cylinders = [];
    this.meshes = [];
    this.looks = [];
    this.lookOf = new Map();
  }

  // A look is a color and a finish; equal ones are stored once.
  look(color, { kind = PLASTIC, roughness = 0.4, coat = 0, coatRoughness = 0.1, index = 1.5 } = {}) {
    const numbers = [...color, kind, roughness, coat, coatRoughness, index];
    const key = numbers.join();
    if (!this.lookOf.has(key)) {
      this.lookOf.set(key, this.looks.length);
      this.looks.push(numbers);
    }
    return this.lookOf.get(key);
  }

  // `source` is what a click on the primitive reports.
  sphere(center, radius, look, source = null) {
    this.spheres.push({ center, radius, look, source });
    return this.spheres.length - 1;
  }

  // Between two spheres, from surface to surface. `seams` adds up 1 for a
  // joint at the start, 2 at the end and 4 in the middle.
  bond(i, j, radius, { looks, seams = 3, source = null } = {}) {
    const [p, q] = [this.spheres[i], this.spheres[j]];
    const axis = subtract(q.center, p.center);
    const length = norm(axis);
    const from = inset(p.radius, radius);
    const to = inset(q.radius, radius);
    if (length - from - to < 1e-3) return;
    const start = add(p.center, scale(axis, from / length));
    const end = subtract(q.center, scale(axis, to / length));
    this.cylinder(start, end, radius, looks ?? [p.look, q.look], { probes: [i, j], seams, source });
  }

  cylinder(start, end, radius, looks, { probes = [-1, -1], seams = 0, source = null } = {}) {
    this.cylinders.push({ start, end, radius, looks, probes, seams, source });
  }

  // Triangles of thin glass. `points` and `normals` hold three numbers for each
  // corner, `triangles` three corners each.
  mesh(points, normals, triangles, look) {
    this.meshes.push({ points, normals, triangles, look });
  }

  // The edges of the unit cell as thin steel rods, or of its base alone.
  cell(cell, radius, { base = [0, 0, 0], isFlat = false } = {}) {
    const look = this.look([0.6, 0.61, 0.62], { kind: METAL, roughness: 0.38 });
    const source = { kind: "cell" };
    const corner = (f) => add(base, toCartesian(f, cell));
    for (let i = 0; i < (isFlat ? 4 : 8); i += 1) {
      this.sphere(corner([i & 1, (i >> 1) & 1, i >> 2]), 1.7 * radius, look, source);
    }
    for (const axis of isFlat ? [0, 1] : [0, 1, 2]) {
      const [u, v] = [0, 1, 2].filter((k) => k !== axis);
      for (const [i, j] of isFlat ? [[0, 0], [1, 0]] : [[0, 0], [0, 1], [1, 0], [1, 1]]) {
        const start = [0, 0, 0];
        start[u] = i;
        start[v] = j;
        const end = [...start];
        end[axis] = 1;
        this.cylinder(corner(start), corner(end), radius, [look, look], { source });
      }
    }
  }
}

// How deep a cylinder has to go into a sphere for its rim to disappear.
const inset = (sphere, cylinder) => (sphere > cylinder ? 0.985 * Math.sqrt(sphere ** 2 - cylinder ** 2) : 0);

function packFaces(meshes) {
  const faces = new Float32Array(16 * meshes.reduce((sum, { triangles }) => sum + triangles.length / 3, 0));
  let at = 0;
  for (const { points, normals, triangles, look } of meshes) {
    for (let i = 0; i < triangles.length; i += 3, at += 16) {
      for (let k = 0; k < 3; k += 1) {
        const corner = 3 * triangles[i + k];
        for (let j = 0; j < 3; j += 1) faces[at + 4 * k + j] = points[corner + j];
        faces[at + 4 * k + 3] = packNormal(normals[corner], normals[corner + 1], normals[corner + 2]);
      }
      faces[at + 12] = look;
    }
  }
  return faces;
}

// A direction as one whole number that a float can hold, see `cornerNormal` in
// glsl-common.js (Meyer et al., "On floating-point normal vectors", 2010).
function packNormal(x, y, z) {
  const sum = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
  let [p, q] = [x / sum, y / sum];
  if (z < 0) [p, q] = [(1 - Math.abs(q)) * (p < 0 ? -1 : 1), (1 - Math.abs(p)) * (q < 0 ? -1 : 1)];
  const step = (v) => Math.round((0.5 * v + 0.5) * 4095);
  return step(p) + 4096 * step(q);
}

export class Scene {
  constructor(parts, { cell = null, unitLength = 1, ...rest } = {}) {
    const { spheres, cylinders } = parts;
    Object.assign(this, { cell, unitLength, nSpheres: spheres.length, nCylinders: cylinders.length }, rest);
    this.count = spheres.length + cylinders.length;
    // Three rows of four numbers for each primitive, see `fetchPrimitive`.
    this.primitives = new Float32Array(12 * this.count);
    this.sources = [];
    [...spheres, ...cylinders].forEach((part, i) => {
      const isSphere = i < spheres.length;
      const looks = isSphere ? part.look : part.looks[0] + 1024 * part.looks[1];
      const [a, b] = isSphere ? [part.center, part.center] : [part.start, part.end];
      const probes = isSphere ? [i, i] : part.probes;
      this.primitives.set([...a, part.radius, ...b, looks, ...probes, part.seams ?? 0, 0], 12 * i);
      this.sources.push(part.source);
    });
    // Four rows of four numbers for each face: three corners with their
    // normals, and the look.
    this.meshes = parts.meshes;
    this.faces = packFaces(parts.meshes);
    this.nFaces = this.faces.length / 16;
    this.palette = new Float32Array(parts.looks.flat());
    this.looks = parts.looks;
    this.hasGlass = parts.looks.some((look) => look[3] === GLASS);
    this.color = this.#meanColor([...spheres, ...cylinders]);
    this.#measure();
  }

  // What `packPrimitives` in bvh.js needs.
  solids() {
    const { primitives, nSpheres, faces } = this;
    const isClear = this.sources.map((_, i) => this.looks[primitives[12 * i + 7] % 1024][3] === GLASS);
    return { primitives, nSpheres, faces, isClear };
  }

  // A sentence for those who do not see the picture.
  describe() {
    if (this.kind === "net") return `Net with ${this.nNodes} nodes and ${this.nEdges} edges.`;
    const counts = new Map();
    for (const { kind, element } of this.sources.filter(Boolean)) {
      if (kind === "atom") counts.set(element, (counts.get(element) ?? 0) + 1);
    }
    const list = [...counts].sort(([a], [b]) => a.localeCompare(b)).map(([element, n]) => `${n} ${element}`).join(", ");
    return `${this.kind === "block" ? "Building block" : "Structure"} with the atoms ${list}.`;
  }

  // What light has that comes from the model, each part by its size.
  #meanColor(parts) {
    let sum = [0, 0, 0];
    let total = 0;
    for (const { radius, start, end, look, looks } of parts) {
      const area = start ? distance(start, end) * radius : 2 * radius * radius;
      sum = add(sum, scale(this.looks[look ?? looks[0]], area));
      total += area;
    }
    return scale(sum, 1 / (total || 1));
  }

  #measure() {
    const low = [Infinity, Infinity, Infinity];
    const high = [-Infinity, -Infinity, -Infinity];
    const { primitives } = this;
    for (let i = 0; i < primitives.length; i += 12) {
      for (const at of [i, i + 4]) {
        for (let k = 0; k < 3; k += 1) {
          low[k] = Math.min(low[k], primitives[at + k] - primitives[i + 3]);
          high[k] = Math.max(high[k], primitives[at + k] + primitives[i + 3]);
        }
      }
    }
    this.center = this.count ? mix(low, high, 0.5) : [0, 0, 0];
    this.radius = 1;
    for (let i = 0; i < primitives.length; i += 12) {
      const away = (at) => distance(primitives.subarray(at, at + 3), this.center) + primitives[i + 3];
      this.radius = Math.max(this.radius, away(i), away(i + 4));
    }
  }

  // Colors the bonds between the given pairs of atoms and makes them thicker,
  // and gives all others their own look again. Returns whether that changed
  // anything.
  paintBonds(pairs) {
    const keyOf = ([i, j]) => (i < j ? `${i},${j}` : `${j},${i}`);
    const wanted = new Set(pairs.map(keyOf));
    this.ownLooks ??= new Map();
    let isChanged = false;
    for (let i = this.nSpheres; i < this.count; i += 1) {
      const source = this.sources[i];
      const isWanted = source?.kind === "bond" && wanted.has(keyOf(source.atoms));
      if (isWanted === this.ownLooks.has(i)) continue;
      const at = 12 * i;
      if (isWanted) {
        this.ownLooks.set(i, [this.primitives[at + 3], this.primitives[at + 7]]);
        this.primitives[at + 3] *= 1.8;
        this.primitives[at + 7] = 1025 * this.cutLook;
      } else {
        [this.primitives[at + 3], this.primitives[at + 7]] = this.ownLooks.get(i);
        this.ownLooks.delete(i);
      }
      isChanged = true;
    }
    return isChanged;
  }

  // Marks primitives with a line around them.
  mark(isMarked) {
    let changed = false;
    this.sources.forEach((source, i) => {
      const value = source && isMarked(source, i) ? 1 : 0;
      changed ||= this.primitives[12 * i + 11] !== value;
      this.primitives[12 * i + 11] = value;
    });
    this.hasMarks = this.sources.some((_, i) => this.primitives[12 * i + 11]);
    return changed;
  }

  // The first primitive on a ray, or null. Everything is thicker by `spread`
  // for each angstrom that it is away, for pointers that are not exact.
  pick(origin, direction, isWanted = () => true, spread = 0) {
    let best = null;
    for (let i = 0; i < this.count; i += 1) {
      const t = this.#meet(i, origin, direction, spread);
      if (t !== null && (!best || t < best.t) && isWanted(this.sources[i], i)) best = { t, id: i };
    }
    return best;
  }

  // The same calculation as `meetPrimitive` in glsl-common.js.
  #meet(i, o, d, spread) {
    const p = this.primitives;
    const at = 12 * i;
    const f = [o[0] - p[at], o[1] - p[at + 1], o[2] - p[at + 2]];
    const b = -(f[0] * d[0] + f[1] * d[1] + f[2] * d[2]);
    const r = p[at + 3] + spread * Math.max(0, b);
    if (i < this.nSpheres) {
      const h = r * r - (f[0] + b * d[0]) ** 2 - (f[1] + b * d[1]) ** 2 - (f[2] + b * d[2]) ** 2;
      if (h < 0) return null;
      const t = b - Math.sqrt(h);
      return t >= 0 ? t : null;
    }
    const axis = [p[at + 4] - p[at], p[at + 5] - p[at + 1], p[at + 6] - p[at + 2]];
    const height = Math.hypot(axis[0], axis[1], axis[2]);
    for (let k = 0; k < 3; k += 1) axis[k] /= height;
    const oz = f[0] * axis[0] + f[1] * axis[1] + f[2] * axis[2];
    const dz = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2];
    let [dd, od, oo] = [0, 0, 0];
    for (let k = 0; k < 3; k += 1) {
      const op = f[k] - oz * axis[k];
      const dp = d[k] - dz * axis[k];
      dd += dp * dp;
      od += op * dp;
      oo += op * op;
    }
    dd = Math.max(dd, 1e-12);
    const middle = -od / dd;
    const h = r * r - (oo + middle * od);
    if (h < 0) return null;
    const half = Math.sqrt(h / dd);
    const inverse = 1 / (Math.abs(dz) < 1e-9 ? 1e-9 : dz);
    const slab = [-oz * inverse, (height - oz) * inverse].sort((a, b) => a - b);
    const enter = Math.max(middle - half, slab[0]);
    return enter < Math.min(middle + half, slab[1]) && enter >= 0 ? enter : null;
  }
}

// ----------------------------------------------------------------- materials

// The finish of an element. Metals shine, everything else is satin plastic;
// so the nodes of a framework stand out from its linkers.
function makeLook(parts, element, material) {
  const color = toLinear(hexToRgb(element.color));
  if (material === "glass") {
    // Deeper than the usual colors, as light passes and gets paler.
    const strongest = Math.max(...color);
    const smoke = 0.3 + 0.7 * Math.sqrt(strongest);
    const tint = color.map((v) => smoke * (0.18 + 0.8 * (v / strongest) ** 1.3));
    return parts.look(tint, { kind: GLASS, roughness: 0, index: 1.5 });
  }
  if (material === "matte") return parts.look(paint(color), { roughness: 0.85, index: 1.4 });
  if (element.isMetal) return parts.look(shine(element, color), { kind: METAL, roughness: 0.24 });
  return parts.look(paint(color), { roughness: 0.42, coat: 0.35, coatRoughness: 0.13 });
}

// White paint reflects four fifths of the light, not all of it, and black one
// not nothing.
const paint = (color) => color.map((v) => 0.018 + 0.8 * v);

// The measured color of a metal, with some of the color by which chemists
// know it. Most metals are gray and would look the same.
function shine({ reflectance }, color) {
  const usual = scale(color, 0.5 / Math.max(luminance(color), 0.2));
  const measured = reflectance ?? [0.62, 0.6, 0.57];
  return mix(measured, usual, reflectance ? 0.4 : 0.65).map((v) => Math.min(0.98, Math.max(0.05, v)));
}

function atomRadius(element, style) {
  if (style === "space") return element.vanDerWaals;
  if (style === "stick") return element.isMetal ? 0.34 : STICK_RADIUS;
  return 0.13 + 0.33 * element.covalent;
}

// Adds atoms and bonds; `sources` tells what each atom is.
function addMolecule(parts, atoms, bonds, { style, material, sourceOf = () => null, bondSourceOf = () => null }) {
  const looks = new Map();
  const spheres = atoms.map(([symbol, ...position], i) => {
    if (symbol === "X") {
      if (!looks.has("X")) {
        looks.set("X", parts.look(paint(toLinear(hexToRgb(CONNECTION_COLOR))), { roughness: 0.42, coat: 0.35 }));
      }
      return parts.sphere(position, style === "stick" ? 0.22 : 0.26, looks.get("X"), sourceOf(i));
    }
    const element = elementOf(symbol);
    if (!looks.has(symbol)) looks.set(symbol, makeLook(parts, element, material));
    return parts.sphere(position, atomRadius(element, style), looks.get(symbol), sourceOf(i));
  });
  if (style === "space") return spheres;
  const radius = style === "stick" ? STICK_RADIUS : BOND_RADIUS;
  // Bonds stay solid between atoms of glass: this is how such models are made.
  const solid = new Map();
  const solidLook = (i) => {
    const symbol = atoms[i][0];
    if (material !== "glass" || symbol === "X") return looks.get(symbol);
    if (!solid.has(symbol)) solid.set(symbol, makeLook(parts, { ...elementOf(symbol), isMetal: false }, "model"));
    return solid.get(symbol);
  };
  bonds.forEach(([i, j], k) => {
    const pair = [solidLook(i), solidLook(j)];
    const middle = pair[0] === pair[1] ? 0 : 4;
    const seams = style === "stick" ? middle : 3;
    const isLoose = atoms[i][0] === "X" || atoms[j][0] === "X";
    parts.bond(spheres[i], spheres[j], isLoose ? 0.6 * radius : radius, { looks: pair, seams, source: bondSourceOf(k) });
  });
  return spheres;
}

// Panes between the atoms around each metal, in its color.
function addPolyhedra(parts, atoms, bonds) {
  const elements = atoms.map(([symbol]) => elementOf(symbol));
  for (const polyhedron of findPolyhedra(atoms, bonds, (i) => elements[i].isMetal)) {
    const color = toLinear(hexToRgb(elements[polyhedron.center].color));
    const strongest = Math.max(...color);
    const pane = parts.look(color.map((v) => 0.3 + 0.62 * (v / strongest) ** 0.8), { kind: THIN, index: PANE_INDEX });
    const frame = parts.look(paint(color), { roughness: 0.35, coat: 0.5 });
    const { points, normals, triangles, edges } = meshPolyhedron(polyhedron);
    parts.mesh(points, normals, triangles, pane);
    for (const [start, end] of edges) parts.cylinder(start, end, 0.035, [frame, frame]);
  }
}

// The surface that a probe can reach, in every cell that is drawn, and the
// largest sphere that fits, in the pore nearest to the middle.
function addPores(parts, { points, normals, sphere }, { cell, repeats, hasSurface, hasSphere }) {
  if (hasSurface && points.length) {
    const look = parts.look([0.8, 0.935, 0.965], { kind: THIN, index: PORE_INDEX });
    const triangles = Uint32Array.from({ length: points.length / 3 }, (_, i) => i);
    for (let m = 0; m < repeats[0] * repeats[1] * repeats[2]; m += 1) {
      const place = [m % repeats[0], Math.floor(m / repeats[0]) % repeats[1], Math.floor(m / (repeats[0] * repeats[1]))];
      const shift = toCartesian(place, cell);
      parts.mesh(m ? points.map((v, i) => v + shift[i % 3]) : points, normals, triangles, look);
    }
  }
  if (hasSphere && sphere) {
    const look = parts.look([1, 0.89, 0.55], { kind: THIN, index: PANE_INDEX });
    const center = toCartesian(sphere.center.map((v, k) => v + Math.floor((repeats[k] - 1) / 2)), cell);
    parts.mesh(...bubble(center, sphere.radius), look);
  }
}

// A sphere of triangles: the six sides of a cube, blown up.
function bubble(center, radius, steps = 28) {
  const points = [];
  const normals = [];
  const triangles = [];
  for (let side = 0; side < 6; side += 1) {
    const first = points.length / 3;
    for (let i = 0; i < (steps + 1) ** 2; i += 1) {
      // Even angles make triangles of about the same size.
      const [u, v] = [i % (steps + 1), Math.floor(i / (steps + 1))].map((k) => Math.tan((k / steps - 0.5) * Math.PI / 2));
      const n = [0, 0, 0];
      n[side % 3] = side < 3 ? 1 : -1;
      n[(side + 1) % 3] = u;
      n[(side + 2) % 3] = v;
      const direction = unit(n);
      normals.push(...direction);
      points.push(...add(center, scale(direction, radius)));
    }
    for (let i = 0; i < steps * steps; i += 1) {
      const a = first + Math.floor(i / steps) * (steps + 1) + (i % steps);
      triangles.push(a, a + 1, a + steps + 2, a, a + steps + 2, a + steps + 1);
    }
  }
  return [points, normals, triangles];
}

// ------------------------------------------------------------------- scenes

// A net: balls for nodes and rods for edges. `used` maps slots to colors.
export function netScene(net, { used = new Map() } = {}) {
  const parts = new Parts();
  const drawn = drawNet(net);
  const lengths = net.edges.map(({ ends: [a, b] }) => distance(a.position, b.position));
  const shortest = Math.min(...lengths.filter((length) => length > 1e-6));
  const factor = Number.isFinite(shortest) ? EDGE_LENGTH / shortest : 1;
  const plastic = { roughness: 0.36, coat: 0.5, coatRoughness: 0.1 };
  const painted = (color) => parts.look(paint(toLinear(hexToRgb(color))), plastic);
  const types = new Map(net.nodes.map(({ slot, type }) => [slot, type]));
  const spheres = new Map();
  const addNode = (slot, position) => {
    const key = [slot, ...position.map((v) => v.toFixed(2))].join();
    if (!spheres.has(key)) {
      const look = painted(used.get(slot) ?? typeColor(types.get(slot) ?? 0));
      spheres.set(key, parts.sphere(scale(position, factor), 0.14 * EDGE_LENGTH, look, { kind: "node", slot }));
    }
    return spheres.get(key);
  };
  const steel = parts.look([0.66, 0.665, 0.67], { kind: METAL, roughness: 0.34 });
  for (const { slot, positions, nodes } of drawn) {
    if (!nodes) {
      addNode(slot, positions[0]);
      continue;
    }
    const look = used.has(slot) ? painted(used.get(slot)) : steel;
    const [i, j] = nodes.map((node, k) => addNode(node, positions[k]));
    parts.bond(i, j, 0.035 * EDGE_LENGTH, { looks: [look, look], source: { kind: "edge", slot } });
  }
  // Layers come with a cell that is much higher than they are.
  const cell = net.cell.map((v) => scale(v, factor));
  const isFlat = net.periodicity === 2;
  const heights = net.nodes.map(({ position }) => position[2] * factor);
  const base = isFlat && heights.length ? [0, 0, heights.reduce((a, b) => a + b) / heights.length] : [0, 0, 0];
  if (net.nodes.length) parts.cell(cell, 0.045, { base, isFlat });
  return new Scene(parts, { cell, kind: "net", factor, nNodes: net.nodes.length, nEdges: net.edges.length });
}

export function blockScene({ atoms, bonds, open_bonds: openBonds = [] }, { style = "ball", material = "model" } = {}) {
  const parts = new Parts();
  if (style === "polyhedra") addPolyhedra(parts, atoms, bonds);
  addMolecule(parts, atoms, bonds, {
    style: style === "polyhedra" ? "stick" : style,
    material,
    sourceOf: (index) => ({ kind: "atom", index, element: atoms[index][0], position: atoms[index].slice(1) }),
    bondSourceOf: (k) => ({ kind: "bond", atoms: bonds[k], image: [0, 0, 0] }),
  });
  // The bonds with which a rod or a sheet goes on.
  const look = parts.look([0.5, 0.5, 0.5], { roughness: 0.5 });
  for (const [start, end] of openBonds) {
    const direction = unit(subtract(end, start));
    const length = distance(start, end);
    for (let from = 0.3; from < length; from += 0.35) {
      const to = Math.min(length, from + 0.2);
      parts.cylinder(add(start, scale(direction, from)), add(start, scale(direction, to)), 0.075, [look, look]);
    }
  }
  return new Scene(parts, { kind: "block", atoms, bonds });
}

// `pores` is what `findPores` in pores.js returns, once it is known.
export function structureScene(crystal, { style = "ball", material = "model", pores = null, hasSurface, hasSphere, hasCell = true } = {}) {
  const parts = new Parts();
  const { atoms, bonds, origins, bondOrigins } = crystal;
  if (style === "polyhedra") addPolyhedra(parts, atoms, bonds);
  addMolecule(parts, atoms, bonds, {
    style: style === "polyhedra" ? "stick" : style,
    material,
    sourceOf: (i) => ({
      kind: "atom", index: origins[i].index, element: atoms[i][0], slot: origins[i].slot, position: atoms[i].slice(1),
    }),
    bondSourceOf: (k) => ({ kind: "bond", ...bondOrigins[k] }),
  });
  const size = Math.cbrt(crystal.cell.reduce((product, v) => product * norm(v), 1));
  const cutLook = parts.look(paint(toLinear(hexToRgb(CUT_COLOR))), { roughness: 0.42, coat: 0.35 });
  if (hasCell) parts.cell(crystal.cell, Math.min(0.14, 0.03 + 0.0016 * size));
  if (pores) addPores(parts, pores, { cell: crystal.cell, repeats: crystal.repeats, hasSurface, hasSphere });
  return new Scene(parts, { cell: crystal.cell, kind: "structure", atoms, bonds, cutLook });
}
