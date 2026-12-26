// Checks of the 3D view by numbers: known scenes in small pictures, and both
// ways of drawing against each other. Results go to the Python test.

import { packPrimitives } from "/static/render/bvh.js";
import { Camera } from "/static/render/camera.js";
import { readCif } from "/static/render/cif.js";
import { Finish } from "/static/render/finish.js";
import { takeFilm } from "/static/render/film.js";
import { FlightCamera } from "/static/render/flight.js";
import { Gpu } from "/static/render/gl.js";
import { findHydrogenBonds } from "/static/render/hydrogen.js";
import { cross, distance, dot, hexToRgb, norm, principalAxes, quasiRandom, rotate, toCartesian, toLinear, turnAbout } from "/static/render/math.js";
import { makeGlb } from "/static/render/model.js";
import { PathTracer } from "/static/render/path.js";
import { takePicture } from "/static/render/picture.js";
import { drawCrystal, drawNet } from "/static/render/pieces.js";
import { findPassage, findPores, spaceOf } from "/static/render/pores.js";
import { Raster } from "/static/render/raster.js";
import { angleAt, torsion } from "/static/render/ruler.js";
import { Parts, Scene, blockScene, netScene, typeColor } from "/static/render/scene.js";
import { makeFurnace, makeStudio } from "/static/render/studio.js";
import { Viewer } from "/static/viewer.js";

const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

function near(actual, expected, tolerance, what) {
  if (!(Math.abs(actual - expected) <= tolerance)) throw new Error(`${what}: ${actual}, expected ${expected} ± ${tolerance}`);
}
function equal(actual, expected, what) {
  if (actual !== expected) throw new Error(`${what}: ${actual}, expected ${expected}`);
}
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;

// ------------------------------------------------------------------ pictures

const canvas = document.createElement("canvas");
const gpu = new Gpu(canvas);
const raster = new Raster(gpu, { isSmall: true });
const tracer = new PathTracer(gpu, { tile: 32, budget: 1e9 });

// Light as [red, green, blue, share that is covered] for each pixel, from the
// lowest row up.
function readLight({ framebuffer, width, height }) {
  const { gl } = gpu;
  const data = new Float32Array(4 * width * height);
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, data);
  return { data, width, height, at: (x, y) => data.subarray(4 * (y * width + x), 4 * (y * width + x) + 4) };
}

function setUp(scene, studio, { size = [48, 48], ...place } = {}) {
  const camera = Object.assign(new Camera(), { aspect: size[0] / size[1] });
  if (!place.distance) camera.jump(camera.fit(scene, { turn: camera.turn }));
  Object.assign(camera, place);
  raster.setStudio(studio);
  raster.setScene(scene);
  raster.setTree(packPrimitives(scene.solids()));
  raster.lastView = null;
  raster.nFrames = 0;
  return { camera, scene, studio, size, view: (shift) => camera.view(scene, { hasTable: studio.hasTable, shift }) };
}

function draw({ size: [width, height], view }, frames = 32) {
  raster.resize(width, height);
  while (!raster.probe(8));
  for (let i = 0; i < frames; i += 1) {
    const [x, y] = quasiRandom(i);
    raster.render(view([(2 * x - 1) / width, (2 * y - 1) / height]), { isStill: i > 0, share: 1 / (i + 1) });
  }
  return readLight(raster.screens.history[0]);
}

function trace({ size: [width, height], view }, samples = 64) {
  const camera = view();
  raster.resize(width, height);
  raster.render(camera); // learns where the light comes from
  tracer.begin({
    ...raster.lightUniforms(camera), uEye: camera.eye, uRight: camera.right, uUp: camera.up, uBack: camera.back,
    uTan: camera.tan, uShift: [0, 0], uParallel: false, uAperture: 0, uFocus: 1,
  }, { width, height, samples, noise: 0 });
  while (!tracer.isDone) {
    tracer.step();
    gpu.gl.finish();
    gpu.timer.running = [];
  }
  tracer.develop({ isPlain: true });
  return readLight(tracer.smoothed[2]);
}

// ------------------------------------------------------------------- scenes

const LOOKS = {
  plastic: { roughness: 0.42, coat: 0.35, coatRoughness: 0.13 },
  matte: { roughness: 0.85, index: 1.4 },
  metal: { kind: 1, roughness: 0.24 },
  "rough metal": { kind: 1, roughness: 0.8 },
  glass: { kind: 2, roughness: 0, index: 1.5 },
};

function spheres(...list) {
  const parts = new Parts();
  for (const { center = [0, 0, 0], radius = 1, color = [0.5, 0.5, 0.5], ...finish } of list) {
    parts.sphere(center, radius, parts.look(color, finish), {});
  }
  return new Scene(parts);
}

const MOLECULE = {
  atoms: [["Cu", 0, 0, 0], ["O", 1.9, 0, 0.3], ["O", -1.9, 0, 0.3], ["C", 2.7, 1, 0.2], ["N", 0, 2, 0], ["H", 3.7, 0.9, 0.2]],
  bonds: [[0, 1], [0, 2], [1, 3], [0, 4], [3, 5]],
};

// A line of atoms A-B-B-A along x and y in a cell of 6 Å, and a layer of the
// same far above it that is joined to nothing.
const CIF = `data_test
_cell_length_a 6
_cell_length_b 6
_cell_length_c 20
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
A0 Zn 0.0 0.0 0.0
C1 C 0.35 0.0 0.0
C2 C 0.65 0.0 0.0
C3 C 0.0 0.35 0.0
C4 C 0.0 0.65 0.0
loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_geom_bond_distance
_geom_bond_site_symmetry_2
_ccdc_geom_bond_type
A0 C1 2.1 . S
C1 C2 1.8 . S
C2 A0 2.1 1_655 S
A0 C3 2.1 . S
C3 C4 1.8 . S
C4 A0 2.1 1_565 S
`;

// The number of atoms in every connected part.
function sizesOfParts({ atoms, bonds }) {
  const part = atoms.map((_, i) => i);
  const find = (i) => (part[i] === i ? i : find(part[i]));
  for (const [i, j] of bonds) part[find(i)] = find(j);
  const sizes = new Map();
  atoms.forEach((_, i) => sizes.set(find(i), (sizes.get(find(i)) ?? 0) + 1));
  return [...sizes.values()].sort((a, b) => b - a);
}

// Two carboxylic acids that hold each other, E_carboxylic_acid_pair without its
// connection points.
const PAIR = {
  atoms: [
    ["C", -1.905, -0.0103, 0], ["O", -1.3127, 1.0677, 0], ["O", -1.3105, -1.1664, 0], ["H", -0.3184, -1.0409, 0],
    ["C", 1.905, 0.0103, 0], ["O", 1.3127, -1.0677, 0], ["O", 1.3105, 1.1664, 0], ["H", 0.3184, 1.0409, 0],
  ],
  bonds: [[0, 1], [0, 2], [2, 3], [4, 5], [4, 6], [6, 7]],
};

// A layer of squares with one node in its tall cell.
const SQUARES = {
  cell: [[1, 0, 0], [0, 1, 0], [0, 0, 10]],
  periodicity: 2,
  nodes: [{ slot: 0, type: 0, position: [0, 0, 5] }],
  edges: [
    { slot: 1, ends: [{ slot: 0, position: [0, 0, 5] }, { slot: 0, position: [1, 0, 5] }] },
    { slot: 2, ends: [{ slot: 0, position: [0, 0, 5] }, { slot: 0, position: [0, 1, 5] }] },
  ],
};

// How different two colors look, 2.3 being just visible (CIELAB, 1976), to
// readers without one of the three kinds of cones (Machado et al., "A
// physiologically-based model for simulation of color vision deficiency", IEEE
// Trans. Vis. Comput. Graph. 2009, 15, 1291).
const EYES = {
  usual: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  protanopic: [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
  deuteranopic: [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.01182, 0.04294, 0.968881]],
  tritanopic: [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.3039]],
};
function lab(hex, eye) {
  const seen = EYES[eye].map((row) => Math.min(1, Math.max(0, dot(row, toLinear(hexToRgb(hex))))));
  const [x, y, z] = [[0.4339, 0.3762, 0.1899], [0.2126, 0.7152, 0.0722], [0.0178, 0.1095, 0.8727]]
    .map((row) => dot(row, seen)).map((v) => (v > 0.008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116));
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

// One atom of carbon in a cubic cell.
const LATTICE = 10;
const RADIUS = 1.7;
const cubic = () => {
  const cell = [[LATTICE, 0, 0], [0, LATTICE, 0], [0, 0, LATTICE]];
  return { ...spaceOf({ cell, atoms: [{ symbol: "C", fraction: [0.2, 0.3, 0.4] }] }), cell };
};
const roomAt = (place) => {
  const away = place.map((v, k) => { const f = v / LATTICE - [0.2, 0.3, 0.4][k]; return LATTICE * (f - Math.round(f)); });
  return norm(away) - RADIUS;
};

// The view as the page has it, as large as the pictures of the other checks. It
// takes seconds to start without a graphics processor, so the checks share it.
let shared = null;
function theViewer() {
  shared ??= addViewer();
  shared.viewer.choose({ style: "ball", quality: "fast" });
  return shared;
}
function addViewer() {
  const element = document.createElement("div");
  const tools = document.createElement("div");
  Object.assign(element.style, { width: "96px", height: "64px" });
  element.setPointerCapture = () => {}; // only real pointers can be captured
  document.querySelector("main").append(element, tools);
  const viewer = new Viewer(element, { tools });
  const rest = async (what) => {
    await new Promise((resolve, reject) => {
      viewer.onRest = resolve;
      setTimeout(() => reject(new Error(`${what}: the view does not come to rest`)), PATIENCE);
    });
    equal(viewer.request, null, `${what}: a frame is waiting`);
  };
  const click = (point) => {
    const [x, y] = viewer.camera.project(point);
    const { left, top, width, height } = element.getBoundingClientRect();
    const place = { clientX: left + (0.5 + 0.5 * x) * width, clientY: top + (0.5 - 0.5 * y) * height, pointerId: 1, bubbles: true };
    let hit = null;
    viewer.onPick = (found) => { hit = found; };
    element.dispatchEvent(new PointerEvent("pointerdown", place));
    element.dispatchEvent(new PointerEvent("pointerup", place));
    return hit;
  };
  return { element, tools, viewer, rest, click };
}

const CHECKS = {
  // In even light from everywhere, what absorbs nothing cannot be seen. This
  // finds energy that gets lost or comes from nowhere.
  async white_furnace_when_traced() {
    for (const [name, look] of Object.entries(LOOKS)) {
      const stage = setUp(spheres({ color: [1, 1, 1], ...look }), makeFurnace(), { size: [32, 32] });
      const { data } = trace(stage);
      const light = data.filter((_, i) => i % 4 < 3);
      near(mean(light), 1, 0.004, `${name}, mean`);
      near(Math.max(...light), 1, 0.12, `${name}, brightest pixel`);
      near(Math.min(...light), 1, 0.12, `${name}, darkest pixel`);
    }
  },

  async white_furnace_in_motion() {
    for (const [name, look] of Object.entries(LOOKS)) {
      const stage = setUp(spheres({ color: [1, 1, 1], ...look }), makeFurnace(), { size: [32, 32] });
      const { data } = draw(stage, 8);
      const light = data.filter((_, i) => i % 4 < 3);
      near(mean(light), 1, 0.01, `${name}, mean`);
      near(Math.max(...light), 1, 0.03, `${name}, brightest pixel`);
      near(Math.min(...light), 1, 0.1, `${name}, darkest pixel`); // occlusion is an estimate
    }
  },

  async both_ways_give_the_same_picture() {
    for (const name of ["bright", "dark"]) {
      const stage = setUp(blockScene(MOLECULE), makeStudio(name), { size: [64, 48] });
      const [a, b] = [draw(stage), trace(stage)];
      for (let channel = 0; channel < 3; channel += 1) {
        const [x, y] = [a, b].map(({ data }) => mean(data.filter((_, i) => i % 4 === channel)));
        near(x / y, 1, 0.08, `${name}, mean of channel ${channel} relative to the traced picture`);
      }
    }
  },

  async both_ways_give_the_same_outline() {
    const stage = setUp(blockScene(MOLECULE), makeStudio("transparent"), { size: [64, 48] });
    const [a, b] = [draw(stage), trace(stage)];
    const differences = [...a.data].flatMap((v, i) => (i % 4 === 3 ? [Math.abs(v - b.data[i])] : []));
    near(mean(differences), 0, 0.02, "mean difference");
    near(Math.max(...differences), 0, 0.3, "largest difference");
  },

  async sphere_appears_where_and_as_large_as_it_should() {
    const center = [0.7, -0.4, 0.5];
    const scene = spheres({ center, radius: 0.8 });
    const size = [90, 60];
    const stage = setUp(scene, makeStudio("transparent"), { size, target: [0, 0, 0], distance: 9, turn: turnAbout([1, 2, 3], 1) });
    const [x, y, depth] = stage.camera.project(center);
    for (const picture of [draw(stage), trace(stage, 16)]) {
      let [sum, sumX, sumY] = [0, 0, 0];
      for (let j = 0; j < size[1]; j += 1) {
        for (let i = 0; i < size[0]; i += 1) {
          const cover = picture.at(i, j)[3];
          sum += cover;
          sumX += cover * (i + 0.5);
          sumY += cover * (j + 0.5);
        }
      }
      near((2 * sumX) / sum / size[0] - 1, x, 0.01, "place from left to right");
      near((2 * sumY) / sum / size[1] - 1, y, 0.01, "place from bottom to top");
      const away = distance(center, stage.view().eye);
      const pixels = size[1] / 2 / stage.camera.tan;
      // The outline is a circle seen from the side: an ellipse.
      const wide = 0.8 / Math.sqrt(away ** 2 - 0.64);
      const area = Math.PI * (wide * pixels) ** 2 * (away / depth) ** 3;
      near(sum / area, 1, 0.02, "area");
    }
  },

  async nearer_things_hide_others() {
    const red = { center: [0, 0, 1.2], radius: 0.5, color: [0.8, 0.02, 0.02] };
    const green = { center: [0, 0, -1.2], radius: 1, color: [0.02, 0.8, 0.02] };
    for (const [first, second] of [[red, green], [green, red]]) {
      const stage = setUp(spheres(first, second), makeStudio("bright"), { size: [33, 33] });
      for (const picture of [draw(stage, 4), trace(stage, 8)]) {
        const [r, g] = picture.at(16, 16);
        equal(r > 3 * g, true, "red in the middle");
        equal([...picture.data].some((_, i, all) => i % 4 === 0 && all[i + 1] > 3 * all[i]), true, "green around it");
      }
    }
  },

  // The main light comes from the left above the camera.
  async shadow_falls_away_from_the_light() {
    const stage = setUp(spheres({}), makeStudio("bright"), { size: [96, 48], distance: 12 });
    const { view: viewOf, camera } = stage;
    const table = viewOf().height;
    const pixelOf = (x, z) => {
      const [a, b] = camera.project([x, table, z]);
      return [Math.floor((0.5 + 0.5 * a) * 96), Math.floor((0.5 + 0.5 * b) * 48)];
    };
    for (const picture of [draw(stage), trace(stage)]) {
      const lit = picture.at(...pixelOf(-1.6, 0))[1];
      const dark = picture.at(...pixelOf(1.2, -0.6))[1];
      equal(dark < 0.75 * lit, true, `shadow ${dark} against ${lit}`);
    }
  },

  // Of two balls in a line with the main light, only the upper one is seen from
  // there. The lower one is close to the table and makes its shadow dark.
  async what_the_light_does_not_see_has_a_shadow_too() {
    const studio = makeStudio("bright");
    const { direction } = studio.lights[0];
    const foot = { center: [-3, -1, 0], radius: 0.2 }; // the table is at -1.2
    const scene = spheres({ radius: 0.5 }, { center: direction.map((v) => 3 * v), radius: 0.5 }, foot);
    const size = [96, 72];
    const stage = setUp(scene, studio, { size, distance: 14, elevation: 0.6 });
    const lightAt = (picture, x, z) => {
      const place = stage.camera.project([x, -1.2, z]);
      return picture.at(Math.floor((0.5 + 0.5 * place[0]) * size[0]), Math.floor((0.5 + 0.5 * place[1]) * size[1]))[1];
    };
    const below = direction.map((v) => (-1.2 * v) / direction[1]);
    const [moving, traced] = [draw(stage), trace(stage)].map((picture) => (
      lightAt(picture, below[0], below[2]) / lightAt(picture, 3, 1)));
    equal(traced < 0.45, true, `share of light in the traced shadow, ${traced}`);
    near(moving, traced, 0.1, "share of light in the shadow");
  },

  // Row by row, down through the reflection of a black ball. Most of the light
  // comes from the box at the back, from above the direction of the mirror.
  async table_mirrors_the_same_both_ways() {
    const ball = { radius: 0.26, color: [0, 0, 0], roughness: 1, index: 1 };
    const foot = { ...ball, center: [-3, -0.28, 0], radius: 0.1 }; // the table is at -0.38
    const size = [24, 160];
    const stage = setUp(spheres(ball, foot), makeStudio("dark"), { size, distance: 7.7, target: [0, 0, 0] });
    const rows = [draw(stage), trace(stage, 256)].map((picture) => (
      Array.from({ length: 60 }, (_, y) => mean([10, 11, 12, 13].map((x) => picture.at(x, y)[1])))));
    const [moving, traced] = rows;
    equal(Math.max(...traced) > 5 * Math.min(...traced), true, "the ball is seen on the table");
    near(mean(moving) / mean(traced), 1, 0.05, "mean relative to the traced picture");
    near(mean(moving.map((v, y) => Math.abs(v - traced[y]))) / mean(traced), 0, 0.07, "mean difference of a row");
  },

  // A ray through the middle plane of a ball of glass, against Snell's law and
  // Fresnel's formulas. The room is bright on one side only, so the light
  // tells where the ray went.
  async glass_bends_light_as_the_formulas_say() {
    const studio = makeFurnace();
    Object.assign(studio.room, { back: [1, 1, 1], front: [0, 0, 0] });
    Object.assign(studio.room, { top: [0, 0, 0], ground: [0, 0, 0] });
    const n = 1.5;
    const stage = setUp(spheres({ color: [1, 1, 1], ...LOOKS.glass }), studio, {
      size: [65, 65], distance: 60, elevation: 0,
    });
    stage.camera.tan = 1.1 / 60;
    const picture = trace(stage, 256);
    const smooth = (low, high, x) => { const t = Math.min(1, Math.max(0, (x - low) / (high - low))); return t * t * (3 - 2 * t); };
    // The wall as in studio.js, for a direction at an angle from straight on.
    const room = (z) => (1 - smooth(-0.75, 0.35, z)) * smooth(-0.12, 0.02, 0);
    for (const i of [32, 36, 41, 46, 51, 56]) {
      const b = ((i + 0.5) / 32.5 - 1) * 1.1; // distance from the middle
      const [outer, inner] = [Math.asin(b), Math.asin(b / n)];
      const rs = ((Math.cos(outer) - n * Math.cos(inner)) / (Math.cos(outer) + n * Math.cos(inner))) ** 2;
      const rp = ((n * Math.cos(outer) - Math.cos(inner)) / (n * Math.cos(outer) + Math.cos(inner))) ** 2;
      const f = (rs + rp) / 2;
      // Straight on is -z. Mirrored first, then out after k reflections inside.
      let light = f * room(Math.cos(2 * outer));
      for (let k = 0; k < 6; k += 1) {
        light += (1 - f) ** 2 * f ** k * room(-Math.cos(2 * (outer - inner) + k * (Math.PI - 2 * inner)));
      }
      near(picture.at(i, 32)[1], light, 0.03, `light at ${b.toFixed(2)} of the radius`);
    }
  },

  async pointer_finds_what_is_drawn() {
    const parts = new Parts();
    const look = parts.look([0.5, 0.5, 0.5]);
    const random = (() => { let x = 1; return () => { x = (x * 48271) % 2147483647; return x / 2147483647; }; })();
    const point = () => [0, 1, 2].map(() => 10 * random() - 5);
    for (let i = 0; i < 60; i += 1) parts.sphere(point(), 0.2 + 0.8 * random(), look, { i });
    for (let i = 0; i < 60; i += 1) parts.cylinder(point(), point(), 0.05 + 0.4 * random(), [look, look], { source: { i } });
    const scene = new Scene(parts);
    const size = [80, 80];
    const stage = setUp(scene, makeStudio("transparent"), { size, turn: turnAbout([3, 1, 2], 2) });
    raster.resize(...size);
    raster.render(stage.view([0, 0]));
    const { gl } = gpu;
    const drawn = new Uint32Array(4 * size[0] * size[1]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, raster.screens.ids.framebuffer);
    gl.readPixels(0, 0, ...size, gl.RGBA_INTEGER, gl.UNSIGNED_INT, drawn);
    let wrong = 0;
    let hits = 0;
    for (let j = 0; j < size[1]; j += 1) {
      for (let i = 0; i < size[0]; i += 1) {
        const { origin, direction } = stage.camera.ray((2 * i + 1) / size[0] - 1, (2 * j + 1) / size[1] - 1);
        const id = scene.pick(origin, direction)?.id ?? -1;
        hits += id >= 0;
        wrong += id !== drawn[4 * (j * size[0] + i)] - 1;
      }
    }
    equal(hits > 1000, true, "enough is drawn");
    near(wrong, 0, 3, "pixels that show something else"); // rounding at edges
  },

  async blocks_are_whole_and_hang_together() {
    const crystal = readCif(CIF);
    const owners = [0, 1, 1, 2, 2];
    const drawn = drawCrystal(crystal, { owners });
    // Two layers of four corners and four sides each.
    equal(sizesOfParts(drawn).join(), "12,12", "atoms in each part");
    equal([drawn.nParts, drawn.periodicity].join(), "2,2", "two layers");
    equal(drawn.bonds.length, 24, "bonds");
    equal(drawn.origins.every(({ index, slot }) => slot === owners[index]), true, "slots");
    for (const slot of [1, 2]) equal(drawn.origins.filter((origin) => origin.slot === slot).length, 8, `atoms of slot ${slot}`);
    equal(sizesOfParts(drawCrystal(crystal, { owners, repeats: [2, 2, 1] })).join(), "33,33", "atoms in four cells");
    // Without owners every atom and every bond is there, and both layers hang
    // together.
    const loose = drawCrystal(crystal);
    equal(new Set(loose.origins.map(({ index }) => index)).size, 5, "atoms of the file");
    equal(new Set(loose.bondOrigins.map(({ atoms, image }) => `${atoms} ${image}`)).size, 6, "bonds of the file");
    equal(sizesOfParts(loose).length, 2, "parts without owners");
  },

  // Bent linkers push the clusters of a primitive cubic framework aside, to and
  // fro, and all of its 27 corners still need one, no matter how large the cell is.
  async blocks_beside_a_face_are_on_it_if_the_net_says_so() {
    const cube = (size) => [0, 1, 2].map((k) => [0, 1, 2].map((i) => (i === k ? size : 0)));
    const corners = Array.from({ length: 8 }, (_, i) => [i & 1, (i >> 1) & 1, i >> 2]);
    const count = (one, isWanted, options) => drawCrystal(one, options).origins.filter(({ index }) => isWanted(index)).length;
    for (const [length, shift] of [[8, 0.3], [22, 0.5], [60, 1]]) {
      const crystal = { cell: cube(length), atoms: [], bonds: [] };
      for (const corner of corners) {
        const side = corner.reduce((a, b) => a + b) % 2 ? -1 : 1;
        crystal.atoms.push({ symbol: "Zn", fraction: corner.map((v) => v / 2 + (side * shift) / length) });
      }
      corners.forEach((corner, i) => [0, 1, 2].forEach((k) => {
        const linker = crystal.atoms.push({ symbol: "C", fraction: corner.map((v, j) => v / 2 + (j === k ? 0.25 : 0)) }) - 1;
        crystal.bonds.push([i, linker, [0, 0, 0]], [linker, i ^ (1 << k), [0, 1, 2].map((j) => (j === k ? corner[k] : 0))]);
      }));
      const owners = crystal.atoms.map((_, i) => i);
      equal(count(crystal, (i) => i < 8, { owners }), 27, `clusters of 2 x 2 x 2 cells, ${length} angstrom long`);
    }
    // Rows of two blocks along x, side by side. Both are drawn on both sides of
    // the cell along y and z. Along x the net puts them half a cell apart, so only
    // the first one is on the face, however close the second one is.
    const row = (size, away) => ({
      cell: cube(size),
      atoms: [0, away / size].map((x) => ({ symbol: "C", fraction: [x, 0, 0] })),
      bonds: [[0, 1, [0, 0, 0]], [1, 0, [1, 0, 0]], [0, 0, [0, 1, 0]], [0, 0, [0, 0, 1]], [1, 1, [0, 1, 0]], [1, 1, [0, 0, 1]]],
    });
    for (const [size, away] of [[60, 0.5], [60, 1.7], [6, 0.3], [6, 0.75]]) {
      const drawn = (index) => count(row(size, away), (i) => i === index, { owners: [0, 1] });
      equal(drawn(0), 8, `the block on the face of a cell of ${size} angstrom`);
      equal(drawn(1), 4, `the block ${away} angstrom beside it`);
    }
    equal(count(row(60, 0.5), (i) => i === 1), 4, "an atom beside the face");
    equal(count(row(60, 0.01), (i) => i === 1), 8, "an atom that rounding moved away from it");
  },

  async layers_are_framed_without_their_tall_cell() {
    const drawn = drawNet(SQUARES);
    equal(drawn.filter(({ nodes }) => !nodes).length, 16, "nodes");
    const { viewer } = theViewer();
    viewer.showNet(SQUARES);
    // The camera looks down by 13 degrees, and the layer leans by 32 more.
    near(rotate(viewer.camera.turn, [0, 0, 1])[2], Math.sin((32 * Math.PI) / 180), 1e-6, "a layer leans toward the camera");
    equal(drawn.filter(({ nodes }) => nodes).length, 24, "edges");
    const { radius, factor } = netScene(SQUARES);
    equal(radius < 3 * factor, true, "size without the cell");
  },

  async what_is_taken_out_of_a_net_leaves_a_trace() {
    const { viewer, rest, click } = theViewer();
    viewer.showNet(SQUARES);
    viewer.camera.jump(viewer.camera.fit(viewer.scene, { turn: [0, 0, 0, 1] }));
    const partsOf = (slot) => viewer.scene.sources.flatMap((source, i) => (
      source?.slot === slot ? [{ radius: viewer.scene.primitives[12 * i + 3], look: viewer.scene.primitives[12 * i + 7] }] : []
    ));
    const whole = [0, 1, 2].map(partsOf);
    viewer.markSlots({ missing: new Set([0, 1]), used: new Map([[1, "#ff0000"], [2, "#ff0000"]]) });
    const [nodes, gone, kept] = [0, 1, 2].map(partsOf);
    equal(nodes.length, whole[0].length, "nodes that are missing");
    equal(nodes[0].radius < 0.5 * whole[0][0].radius, true, "they are small");
    equal(gone.length > 4 * whole[1].length, true, "a missing edge is dashed");
    equal(gone[0].radius < whole[1][0].radius, true, "and thinner");
    equal(kept.length, whole[2].length, "an edge that stays");
    equal(gone[0].look === kept[0].look, false, "what is missing has no block and so no color of one");
    await rest("net with gaps");
    // In the middle of an edge there may be a gap, so the click is beside one.
    const { scene } = viewer;
    const at = scene.sources.findIndex((source) => source?.kind === "edge" && source.slot === 1);
    const middle = [0, 1, 2].map((k) => (scene.primitives[12 * at + k] + scene.primitives[12 * at + 4 + k]) / 2);
    equal(click(middle)?.slot, 1, "a missing edge can be clicked");
    viewer.markSlots({});
    equal(partsOf(1).length, whole[1].length, "everything is there again");
  },

  async small_nets_fill_the_view() {
    // Five nets of squares, one above the other, in a cell as wide as one square.
    const heights = [0, 1, 2, 3, 4].map((k) => 5 * k);
    const net = {
      cell: [[1, 0, 0], [0, 1, 0], [0, 0, 25]],
      periodicity: 3,
      nodes: heights.map((z, slot) => ({ slot, type: 0, position: [0, 0, z] })),
      edges: heights.flatMap((z, k) => [[1, 0, z], [0, 1, z]].map((end, i) => (
        { slot: 5 + 2 * k + i, ends: [{ slot: k, position: [0, 0, z] }, { slot: k, position: end }] }
      ))),
    };
    for (const [what, scene] of Object.entries({ layer: netScene(SQUARES), nets: netScene(net), block: blockScene(MOLECULE) })) {
      for (const aspect of [0.7, 2.2]) {
        const camera = Object.assign(new Camera(), { aspect });
        camera.jump(camera.fit(scene));
        const reach = [0, 0];
        for (let i = 0; i < scene.count; i += 1) {
          for (const at of [12 * i, 12 * i + 4]) {
            camera.project(scene.primitives.subarray(at, at + 3)).slice(0, 2).forEach((v, k) => { reach[k] = Math.max(reach[k], Math.abs(v)); });
          }
        }
        near(Math.max(...reach), 0.86, 0.1, `share of the picture that is used, ${what} at ${aspect}`);
      }
    }
  },

  async nets_that_go_through_each_other_can_be_told_apart() {
    // Five diamond nets, of which the cell holds four nodes.
    const [a, c] = [Math.SQRT1_2, 0.2];
    const nodes = [[0, 0, 0], [a / 2, a / 2, 0.1]].flatMap((p) => [p, [p[0] + a / 2, p[1], p[2] + 0.05]])
      .map((position, slot) => ({ slot, type: 0, position }));
    const edges = [0, 2].flatMap((slot) => [[1, 0, 1], [-1, 0, 1], [0, 1, -1], [0, -1, -1]].map(([x, y, z]) => {
      const { position } = nodes[slot];
      const end = [position[0] + (x * a) / 2, position[1] + (y * a) / 2, position[2] + z / 4];
      const node = nodes.find((other) => [a, a, c].every((side, k) => {
        const f = (end[k] - other.position[k]) / side;
        return Math.abs(f - Math.round(f)) < 1e-6;
      }));
      return { ends: [{ slot, position }, { slot: node.slot, position: end }] };
    })).map((edge, i) => ({ slot: 4 + i, ...edge }));
    const net = { cell: [[a, 0, 0], [0, a, 0], [0, 0, c]], periodicity: 3, nodes, edges };
    const drawn = drawNet(net);
    const counts = [0, 1, 2, 3, 4].map((part) => drawn.filter((one) => !one.nodes && one.part === part).length);
    equal(new Set(drawn.map(({ part }) => part)).size, 5, "nets");
    equal(Math.min(...counts) >= 8 && counts.reduce((x, y) => x + y) < 250, true, `nodes of each net: ${counts}`);
    const scene = netScene(net, { copies: "part" });
    equal(scene.nParts, 5, "nets of the scene");
    const looks = new Set(scene.sources.flatMap((source, i) => (source?.kind === "node" ? [scene.primitives[12 * i + 7]] : [])));
    equal(looks.size, 5, "colors");
    equal(netScene(SQUARES).nParts, 1, "nets of one layer");
  },

  async hydrogen_bonds_are_found() {
    const cell = [[20, 0, 0], [0, 20, 0], [0, 0, 20]];
    const place = ({ atoms }, [x, y, z] = [0, 0, 0]) => atoms.map(([symbol, ...p]) => (
      { symbol, fraction: [p[0] + x, p[1] + y, p[2] + z].map((v) => v / 20 - Math.floor(v / 20)) }
    ));
    const withImages = PAIR.bonds.map(([i, j]) => [i, j, [0, 0, 0]]);
    const find = (atoms, bonds = withImages) => findHydrogenBonds({ cell, atoms, bonds });
    equal(find(place(PAIR, [10, 10, 10])).join("; "), "3,5,0,0,0; 7,1,0,0,0", "bonds of the pair");
    // The same pair on the face of the cell: the bonds go to the next cell.
    const folded = place(PAIR, [0, 10, 10]);
    const images = PAIR.bonds.map(([i, j]) => [i, j, [0, 1, 2].map((k) => Math.round(
      folded[i].fraction[k] + (PAIR.atoms[j][1 + k] - PAIR.atoms[i][1 + k]) / 20 - folded[j].fraction[k],
    ))]);
    equal(find(folded, images).join("; "), "3,5,1,0,0; 7,1,-1,0,0", "across a face of the cell");
    // Hydrogen of carbon makes none, nor does one that is far away or at an angle.
    const change = (index, atom) => ({ atoms: PAIR.atoms.map((old, i) => (i === index ? atom : old)) });
    equal(find(place(change(2, ["C", -1.3105, -1.1664, 0]), [10, 10, 10])).length, 1, "with hydrogen of carbon");
    equal(find(place(change(5, ["O", 2.1, -1.0677, 0]), [10, 10, 10])).length, 1, "with a distance of 2.4 Å");
    equal(find(place(change(5, ["O", 0.2, -2.5, 0]), [10, 10, 10])).length, 1, "with an angle of 110°");
    // Many at once, against a search without any tricks.
    const random = (() => { let x = 7; return () => { x = (x * 48271) % 2147483647; return x / 2147483647; }; })();
    const small = [[9, 0, 0], [2, 7, 0], [-1, 3, 8]];
    const atoms = Array.from({ length: 60 }, (_, i) => ({ symbol: i % 3 ? "O" : "H", fraction: [random(), random(), random()] }));
    const bonds = atoms.flatMap((_, i) => (i % 3 ? [] : [[i + 1, i, [0, 0, 0]]]));
    const slow = [];
    const steps = [-2, -1, 0, 1, 2];
    const at = (f, image) => toCartesian(f.map((v, k) => v + image[k]), small);
    for (const [donor, h] of bonds) {
      const [p, d] = [h, donor].map((i) => at(atoms[i].fraction, [0, 0, 0]));
      for (let j = 0; j < 60; j += 1) {
        if (atoms[j].symbol !== "O") continue;
        for (const x of steps) for (const y of steps) for (const z of steps) {
          const q = at(atoms[j].fraction, [x, y, z]);
          const angle = angleAt(d, p, q);
          if (distance(p, q) > 1.2 && distance(p, q) < 2.2 && angle > 140) slow.push([h, j, x, y, z].join());
        }
      }
    }
    equal(slow.length > 5, true, "enough of them");
    equal(findHydrogenBonds({ cell: small, atoms, bonds }).map(String).sort().join("; "), slow.sort().join("; "), "random atoms");
  },

  async hydrogen_bonds_hold_blocks_together() {
    const scene = blockScene(PAIR);
    equal(scene.nHydrogenBonds, 2, "in a block");
    equal(scene.nCylinders > PAIR.bonds.length + 4, true, "they are dashed");
    equal(blockScene(MOLECULE).nHydrogenBonds, 0, "in a block without any");
    // Both halves are one linker, which the cell cuts between them.
    const atoms = PAIR.atoms.map(([symbol, x, y]) => ({ symbol, fraction: [(x / 10 + 1) % 1, (y / 10 + 1) % 1, 0.5] }));
    const bonds = PAIR.bonds.map(([i, j]) => {
      const shift = [0, 1].map((k) => Math.round(atoms[i].fraction[k] + (PAIR.atoms[j][1 + k] - PAIR.atoms[i][1 + k]) / 10 - atoms[j].fraction[k]));
      return [i, j, [...shift, 0]];
    });
    const crystal = { cell: [[10, 0, 0], [0, 10, 0], [0, 0, 10]], atoms, bonds };
    const drawn = drawCrystal(crystal, { owners: PAIR.atoms.map(() => 0) });
    equal(drawn.hydrogenBonds.length, drawn.atoms.length / 4, "every pair is whole");
    for (const [h, o] of drawn.hydrogenBonds) near(distance(drawn.atoms[h].slice(1), drawn.atoms[o].slice(1)), 1.631, 0.002, "length");
    // A molecule that holds its own copy in the next cell stays in one piece.
    const chain = {
      cell: [[4.6, 0, 0], [0, 10, 0], [0, 0, 10]],
      atoms: [["C", 0, 0], ["O", 0, 1.2], ["O", 1.3, -0.6], ["H", 2.9, 0.9]].map(([symbol, x, y]) => ({ symbol, fraction: [x / 4.6, y / 10, 0] })),
      bonds: [[0, 1], [0, 2], [2, 3]].map(([i, j]) => [i, j, [0, 0, 0]]),
    };
    equal(findHydrogenBonds(chain).join(), "3,1,1,0,0", "bond to the next cell");
    const row = drawCrystal(chain, { owners: [0, 0, 0, 0], repeats: [2, 1, 1] });
    equal(sizesOfParts(row).every((size) => size === 4), true, `whole molecules: ${sizesOfParts(row)}`);
  },

  async copies_have_colors_that_stay_apart() {
    const { viewer } = theViewer();
    viewer.showStructure({ cif: CIF, owners: [0, 1, 1, 2, 2] });
    const looks = () => new Map(viewer.scene.sources.flatMap((source, i) => (
      source?.kind === "atom" ? [[source.index, viewer.scene.looks[viewer.scene.primitives[12 * i + 7]].slice(0, 3).join()]] : []
    )));
    const before = looks();
    viewer.colorBy([0, 1, 1, 0, 1]);
    const colors = looks();
    equal(colors.get(1), colors.get(2), "atoms of one copy");
    equal(new Set([0, 1].map((i) => colors.get(i))).size, 2, "atoms of two copies");
    viewer.choose({ style: "stick" });
    equal(looks().get(1), colors.get(1), "in another style");
    viewer.choose({ style: "ball" });
    viewer.colorBy(null);
    equal([...looks()].join(";"), [...before].join(";"), "the usual colors again");
    viewer.showNet(SQUARES);
    viewer.colorBy([0, 0, 1]);
    const lookOf = (slot) => viewer.scene.primitives[12 * viewer.scene.sources.findIndex((source) => source?.slot === slot) + 7] % 1024;
    equal([1, 2].map((slot) => lookOf(slot) === lookOf(0)).join(), "true,false", "slots of a net with the color of the node");
    let nColors = 1;
    while (typeColor(nColors) !== typeColor(0)) nColors += 1;
    equal(nColors >= 8, true, "enough colors for the usual nets");
    for (const eye of Object.keys(EYES)) {
      for (let i = 0; i < nColors; i += 1) {
        for (let j = 0; j < i; j += 1) {
          const apart = distance(lab(typeColor(i), eye), lab(typeColor(j), eye));
          if (apart < 15) throw new Error(`Colors ${j} and ${i} are only ${apart.toFixed(1)} apart to ${eye} eyes`);
        }
      }
    }
  },

  async view_rests_when_it_is_finished_and_survives_a_lost_context() {
    const { viewer, rest, click } = theViewer();
    viewer.showBlock(MOLECULE);
    await rest("block");
    equal(viewer.canvas.getAttribute("aria-label"), "Building block with the atoms 1 C, 1 Cu, 1 H, 1 N, 2 O.", "description");
    const hit = click([0, 0, 0]);
    equal(`${hit?.kind} ${hit?.element} ${hit?.index}`, "atom Cu 0", "what was clicked");
    const lost = viewer.gpu.gl.getExtension("WEBGL_lose_context");
    lost.loseContext();
    await sleep(100);
    lost.restoreContext();
    await rest("after the loss of the context");
  },

  // WebKit takes the graphics processor from a view that did nothing wrong, and
  // never gives it back.
  async view_gets_a_new_canvas_when_the_old_one_is_lost_for_good() {
    const { element, tools, viewer, rest } = theViewer();
    viewer.showBlock(MOLECULE);
    await rest("block");
    const { canvas } = viewer;
    viewer.gpu.gl.getExtension("WEBGL_lose_context").loseContext();
    await sleep(100);
    equal(tools.querySelector(".view-note").textContent, viewer.message(), "the note");
    equal(/took the graphics processor/.test(viewer.message()), true, "the message says it");
    await rest("without the old canvas");
    equal([...element.querySelectorAll("canvas")].includes(viewer.canvas), true, "the canvas in the page");
    equal(viewer.canvas === canvas, false, "the old canvas");
    equal(viewer.canvas.getAttribute("aria-label"), canvas.getAttribute("aria-label"), "description");
    equal(`${viewer.canvas.width} ${viewer.canvas.height}`, `${canvas.width} ${canvas.height}`, "size");
    equal(viewer.message(), "", "message");
  },

  async view_without_path_tracing_says_so_and_still_draws() {
    const { viewer, rest } = theViewer();
    const { link } = PathTracer.prototype;
    PathTracer.prototype.link = () => { throw new Error("This program is too long."); };
    viewer.path = undefined;
    try {
      viewer.choose({ quality: "auto" });
      viewer.showBlock(MOLECULE);
      await rest("without path tracing");
      equal(/cannot trace rays/.test(viewer.message()), true, `"${viewer.message()}" says it`);
      const picture = await viewer.picture({ width: 32, height: 32 });
      equal(picture.type, "image/png", "a picture");
    } finally {
      PathTracer.prototype.link = link;
      viewer.path = undefined;
    }
  },

  async view_that_cannot_draw_says_so() {
    const { viewer } = theViewer();
    viewer.showBlock(MOLECULE);
    const { raster } = viewer;
    raster.render = () => { throw new Error("No such format."); };
    let message = "";
    try {
      viewer.drawNow(1);
    } catch (error) {
      ({ message } = error);
    }
    delete raster.render;
    equal(message, "No such format.", "the error for the console");
    equal(viewer.message(), "The browser cannot draw the 3D view. No such format.", "the message");
    viewer.trouble = "";
  },

  // Without a clock in the graphics processor, all there is to see is when the
  // browser says that it is done, and that comes late.
  async work_is_measured_without_the_delay_of_the_browser() {
    const { constructor: Timer } = gpu.timer;
    const done = new Map(); // when each fence is passed
    let [now, free] = [0, 0];
    const fake = {
      getExtension: () => null,
      fenceSync: () => { const fence = {}; done.set(fence, Math.max(now, free) + 6); return fence; },
      flush: () => {},
      deleteSync: () => {},
      clientWaitSync: (fence) => (done.get(fence) <= now ? 1 : fake.TIMEOUT_EXPIRED),
      TIMEOUT_EXPIRED: 2, WAIT_FAILED: 3,
    };
    const { now: clock } = performance;
    performance.now = () => now;
    try {
      const timer = new Timer(fake);
      const times = [];
      for (const work of [2, 2, 9, 0]) {
        timer.measure(() => { free = Math.max(now, free) + work; }, (time) => times.push(time));
        for (let i = 0; i < 40; i += 1) {
          now += 0.5;
          timer.poll();
        }
      }
      timer.stop();
      near(times[0], 2, 0.01, "short work");
      near(times[2], 9, 0.01, "long work");
      equal(times[3] > 0, true, "work always takes some time");
    } finally {
      performance.now = clock;
    }
  },

  // A level that depends on the pixels beside this one is not known in a loop, and
  // compilers for Direct3D unroll the loop for it. All textures have one level.
  async shaders_name_the_level_of_every_texture() {
    for (const name of ["common", "finish", "path", "raster"]) {
      const shader = await (await fetch(`/static/render/glsl-${name}.js`)).text();
      equal(shader.match(/\btexture\(.*/)?.[0] ?? "", "", `glsl-${name}.js`);
    }
  },

  async wheel_and_trackpad_change_the_distance() {
    const { element, viewer, rest } = theViewer();
    viewer.showBlock(MOLECULE);
    await rest("block");
    const wheel = (options) => {
      const { distance } = viewer.camera;
      element.dispatchEvent(new WheelEvent("wheel", { cancelable: true, ...options }));
      const factor = distance / (viewer.camera.goal?.distance ?? viewer.camera.distance);
      viewer.camera.jump({ distance });
      return factor;
    };
    near(wheel({ deltaY: -100 }), Math.exp(0.22), 1e-6, "pixels");
    near(wheel({ deltaY: -3, deltaMode: 1 }), Math.exp(0.198), 1e-6, "lines");
    near(wheel({ deltaY: -1, deltaMode: 2 }), Math.exp(0.528), 1e-6, "pages");
    // Two fingers on a trackpad, as Safari on a Mac tells it.
    const { distance } = viewer.camera;
    const steps = [["gesturestart", 1], ["gesturechange", 1.5], ["gesturechange", 2], ["gestureend", 2], ["gesturestart", 1], ["gesturechange", 0.5]];
    for (const [type, scale] of steps) {
      const event = Object.assign(new Event(type, { cancelable: true }), { scale, rotation: 0 });
      element.dispatchEvent(event);
      if (type !== "gestureend") equal(event.defaultPrevented, true, `${type}: the page stays as it is`);
      if (scale === 2) near(viewer.camera.distance, distance / 2, 1e-6, "twice as near");
    }
    near(viewer.camera.distance, distance, 1e-6, "and back again");
    await rest("after all of it");
  },

  async picture_is_as_sharp_as_the_screen_when_the_page_is_enlarged() {
    const { viewer, rest } = theViewer();
    viewer.showBlock(MOLECULE);
    await rest("block");
    const { width } = viewer.canvas;
    const usual = Object.getOwnPropertyDescriptor(window, "devicePixelRatio");
    Object.defineProperty(window, "devicePixelRatio", { value: 2 * window.devicePixelRatio, configurable: true });
    window.dispatchEvent(new Event("resize"));
    const larger = viewer.canvas.width;
    Object.defineProperty(window, "devicePixelRatio", usual);
    window.dispatchEvent(new Event("resize"));
    equal(larger, 2 * width, "pixels");
    equal(viewer.canvas.width, width, "pixels as before");
    await rest("block again");
  },

  async structures_show_enough_cells() {
    const { viewer } = theViewer();
    const owners = [0, 1, 1, 2, 2];
    equal(viewer.showStructure({ cif: CIF, owners }).join(), "2,2,2", "layers that were built");
    equal(viewer.showStructure({ cif: CIF, owners, repeats: [2, 1, 3] }).join(), "2,1,3", "what was asked for");
    equal(viewer.showStructure({ cif: CIF }).join(), "1,1,1", "a crystal, as it is in its file");
    equal(viewer.showStructure({ cif: CIF, owners: [] }).join(), "1,1,1", "some atoms belong to no slot");
    equal(viewer.scene.sources.every((source) => (source?.slot ?? null) === null), true, "so none tells one");
  },

  async bonds_of_a_crystal_can_be_clicked_and_marked() {
    const { viewer, rest, click } = theViewer();
    // One layer, seen from above, so that nothing hides anything.
    viewer.showStructure({ cif: CIF.replace(/ 0\.0$/gm, " 0.3") });
    viewer.camera.jump(viewer.camera.fit(viewer.scene, { turn: [0, 0, 0, 1] }));
    await rest("crystal");
    const { scene } = viewer;
    const places = scene.sources.flatMap((source, i) => {
      if (source.kind !== "bond") return [];
      const at = scene.primitives.subarray(12 * i, 12 * i + 8);
      return [{ atoms: source.atoms, middle: [0, 1, 2].map((k) => (at[k] + at[k + 4]) / 2) }];
    });
    const found = places.map(({ middle }) => click(middle));
    equal(found.every((hit) => hit?.kind === "bond"), true, "bonds are found");
    equal(found.map((hit) => hit.atoms.join("-")).join(), places.map(({ atoms }) => atoms.join("-")).join(), "their atoms");
    const before = scene.primitives.slice();
    const changed = () => new Set([...scene.primitives].flatMap((v, i) => (v === before[i] ? [] : [scene.sources[Math.floor(i / 12)].atoms.join("-")])));
    viewer.markBonds([[2, 1], [0, 3]]);
    equal([...changed()].sort().join(), "0-3,1-2", "marked bonds");
    viewer.choose({ style: "stick" });
    equal(viewer.scene.ownLooks.size > 0, true, "marks stay in another style");
    viewer.choose({ style: "ball" });
    viewer.markBonds([]);
    equal(viewer.scene.primitives.join(), before.join(), "no marks");
    viewer.clear();
    equal(viewer.kind, null, "nothing is left");
    equal(click([0, 0, 0]), null, "nothing to click");
    viewer.showBlock(MOLECULE);
    await rest("after it was empty");
  },

  // Around both atoms and the bond of one block, and smooth: no pixel is as
  // blue as the line next to one that has nothing of it.
  async line_around_a_block_is_drawn_once() {
    const { viewer, rest } = theViewer();
    viewer.showStructure({ cif: CIF, owners: [0, 1, 1, 2, 2], repeats: [1, 1, 1] });
    await rest("structure");
    const bonds = viewer.scene.sources.filter((source) => source?.kind === "bond");
    equal(new Set(bonds.map(({ atoms, slot }) => `${atoms}:${slot}`)).has("1,2:1"), true, "a bond belongs to its block");
    equal(bonds.some(({ atoms, slot }) => atoms.includes(0) && slot !== null), false, "one between blocks does not");
    const look = () => {
      const { gl } = viewer.gpu;
      const { width, height } = viewer.canvas;
      const target = viewer.gpu.target({ width, height, formats: ["RGBA8"] });
      viewer.finish.develop(target, viewer.moving, { exposure: viewer.studio.exposure, marks: viewer.scene.hasMarks ? { ...viewer.marksOnPicture(), color: [0, 0, 1] } : null });
      const pixels = new Uint8Array(4 * width * height);
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      viewer.gpu.release(target);
      return pixels;
    };
    const plain = look();
    viewer.markSlots({ selected: [1] });
    const marked = look();
    const bluer = (a, b) => Array.from({ length: a.length / 4 }, (_, i) => a[4 * i + 2] - a[4 * i] - b[4 * i + 2] + b[4 * i]);
    const blue = bluer(marked, plain);
    const [strong, weak] = [blue.filter((v) => v > 160).length, blue.filter((v) => v > 20 && v < 160).length];
    // Its sides are one pixel wide on every screen, and it is wider if there are more of them.
    equal(strong > 60 && weak > (0.15 / window.devicePixelRatio) * strong, true, `pixels of the line: ${strong} full, ${weak} at its sides`);
    // Each frame takes its samples at other places in the pixels. The line stays
    // where it is, or it would tremble.
    const { width } = viewer.raster.screens;
    const [left, right] = [-0.9, 0.9].map((shift) => {
      const { hasTable } = viewer.studio;
      viewer.raster.render(viewer.camera.view(viewer.scene, { hasTable, shift: [shift / width, 0] }), { isStill: false, share: 1, trust: 1 });
      const line = bluer(look(), plain).map((v) => Math.max(0, v));
      const total = line.reduce((a, b) => a + b);
      return line.reduce((sum, v, i) => sum + v * (i % viewer.canvas.width), 0) / total;
    });
    near(right - left, 0, 0.4, "way of the line in pixels");
    viewer.markSlots({});
    equal(look().join(), plain.join(), "no line is left");
  },

  // Wide enough to be found in a large crystal, on a screen with any number of pixels.
  async line_around_a_block_is_three_pixels_wide() {
    const { viewer, rest } = theViewer();
    viewer.showBlock({ atoms: [["Zr", 0, 0, 0]], bonds: [] });
    await rest("one ball");
    viewer.markSlots({ selected: [undefined] });
    const { width, height } = viewer.canvas;
    const target = viewer.gpu.target({ width, height, formats: ["RGBA8"] });
    const rowOf = (marks) => {
      const { gl } = viewer.gpu;
      viewer.finish.develop(target, viewer.moving, { exposure: viewer.studio.exposure, marks });
      const pixels = new Uint8Array(4 * width);
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
      gl.readPixels(0, height / 2, width, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      return pixels;
    };
    // In green, which nothing else here has, from the left and the right side of the ball.
    const plain = rowOf(null);
    const row = rowOf({ ...viewer.marksOnPicture(), color: [0, 1, 0] });
    let covered = 0;
    for (let i = 0; i < row.length; i += 4) covered += (plain[i] - row[i]) / Math.max(1, plain[i]);
    viewer.gpu.release(target);
    viewer.markSlots({});
    near((covered / 2) * (viewer.element.clientWidth / width), 3, 0.4, "width in pixels of the page");
  },

  async blocks_away_from_the_origin_are_framed() {
    const away = [40, -25, 60];
    const moved = { ...MOLECULE, atoms: MOLECULE.atoms.map(([symbol, ...p]) => [symbol, ...p.map((v, k) => v + away[k])]) };
    const [a, b] = [MOLECULE, moved].map((block) => blockScene(block));
    near(b.radius, a.radius, 1e-4, "size");
    near(distance(b.center, a.center.map((v, k) => v + away[k])), 0, 1e-4, "place");
  },

  async flat_blocks_show_their_broad_side() {
    const { viewer } = theViewer();
    for (const turn of [turnAbout([1, 0, 0], 0), turnAbout([1, 2, 3], 1), turnAbout([1, 0, 0], Math.PI / 2)]) {
      const atoms = PAIR.atoms.map(([symbol, ...p]) => [symbol, ...rotate(turn, p)]);
      const { axes, spreads } = principalAxes(atoms.map(([, ...p]) => p));
      near(spreads[2], 0, 1e-6, "thickness of a flat block");
      near(Math.abs(dot(axes[2], rotate(turn, [0, 0, 1]))), 1, 1e-9, "direction across it");
      viewer.showBlock({ ...PAIR, atoms });
      const [long, across] = [axes[0], axes[2]].map((axis) => rotate(viewer.camera.turn, axis));
      near(Math.abs(across[2]), Math.cos(Math.PI / 10), 1e-3, "it faces the camera");
      near(long[1], 0, 1e-3, "its long side lies level");
    }
  },

  // Between the atoms of a simple cubic lattice the largest sphere sits in the
  // middle of eight atoms, and the window has four around it.
  async pores_of_a_simple_lattice_are_known() {
    const { points, normals, sphere } = findPores(cubic());
    near(sphere.radius, (Math.sqrt(3) / 2) * LATTICE - RADIUS, 0.01, "radius of the largest sphere");
    [0.7, 0.8, 0.9].forEach((v, k) => near(sphere.center[k], v, 0.01, "its middle"));
    equal(points.length > 3000 && points.length % 9 === 0, true, "triangles");
    let [far, bent] = [0, 1];
    for (let i = 0; i < points.length; i += 3) {
      const p = points.subarray(i, i + 3);
      far = Math.max(far, Math.abs(roomAt([...p]) - 1.4));
      const out = [0, 1, 2].map((k) => { const f = p[k] / LATTICE - [0.2, 0.3, 0.4][k]; return f - Math.round(f); });
      bent = Math.min(bent, Math.abs(out.reduce((sum, v, k) => sum + v * normals[i + k], 0)) / norm(out));
    }
    near(far, 0, 0.05, "distance of the surface from where the probe touches");
    near(bent, 1, 0.02, "direction of the surface");
    // Larger atoms close the windows first, and then fill everything.
    equal(findPores({ ...cubic(), radii: [6] }).isOpen, false, "whether closed pores are open");
    equal(findPores({ ...cubic(), radii: [8] }).points.length, 0, "surface of a dense crystal");
  },

  async flight_keeps_away_from_the_atoms_and_never_ends() {
    const space = cubic();
    const passage = findPassage({ ...space, center: [0.7, 0.8, 0.9] });
    near(passage.narrowest, Math.SQRT1_2 * LATTICE - RADIUS, 0.05, "radius of the window");
    near(norm(passage.shift), LATTICE, 1e-6, "way to the next pore");
    const camera = new FlightCamera(passage, { cell: space.cell, repeats: [3, 3, 3], isReduced: false });
    const eyeOf = () => camera.view({ center: [0, 0, 0], radius: 50, cell: space.cell }, { hasTable: false }).eye;
    let before = eyeOf();
    let nJumps = 0;
    for (let i = 0; i < 400; i += 1) {
      equal(camera.advance(0.05), true, "it flies on");
      const eye = eyeOf();
      equal(roomAt(eye) > passage.narrowest - 0.3, true, "room around the camera");
      equal(eye.every((v) => v >= LATTICE - 1e-3 && v <= 2 * LATTICE + 1e-3), true, "in the cell in the middle");
      // Coming in on the other side is a step of one cell.
      const jump = camera.jumped ?? [0, 0, 0];
      nJumps += norm(jump) > 0;
      near(distance(eye, before.map((v, k) => v + jump[k])), 0, 0.5, "step");
      before = eye;
    }
    equal(nJumps > 5, true, "it goes round");
  },

  async distances_and_angles_are_right() {
    near(angleAt([1, 0, 0], [0, 0, 0], [0, 2, 0]), 90, 1e-9, "right angle");
    near(angleAt([1, 0, 0], [0, 0, 0], [-1, Math.sqrt(3), 0]), 120, 1e-9, "angle of a hexagon");
    // Looking along z with x upright, y points to the right. So this turns the
    // last atom clockwise, which counts as positive (IUPAC Gold Book).
    const last = (angle) => [Math.cos((angle * Math.PI) / 180), Math.sin((angle * Math.PI) / 180), 1];
    for (const angle of [60, -60, 111.5, 180]) {
      near(Math.abs(torsion([1, 0, 0], [0, 0, 0], [0, 0, 1], last(angle)) - angle) % 360, 0, 1e-6, `torsion ${angle}`);
    }
  },

  // Large pictures are drawn in strips, which must not be seen.
  async saved_pictures_have_the_right_size_and_no_seams() {
    const [width, height] = [40, 90];
    const read = async (blob) => {
      const image = await createImageBitmap(blob);
      const context = Object.assign(document.createElement("canvas"), { width: image.width, height: image.height }).getContext("2d");
      context.drawImage(image, 0, 0);
      return context.getImageData(0, 0, image.width, image.height);
    };
    const finish = new Finish(gpu);
    const pictures = {};
    for (const [name, look, strip] of [["whole", "transparent", 1e6], ["strips", "transparent", width * (128 + 20)], ["bright", "bright", 1e6]]) {
      const stage = setUp(blockScene(MOLECULE), makeStudio(look), { size: [width, height] });
      raster.resize(width, height);
      raster.render(stage.view());
      const lens = { focus: 1, aperture: 0 };
      const shares = [];
      const blob = await takePicture({ ...stage, gpu, raster, path: tracer, finish, lens }, {
        width, height, strip, samples: 24, noise: 0, report: (share) => shares.push(share),
      });
      equal(blob.type, "image/png", "kind of file");
      pictures[name] = await read(blob);
      equal(`${pictures[name].width} ${pictures[name].height}`, `${width} ${height}`, "size");
      equal(shares.every((share, i) => share >= (shares[i - 1] ?? 0)) && shares.at(-1) === 1, true, "what is reported");
    }
    const alpha = ({ data }) => [...data].filter((_, i) => i % 4 === 3);
    const [whole, strips, bright] = [pictures.whole, pictures.strips, pictures.bright].map(alpha);
    equal(bright.every((v) => v === 255), true, "a picture with a background covers everything");
    equal(whole[0] === 0 && Math.max(...whole) === 255, true, "a picture without background shows the model alone");
    near(mean(whole.map((v, i) => Math.abs(v - strips[i]))), 0, 3, "difference of the outlines");
    near(Math.max(...whole.map((v, i) => Math.abs(v - strips[i]))), 0, 90, "largest difference of the outlines");
  },

  // Plays the film again and compares it with what was drawn.
  async films_can_be_played_and_show_the_frames() {
    const [width, height, nFrames] = [160, 96, 5];
    Object.assign(canvas, { width, height });
    const stage = setUp(spheres({ color: [0.8, 0.05, 0.05] }), makeStudio("bright"), { size: [width, height] });
    const finish = new Finish(gpu);
    const context = Object.assign(document.createElement("canvas"), { width, height }).getContext("2d", { willReadFrequently: true });
    const read = (source) => {
      context.drawImage(source, 0, 0);
      return [[80, 48], [5, 5], [150, 90]].map(([x, y]) => [...context.getImageData(x, y, 1, 1).data]);
    };
    const drawn = [];
    const film = await takeFilm({ ...stage, gpu, raster, finish, lens: { focus: 1, aperture: 0 } }, {
      nFrames,
      place: (i) => { stage.camera.target = [i, 0, 0]; }, // the ball leaves the middle
      report: () => drawn.push(read(canvas)),
      signal: null,
    });
    const video = Object.assign(document.createElement("video"), { src: URL.createObjectURL(film), muted: true });
    const wait = (type) => new Promise((resolve, reject) => {
      video.addEventListener(type, resolve, { once: true });
      video.addEventListener("error", () => reject(new Error(video.error.message)), { once: true });
      setTimeout(() => reject(new Error(`the film does not come to "${type}"`)), PATIENCE);
    });
    await wait("loadeddata");
    equal(`${video.videoWidth} ${video.videoHeight}`, `${width} ${height}`, "size");
    near(video.duration, nFrames / 60, 1e-3, "duration");
    for (const i of [0, nFrames - 1]) {
      video.currentTime = (i + 0.5) / 60;
      await wait("seeked");
      // A busy browser may show the frame before for a moment longer.
      const isShown = () => read(video).every((color, k) => color.every((v, c) => Math.abs(v - drawn[i][k][c]) <= 16));
      const end = performance.now() + PATIENCE;
      while (!isShown() && performance.now() < end) await sleep(20);
      read(video).forEach((color, k) => color.forEach((v, c) => near(v, drawn[i][k][c], 16, `frame ${i}, place ${k}, channel ${c}`)));
    }
    equal(drawn[0][0][0] > drawn[0][0][1] + 50 && drawn[4][0][0] < drawn[4][0][1] + 20, true, "the ball leaves the middle");
  },

  async model_file_holds_the_same_shapes() {
    const scene = blockScene(MOLECULE);
    const glb = new DataView(await makeGlb(scene, [0, 0, 0, 1]).arrayBuffer());
    const word = (at) => glb.getUint32(at, true);
    equal([word(0), word(4), word(8)].join(), [0x46546c67, 2, glb.byteLength].join(), "head of the file");
    const size = word(12);
    const json = JSON.parse(new TextDecoder().decode(new Uint8Array(glb.buffer, 20, size)));
    const start = 28 + size;
    const listOf = (index, Type) => {
      const { bufferView, count, type } = json.accessors[index];
      return new Type(glb.buffer.slice(start + json.bufferViews[bufferView].byteOffset), 0, count * (type === "VEC3" ? 3 : 1));
    };
    // The volume inside of the triangles is positive if all fronts are outside.
    let volume = 0;
    const [low, high] = [[1e9, 1e9, 1e9], [-1e9, -1e9, -1e9]];
    for (const { attributes, indices } of json.meshes[0].primitives) {
      const [points, normals, corners] = [listOf(attributes.POSITION, Float32Array), listOf(attributes.NORMAL, Float32Array), listOf(indices, Uint32Array)];
      const at = (list, i) => [...list.subarray(3 * i, 3 * i + 3)];
      for (let i = 0; i < corners.length; i += 3) {
        const [a, b, c] = [0, 1, 2].map((k) => at(points, corners[i + k]));
        const front = cross(b.map((v, k) => v - a[k]), c.map((v, k) => v - a[k]));
        equal(dot(front, at(normals, corners[i])) > 0, true, "front of a triangle");
        volume += dot(a, front) / 6;
      }
      for (let i = 0; i < points.length; i += 1) {
        low[i % 3] = Math.min(low[i % 3], points[i]);
        high[i % 3] = Math.max(high[i % 3], points[i]);
      }
    }
    let expected = 0;
    for (let i = 0; i < scene.count; i += 1) {
      const [ax, ay, az, radius, bx, by, bz] = scene.primitives.subarray(12 * i, 12 * i + 7);
      // Bonds are open at both ends, and the ends would add one third.
      expected += i < scene.nSpheres
        ? (4 / 3) * Math.PI * radius ** 3
        : (2 / 3) * Math.PI * radius ** 2 * distance([ax, ay, az], [bx, by, bz]);
    }
    near(volume / (expected / 1e6), 1, 0.03, "volume");
    near(low[1], 0, 1e-6, "it stands on the ground");
    const wide = MOLECULE.atoms.map(([, x]) => x);
    equal(high[0] - low[0] > (Math.max(...wide) - Math.min(...wide)) / 100, true, "width in meters");
    near(high[0] + low[0], 0, 1e-6, "it is in the middle");
  },

  async tools_change_the_view_and_follow_it() {
    const { element, tools, viewer, rest, click } = theViewer();
    viewer.clear();
    const find = (kind, text) => [...tools.querySelectorAll(kind)].find((node) => node.textContent.trim().startsWith(text));
    const isShown = (node) => !node.closest("[hidden]");
    equal(find("button", "Save").disabled, true, "nothing to save yet");
    viewer.showStructure({ cif: CIF, owners: [0, 1, 1, 2, 2] });
    await rest("structure");
    const style = tools.querySelector('select[aria-label="Style"]');
    style.value = "polyhedra";
    style.dispatchEvent(new Event("change"));
    equal(viewer.choices.style, "polyhedra", "style");
    find("button", "Measure").click();
    const [zinc, carbon] = [0, 1].map((index) => viewer.scene.sources.find((source) => source?.kind === "atom" && source.index === index));
    equal(click(zinc.position) ?? click(carbon.position), null, "clicks measure instead");
    equal(/^Zn1–C2 \d+\.\d{3} Å$/.test(viewer.message()), true, viewer.message());
    element.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    equal(viewer.isMeasuring, false, "Escape ends measuring");
    equal(isShown(find("button", "Fly")), false, "the row is short");
    find("button", "Pores").click();
    equal(isShown(find("button", "Fly")), true, "what has to do with pores");
    find("button", "Look").click();
    equal([find("button", "Fly"), find("label", "Light")].map(isShown).join(), "false,true", "one group at a time");
    find("button", "Fly").click();
    for (let i = 0; i < 100 && !tools.querySelector(".view-bad") && !viewer.isFlying; i += 1) await sleep(50);
    equal(viewer.isFlying || Boolean(tools.querySelector(".view-bad")), true, "flies or says why not");
    viewer.fly(false);
    viewer.showBlock(MOLECULE);
    equal(isShown(find("button", "Pores")), false, "a block has no pores");
    equal(isShown(find("button", "Measure")), true, "measuring in a block");
  },
};

for (const [name, check] of Object.entries(CHECKS)) {
  let result = "ok";
  const started = performance.now();
  try {
    await check();
    const error = gpu.gl.getError();
    if (error) result = `WebGL error ${error}`;
  } catch (error) {
    result = `${error.message}\n${error.stack}`; // not every browser has both in one
  }
  console.log(name, (performance.now() - started).toFixed(0), result);
  await fetch("/results", { method: "POST", body: JSON.stringify([name, result]) });
}
