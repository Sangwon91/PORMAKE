// Checks of the 3D view by numbers: known scenes in small pictures, and both
// ways of drawing against each other. Results go to the Python test.

import { packPrimitives } from "/static/render/bvh.js";
import { Camera } from "/static/render/camera.js";
import { readCif } from "/static/render/cif.js";
import { Finish } from "/static/render/finish.js";
import { takeFilm } from "/static/render/film.js";
import { FlightCamera } from "/static/render/flight.js";
import { Gpu } from "/static/render/gl.js";
import { cross, distance, dot, norm, quasiRandom, turnAbout } from "/static/render/math.js";
import { makeGlb } from "/static/render/model.js";
import { PathTracer } from "/static/render/path.js";
import { takePicture } from "/static/render/picture.js";
import { drawCrystal, drawNet } from "/static/render/pieces.js";
import { findPassage, findPores, spaceOf } from "/static/render/pores.js";
import { Raster } from "/static/render/raster.js";
import { angleAt, torsion } from "/static/render/ruler.js";
import { Parts, Scene, blockScene, netScene } from "/static/render/scene.js";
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
      setTimeout(() => reject(new Error(`${what}: the view does not come to rest`)), 20000);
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

  async layers_are_framed_without_their_tall_cell() {
    const net = {
      cell: [[1, 0, 0], [0, 1, 0], [0, 0, 10]],
      periodicity: 2,
      nodes: [{ slot: 0, type: 0, position: [0, 0, 5] }],
      edges: [
        { slot: 1, ends: [{ slot: 0, position: [0, 0, 5] }, { slot: 0, position: [1, 0, 5] }] },
        { slot: 2, ends: [{ slot: 0, position: [0, 0, 5] }, { slot: 0, position: [0, 1, 5] }] },
      ],
    };
    const drawn = drawNet(net);
    equal(drawn.filter(({ nodes }) => !nodes).length, 16, "nodes");
    equal(drawn.filter(({ nodes }) => nodes).length, 24, "edges");
    const { radius, factor } = netScene(net);
    equal(radius < 3 * factor, true, "size without the cell");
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

  async blocks_away_from_the_origin_are_framed() {
    const away = [40, -25, 60];
    const moved = { ...MOLECULE, atoms: MOLECULE.atoms.map(([symbol, ...p]) => [symbol, ...p.map((v, k) => v + away[k])]) };
    const [a, b] = [MOLECULE, moved].map((block) => blockScene(block));
    near(b.radius, a.radius, 1e-4, "size");
    near(distance(b.center, a.center.map((v, k) => v + away[k])), 0, 1e-4, "place");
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
      setTimeout(() => reject(new Error(`the film does not come to "${type}"`)), 10000);
    });
    await wait("loadeddata");
    equal(`${video.videoWidth} ${video.videoHeight}`, `${width} ${height}`, "size");
    near(video.duration, nFrames / 60, 1e-3, "duration");
    for (const i of [0, nFrames - 1]) {
      video.currentTime = (i + 0.5) / 60;
      await wait("seeked");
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
    const style = find("label", "Style").querySelector("select");
    style.value = "polyhedra";
    style.dispatchEvent(new Event("change"));
    equal(viewer.choices.style, "polyhedra", "style");
    find("button", "Measure").click();
    const [zinc, carbon] = [0, 1].map((index) => viewer.scene.sources.find((source) => source?.kind === "atom" && source.index === index));
    equal(click(zinc.position) ?? click(carbon.position), null, "clicks measure instead");
    equal(/^Zn1–C2 \d+\.\d{3} Å$/.test(viewer.message()), true, viewer.message());
    element.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    equal(viewer.isMeasuring, false, "Escape ends measuring");
    find("button", "Fly").click();
    for (let i = 0; i < 100 && !tools.querySelector(".view-bad") && !viewer.isFlying; i += 1) await sleep(50);
    equal(viewer.isFlying || Boolean(tools.querySelector(".view-bad")), true, "flies or says why not");
    viewer.fly(false);
    viewer.showBlock(MOLECULE);
    equal(isShown(find("button", "Fly")), false, "no flight through a block");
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
    result = error.stack;
  }
  console.log(name, (performance.now() - started).toFixed(0), result);
  await fetch("/results", { method: "POST", body: JSON.stringify([name, result]) });
}
