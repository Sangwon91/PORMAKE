// The contract of the 3D view with other pages: every name that viewer.js
// promises, and what it does. A check that has to change here means that pages
// of others have to change, too, so CHANGELOG.md must say it. Results go to the
// Python test.

import * as view from "/static/viewer.js";
import { packPrimitives } from "/static/render/bvh.js";
import { drawCrystal } from "/static/render/pieces.js";
import { readCif } from "/static/render/cif.js";
import { blockScene, structureScene } from "/static/render/scene.js";
import { OwnScene } from "/static/render/own.js";

const { Painter, STUDIOS, Viewer, cellPart, combineTurns, crystalParts, elementLook, moleculePart, turnAbout } = view;
// Some computers ask for little motion, as those of a test service do. Here the check says it.
let isMotionReduced = false;
const { matchMedia } = window;
window.matchMedia = (query) => (query.includes("prefers-reduced-motion") ? { matches: isMotionReduced } : matchMedia.call(window, query));
const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

function near(actual, expected, tolerance, what) {
  const [a, b] = [actual, expected].map((v) => (typeof v === "number" ? [v] : [...v]));
  const isNear = a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= tolerance);
  if (!isNear) throw new Error(`${what}: ${a}, expected ${b} ± ${tolerance}`);
}
function equal(actual, expected, what) {
  const [a, b] = [actual, expected].map((v) => (typeof v === "string" ? v : JSON.stringify(v)));
  if (a !== b) throw new Error(`${what}: ${a}, expected ${b}`);
}
function fails(act, pattern) {
  let message = "nothing went wrong";
  try {
    act();
  } catch (error) {
    ({ message } = error);
  }
  if (!pattern.test(message)) throw new Error(`"${message}" does not say ${pattern}`);
}

// ------------------------------------------------------------------- the view

function addViewer(options = {}) {
  const element = document.createElement("div");
  Object.assign(element.style, { width: "60px", height: "40px" });
  element.setPointerCapture = () => {}; // only real pointers can be captured
  document.querySelector("main").append(element);
  return { element, viewer: new Viewer(element, { quality: "fast", depthOfField: false, ...options }) };
}
// It takes seconds to start without a graphics processor, so the checks share it.
let shared = null;
function theViewer(choices = {}) {
  shared ??= addViewer();
  Object.assign(shared.viewer, { onPick: null, onRest: null, onFrame: null, onDraw: null });
  shared.viewer.choose({ quality: "fast", studio: "bright", ...choices });
  return shared.viewer;
}
// Large enough for places that are far away from everything for a pointer, too.
function enlarge(viewer) {
  Object.assign(viewer.element.style, { width: "240px", height: "160px" });
  viewer.drawNow(1);
  return () => {
    Object.assign(viewer.element.style, { width: "60px", height: "40px" });
    viewer.drawNow(1);
  };
}
const rest = (viewer, what) => new Promise((resolve, reject) => {
  const late = setTimeout(() => reject(new Error(`${what}: the view does not come to rest`)), PATIENCE);
  viewer.onRest = () => {
    clearTimeout(late);
    viewer.onRest = null;
    resolve();
  };
});
// A hand turns the model and lets go while it moves. Returns how the model is turned then.
async function swing({ element, camera }) {
  // On its own clock. When the computer is busy, the hand would hold still before it lets go.
  let now = performance.now();
  const send = (type, clientX) => {
    const event = new PointerEvent(type, { clientX, clientY: 0, pointerId: 1, buttons: 1, bubbles: true });
    Object.defineProperty(event, "timeStamp", { value: now });
    element.dispatchEvent(event);
  };
  send("pointerdown", 0);
  for (let i = 1; i <= 5; i += 1) {
    await sleep(5);
    now += 5;
    send("pointermove", 6 * i);
  }
  send("pointerup", 30);
  return camera.turn;
}
function placeOf(viewer, point) {
  const [x, y] = viewer.camera.project(point);
  const { left, top, width, height } = viewer.element.getBoundingClientRect();
  return [left + (0.5 + 0.5 * x) * width, top + (0.5 - 0.5 * y) * height];
}
const pickAt = (viewer, point) => viewer.pick(...placeOf(viewer, point));

// What is on the canvas, from the lowest row up.
function look(viewer, light = viewer.moving) {
  const { gpu, finish } = viewer;
  const { gl } = gpu;
  const { width, height } = viewer.canvas;
  const target = gpu.target({ width, height, formats: ["RGBA8"] });
  finish.develop(target, light, { exposure: viewer.studio.exposure });
  const pixels = new Uint8Array(4 * width * height);
  gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  gpu.release(target);
  return pixels;
}
const pixelsOf = (canvas) => canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
async function pixelsOfBlob(blob) {
  const image = await createImageBitmap(blob);
  const canvas = Object.assign(document.createElement("canvas"), { width: image.width, height: image.height });
  canvas.getContext("2d").drawImage(image, 0, 0);
  return pixelsOf(canvas);
}

// ------------------------------------------------------------------- scenes

const RED = { color: "#d02020" };
const BLUE = { color: "#2040d0" };
const STEEL = { color: [0.6, 0.6, 0.62], kind: "metal", roughness: 0.3 };
const PANE = { color: [0.4, 0.9, 0.6], kind: "pane" };
const FROM_FRONT = [0, 0, 0, 1];
// Two balls that a rod joins, and a third one with a pane that stands for itself.
const scene = () => [
  { name: "left", spheres: [{ center: [-3, 0, 0], radius: 1, look: RED }], cylinders: [{ between: [0, ["right", 0]], radius: 0.3 }] },
  { name: "right", slot: 7, spheres: [{ center: [3, 0, 0], radius: 1, look: BLUE, source: { kind: "atom", element: "O" } }] },
  {
    spheres: [{ center: [0, 4, 0], radius: 0.8, look: STEEL, source: null }],
    cylinders: [{ start: [0, 3, 0], end: [0, 5, 0], radius: 0.2, look: [RED, BLUE], source: { kind: "axis" } }],
    meshes: [{ points: [-1, 5.5, 0, 1, 5.5, 0, 0, 7, 0], normals: [0, 0, 1, 0, 0, 1, 0, 0, 1], triangles: [0, 1, 2], look: PANE }],
  },
];
const MOLECULE = {
  atoms: [["Cu", 0, 0, 0], ["O", 1.9, 0, 0.3], ["O", -1.9, 0, 0.3], ["C", 2.7, 1, 0.2], ["N", 0, 2, 0], ["H", 3.7, 0.9, 0.2], ["X", 0, -2, 0], ["N", 0, 0.2, 2]],
  bonds: [[0, 1], [0, 2], [1, 3], [0, 4], [3, 5], [0, 6], [0, 7]],
};
const CIF = `data_test
_cell_length_a 7.0
_cell_length_b 7.0
_cell_length_c 9.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Zn1 Zn 0.0 0.0 0.3
C1 C 0.3 0.0 0.3
C2 C 0.7 0.0 0.3
O1 O 0.0 0.3 0.3
O2 O 0.0 0.7 0.3
loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_geom_bond_distance
_geom_bond_site_symmetry_2
Zn1 C1 2.1 .
C1 C2 2.8 .
Zn1 C2 2.1 1_455
Zn1 O1 2.1 .
O1 O2 2.8 .
Zn1 O2 2.1 1_545
`;
// Every primitive with its place and the numbers of its looks, in a fixed order.
const contentOf = ({ primitives, looks, count, nSpheres, faces }) => [
  ...Array.from({ length: count }, (_, i) => {
    const at = [...primitives.subarray(12 * i, 12 * i + 12)];
    const pair = i < nSpheres ? [at[7]] : [at[7] % 1024, Math.floor(at[7] / 1024)];
    return [i < nSpheres, ...at.slice(0, 7), at[10], ...pair.map((k) => looks[k])].join();
  }),
  ...Array.from({ length: faces.length / 16 }, (_, i) => [...faces.subarray(16 * i, 16 * i + 12), looks[faces[16 * i + 12]]].join()),
].sort();

const CHECKS = {
  async names_stay_what_they_are() {
    equal(Object.keys(view).sort(), [
      "Painter", "STUDIOS", "Viewer", "cellPart", "combineTurns", "crystalParts", "elementLook", "moleculePart",
      "turnAbout", "typeColor",
    ], "what the file exports");
    const methods = [
      "allow", "allowed", "choose", "clear", "colorBy", "destroy", "drawNow", "film", "fit", "fly", "kind", "light", "look", "markBonds",
      "markSlots", "measure", "model", "move", "nHydrogenBonds", "nParts", "pick", "picture", "shareTable", "showBlock", "showNet",
      "showParts", "showStructure",
    ];
    const internal = ["constructor", "isFlying", "marksOnPicture", "message"]; // for the controls and the tests
    equal(Object.getOwnPropertyNames(Viewer.prototype).sort(), [...methods, ...internal].sort(), "Viewer");
    equal(Object.getOwnPropertyNames(Painter.prototype).sort(), ["constructor", "destroy", "paint"], "Painter");
    equal(Object.keys(STUDIOS), ["bright", "dark"], "studios");
    equal(Object.keys(theViewer().choices).sort(), [
      "depthOfField", "largestSphere", "material", "poreSurface", "quality", "studio", "style",
    ], "choices");
    const settable = ["onPick", "onRest", "onFrame", "onDraw", "onZoom"];
    equal(settable.filter((name) => theViewer()[name] === null), settable, "what a page can set");
    equal(theViewer().allowed, { turn: true, roll: true, pan: true, zoom: true, wheel: true, center: true }, "what hands can do");
  },

  async parts_are_found_where_they_are() {
    const viewer = theViewer();
    viewer.showParts(scene(), { turn: FROM_FRONT, description: "Three balls." });
    const shrink = enlarge(viewer);
    equal([viewer.kind, viewer.canvas.getAttribute("aria-label")], ["parts", "Three balls."], "what is shown");
    near(viewer.camera.turn, FROM_FRONT, 1e-12, "turn");
    equal(pickAt(viewer, [-3, 0, 0]), { kind: "sphere", part: "left", index: 0 }, "a ball");
    equal(pickAt(viewer, [3, 0, 0]), { kind: "atom", part: "right", index: 0, slot: 7, element: "O" }, "one with more to say");
    equal(pickAt(viewer, [0, 0, 0]), { kind: "cylinder", part: "left", index: 0 }, "the rod between two parts");
    equal(pickAt(viewer, [0, 4, 0]), { kind: "axis", part: 2, index: 0 }, "a ball without a source hides nothing");
    equal([pickAt(viewer, [-3, 5, 0]), viewer.pick(-5, -5)], [null, null], "nothing there, and outside of the view");
    let found = null;
    viewer.onPick = (source) => { found = source; };
    const [clientX, clientY] = placeOf(viewer, [3, 0, 0]);
    for (const type of ["pointerdown", "pointerup"]) {
      viewer.element.dispatchEvent(new PointerEvent(type, { clientX, clientY, pointerId: 1, bubbles: true }));
    }
    equal(found === pickAt(viewer, [3, 0, 0]), true, "a click reports the same");
    viewer.markSlots({ selected: [7] });
    equal(viewer.scene.sources.filter((_, i) => viewer.scene.primitives[12 * i + 11]).length, 1, "parts have slots");
    viewer.markSlots({});
    shrink();
  },

  async parts_move_one_by_one() {
    const viewer = theViewer();
    viewer.showParts(scene(), { turn: FROM_FRONT });
    const shrink = enlarge(viewer);
    const quarter = turnAbout([0, 0, 1], Math.PI / 2);
    // From (3, 0, 0) about the origin to (0, 3, 0), and 5 down.
    viewer.move([{ part: "right", turn: quarter, shift: [0, -5, 0] }]);
    viewer.fit();
    equal(pickAt(viewer, [0, -2, 0])?.part, "right", "turned and shifted");
    equal([pickAt(viewer, [3, 0, 0]), pickAt(viewer, [-3, 0, 0])?.part], [null, "left"], "gone there, and the other one stays");
    equal(pickAt(viewer, [-1.5, -1, 0]), { kind: "cylinder", part: "left", index: 0 }, "the rod follows both");
    // Always from the first place, and what is not said stays.
    viewer.move([{ part: "right", about: [3, 0, 0] }]);
    viewer.fit();
    equal(pickAt(viewer, [3, -5, 0])?.part, "right", "turned about itself");
    viewer.move([{ part: "right", spheres: [{ index: 0, center: [4, 0, 0], radius: 0.5 }] }]);
    viewer.fit();
    equal(pickAt(viewer, [3, -4, 0])?.part, "right", "a sphere moves within its part");
    viewer.move([{ part: 2, cylinders: [{ index: 0, start: [-9, 4, 0], end: [-7, 4, 0], radius: 0.4 }] }]);
    viewer.fit();
    equal(pickAt(viewer, [-8, 4, 0])?.kind, "axis", "a cylinder does, too");
    near(combineTurns(quarter, quarter), turnAbout([0, 0, 1], Math.PI), 1e-12, "two turns after each other");
    shrink();
  },

  async what_is_hidden_is_not_there() {
    const viewer = theViewer();
    viewer.showParts(scene(), { turn: FROM_FRONT });
    const shrink = enlarge(viewer);
    viewer.fit();
    const { distance } = viewer.camera;
    viewer.move([{ part: 2, spheres: [{ index: 0, radius: 0 }], cylinders: [{ index: 0, radius: 0 }], shift: [0, -4, -2] }]);
    viewer.move([{ part: "right", spheres: [{ index: 0, radius: 0 }] }]);
    equal([[3, 0, 0], [0, 0, 0]].map((point) => pickAt(viewer, point)), [null, null], "a ball, and the rod that ends there");
    viewer.fit();
    equal(viewer.camera.distance < 0.8 * distance, true, "the camera does not look at it");
    viewer.move([{ part: "right", spheres: [{ index: 0, radius: 1 }] }]);
    viewer.fit();
    equal([[3, 0, 0], [0, 0, 0]].map((point) => pickAt(viewer, point)?.part), ["right", "left"], "there again");
    shrink();
  },

  async a_page_places_the_model() {
    const viewer = theViewer();
    viewer.showParts(scene(), { turn: FROM_FRONT });
    const shrink = enlarge(viewer); // 240 by 160 pixels
    const spotOf = (point) => {
      const [x, y] = viewer.camera.project(point);
      return [1.5 * x, y]; // in halves of the height
    };
    const target = [3, 0, 0];
    viewer.look({ target, distance: 60, offset: [0.8, -0.3], elevation: 0.2 });
    for (const turn of [FROM_FRONT, turnAbout([0.6, 0.8, 0], 1), turnAbout([0, 0, 1], 2)]) {
      viewer.look({ turn });
      near(spotOf(target), [0.8, -0.3], 1e-9, "it stays at its place");
      equal(pickAt(viewer, target)?.part, "right", "and is found there");
    }
    viewer.look({ distance: 40 });
    near(spotOf(target), [0.8, -0.3], 1e-9, "also when it comes closer");
    viewer.look({ offset: [-0.5, 0.1] }, { isGliding: true });
    await rest(viewer, "a glide");
    near(spotOf(target), [-0.5, 0.1], 1e-3, "it glides to another place");
    // Around a place at the side is less room, and what is shown fills it.
    const corners = [[-5, 0, 4], [5, 1, -6], [0, 3, 6], [2, -3, 0]];
    viewer.showParts([{ spheres: corners.map((center) => ({ center, radius: 0.01, look: RED })) }], { turn: FROM_FRONT });
    for (const offset of [[0, 0], [0.9, 0], [-0.4, 0.5]]) {
      viewer.look({ offset, elevation: 0 });
      viewer.fit();
      const room = [1.5, 1].map((v, k) => v - Math.abs(offset[k]));
      const used = corners.flatMap((point) => spotOf(point).map((v, k) => Math.abs(v - offset[k]) / room[k]));
      near(Math.max(...used), 1 / 1.12, 0.01, `how much of the room around ${offset} is used`);
    }
    viewer.look({ offset: [0, 0] });
    shrink();
  },

  // A hand lets go while the page places the camera in every frame.
  async a_swing_goes_on_while_the_page_places_the_model() {
    const viewer = theViewer();
    viewer.showParts(scene(), { turn: FROM_FRONT });
    const turns = new Set(); // one for each frame in which the model still turned
    let nFrames = 0;
    viewer.onFrame = () => {
      nFrames += 1;
      turns.add(viewer.camera.turn.join());
      viewer.look({ target: [0, 1, 0], distance: 30 + (nFrames % 2), offset: [0.2, 0] });
    };
    await swing(viewer);
    turns.clear();
    for (let i = 0; i < 200 && turns.size < 4; i += 1) await sleep(20);
    viewer.onFrame = null;
    // A swing that was stopped at once leaves one. Slow computers draw few more.
    equal(turns.size > 1, true, `turned on in ${turns.size} of ${nFrames} frames`);
    await rest(viewer, "after a swing");
    // A turn that is given ends it.
    const again = await swing(viewer);
    viewer.look({ turn: again });
    await rest(viewer, "after a turn");
    near(viewer.camera.turn, again, 1e-9, "where the page stopped it");
    viewer.look({ offset: [0, 0] });
  },

  // Who asks for little motion sees only what a hand moves.
  async nothing_moves_by_itself_if_little_motion_is_asked_for() {
    const viewer = theViewer();
    const { camera, element } = viewer;
    const act = async () => {
      viewer.showParts(scene(), { turn: FROM_FRONT });
      viewer.look({ target: [2, 0, 0] }, { isGliding: true });
      const { target } = camera;
      element.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true, cancelable: true }));
      const isTurned = camera.turn.join() !== FROM_FRONT.join();
      await swing(viewer);
      return [target[0] === 2, isTurned, camera.spin.some((v) => v !== 0)];
    };
    isMotionReduced = true;
    try {
      equal(await act(), [true, true, false], "at the place at once, turned at once, no swing");
    } finally {
      isMotionReduced = false;
    }
    equal(await act(), [false, false, true], "a glide, a glide after a key, a swing");
    viewer.look({ turn: FROM_FRONT });
  },

  async a_page_keeps_what_the_view_does_not_take() {
    const viewer = theViewer();
    viewer.showParts(scene(), { turn: FROM_FRONT });
    viewer.look({ distance: 30 });
    const { element, canvas } = viewer;
    const placeNow = () => {
      const { turn, target, distance } = viewer.camera.goal ?? viewer.camera;
      return [...(turn ?? viewer.camera.turn), ...target, distance].map((v) => v.toFixed(6)).join();
    };
    // Whether the browser does nothing with it, and whether the model does something.
    const act = (event) => {
      const before = placeNow();
      element.dispatchEvent(event);
      return [event.defaultPrevented, placeNow() !== before];
    };
    const options = { bubbles: true, cancelable: true };
    const wheel = (clientX = 0) => act(new WheelEvent("wheel", { deltaY: -100, clientX, ...options }));
    const key = (name, shiftKey = false) => act(new KeyboardEvent("keydown", { key: name, shiftKey, ...options }));
    const menu = () => act(new MouseEvent("contextmenu", options));
    const drag = (more = {}) => {
      const send = (type, clientX) => act(new PointerEvent(type, { clientX, clientY: 0, pointerId: 1, buttons: 1, bubbles: true, ...more }));
      send("pointerdown", 0);
      const [, isMoved] = send("pointermove", 20);
      send("pointercancel", 20);
      return isMoved;
    };
    const pinch = () => {
      const send = (type, pointerId, clientX) => act(new PointerEvent(type, { clientX, clientY: 0, pointerId, buttons: 1, bubbles: true }));
      send("pointerdown", 1, 0);
      send("pointerdown", 2, 20);
      const [, isMoved] = send("pointermove", 2, 40);
      send("pointercancel", 1, 0);
      send("pointercancel", 2, 40);
      return isMoved;
    };
    const styleOf = () => getComputedStyle(canvas).touchAction;
    const [taken, left] = [[true, true], [false, false]];
    equal([wheel(), key("ArrowLeft"), key("+"), key("ArrowLeft", true)], [taken, taken, taken, taken], "at first the view takes everything");
    equal([menu()[0], drag(), pinch(), styleOf()], [true, true, true, "none"], "fingers and the menu, too");

    viewer.allow({ wheel: ({ clientX }) => clientX > 50 });
    equal([wheel(10), wheel(90)], [left, taken], "the wheel at two places");
    viewer.allow({ zoom: false });
    equal([wheel(90), key("+"), key("ArrowLeft")], [left, left, taken], "without coming closer");
    equal([pinch(), styleOf()], [true, "none"], "two fingers still shift");
    viewer.allow({ pan: false, roll: false });
    equal([pinch(), drag({ shiftKey: true }), menu()[0], key("ArrowLeft", true)], [false, false, false, left], "two fingers, Shift and the right button");
    equal([drag(), styleOf()], [true, "pinch-zoom"], "one finger turns");
    const center = () => act(new MouseEvent("dblclick", { ...options, clientX: placeOf(viewer, [3, 0, 0])[0], clientY: placeOf(viewer, [3, 0, 0])[1] }))[1];
    equal(center(), true, "a double click");
    viewer.allow({ turn: false, center: false });
    equal([drag(), center(), key("ArrowLeft"), key("0"), styleOf()], [false, false, left, left, "auto"], "nothing");

    viewer.allow({ turn: true, zoom: true, wheel: true });
    const factors = [];
    viewer.onZoom = (factor) => factors.push(factor);
    const { distance } = viewer.camera;
    equal([wheel(), key("-")], [[true, false], [true, false]], "the page is asked to come closer");
    pinch();
    equal([factors.length, factors[0] > 1, factors[1], factors[2]], [3, true, 1 / 1.2, 2], "by how much");
    await rest(viewer, "before the wheel");
    let nFrames = 0;
    viewer.onFrame = () => { nFrames += 1; };
    wheel();
    // Slow computers need more than 0.1 s for the next frame.
    for (const end = performance.now() + PATIENCE; !nFrames && performance.now() < end;) await sleep(20);
    equal(nFrames > 0, true, "frames come after the page was asked, so it can place the model there");
    Object.assign(viewer, { onZoom: null, onFrame: null });
    viewer.look({ turn: turnAbout([0, 1, 0], 1), target: [9, 0, 0] });
    key("0");
    equal(viewer.camera.goal.target, [9, 0, 0], "the key 0 moves only what hands can move");
    viewer.look({ distance });
    fails(() => viewer.allow({ scroll: false }), /^What is allowed has "scroll"/);
    fails(() => viewer.allow({ turn: "no" }), /^"turn" must be true or false/);
    viewer.allow({ pan: true, roll: true, center: true });
    equal([Object.values(viewer.allowed).every((v) => v === true), element.className], [true, ""], "everything again");
  },

  async light_leaves_the_camera_alone() {
    const viewer = theViewer();
    viewer.showParts(scene(), { turn: FROM_FRONT });
    const extent = () => {
      viewer.fit();
      const { near, far } = viewer.camera.view(viewer.scene);
      return [near, far, ...viewer.controls.limits, viewer.camera.distance, ...viewer.camera.target];
    };
    const before = extent(), center = [-3, 0, 0];
    viewer.light({ center, radius: 2 });
    center[0] = 3;
    near(extent(), before, 1e-6, "fit, clipping and zoom");
    equal(pickAt(viewer, center).part, "right", "outside the light");
    viewer.drawNow();
    fails(() => viewer.light([]), /sphere.*object/);
    fails(() => viewer.light({ centre: center, radius: 1 }), /centre/);
    fails(() => viewer.light({ center: [0, 0, NaN], radius: 1 }), /center.*x, y, z/);
    for (const radius of [0, -1, Infinity, "1", undefined]) fails(() => viewer.light({ center, radius }), /radius.*(positive|number)/);
    viewer.light({ center: [-3, 0, 0], radius: 2 });
    equal(viewer.request, null, "nothing changed");
    viewer.light({ center, radius: 2 });
    viewer.drawNow(1);
    const { center: snapped, right, up } = viewer.raster.shadowAxes[0];
    near(snapped, center, 8 / viewer.raster.shadowSize, "the main lamp follows at once");
    for (const axis of [right, up]) {
      const pixel = axis.reduce((v, a, i) => v + a * snapped[i], 0) * viewer.raster.shadowSize / 4;
      near(pixel, Math.round(pixel), 1e-6, "whole shadow texels");
    }
    viewer.showParts(scene());
    viewer.drawNow();
    viewer.light(null);
    equal(viewer.request, null, "a new scene lights everything");
  },

  async light_sharpens_the_shadow_on_the_table() {
    const studio = structuredClone(STUDIOS.bright);
    Object.assign(studio.boxes[0], { from: [-1, 1, 0.37], size: [0.035, 0.035], power: 1050 });
    const viewer = theViewer({ quality: "sharp", studio });
    const restore = enlarge(viewer);
    try {
      const rods = Array.from({ length: 8 }, (_, i) => ({
        cylinders: [{ start: [11 * i, 0, -1.5], end: [11 * i, 0, 1.5], radius: 0.6, look: RED }],
      }));
      viewer.showParts(rods, { turn: FROM_FRONT });
      const center = [0, 0, 0];
      viewer.look({ target: center, distance: 7, elevation: Math.PI / 2, offset: [0, 0] });
      // Across the long straight edge, average 40 rows to see past the noise.
      const edge = (radius) => {
        viewer.light(radius ? { center, radius } : null);
        viewer.drawNow();
        const { tableReach, cells, shadeSize } = viewer.raster;
        if (radius) near(tableReach * cells / (radius * shadeSize), 2, 1e-6, "two underside cells per pixel of table shade");
        const pixels = look(viewer);
        const { width, height } = viewer.canvas;
        const sample = (x, y) => pixels[4 * (Math.floor(y * height / 160) * width + Math.floor(x * width / 240)) + 1];
        return Array.from({ length: 54 }, (_, i) => Array.from({ length: 40 }, (_, j) => sample(150 + i, 60 + j)).reduce((a, b) => a + b) / 40);
      };
      const widthOf = (line) => {
        const at = (share) => line.findIndex((v) => v >= line[0] + share * (line.at(-1) - line[0]));
        return at(0.8) - at(0.35);
      };
      const whole = edge(null), local = edge(2.5), rim = edge(1.25);
      equal(local[0] < 150 && widthOf(local) < widthOf(whole), true, `shadow widths ${widthOf(local)}, ${widthOf(whole)}`);
      equal(rim[0] < 150 && rim[16] > 210 && rim.every((v, i) => !i || (v >= rim[i - 1] - 2 && v < rim[i - 1] + 18)), true, "smooth rim");
      near(edge(null), whole, 4, "the whole shadow again");
    } finally {
      restore();
    }
  },

  async light_ends_shadows_on_parts_in_both_pictures() {
    const viewer = theViewer({ quality: "auto" });
    const ball = { center: [0, 0, 0], radius: 1, look: { color: "#cccccc" } };
    const shade = { ...ball, center: [-0.99, 1.52, 1.88], radius: 0.85 };
    const light = async (radius, spheres) => {
      if (spheres) viewer.showParts([{ spheres }], { turn: FROM_FRONT });
      viewer.look({ target: ball.center, distance: 6, elevation: 0, offset: [0, 0] });
      if (radius) viewer.light({ center: shade.center, radius });
      await rest(viewer, "light");
      equal(Boolean(viewer.traced), true, "rays at rest");
      const { width, height } = viewer.canvas;
      return [viewer.moving, viewer.traced].map((picture) => look(viewer, picture)[4 * ((height >> 1) * width + (width >> 1)) + 1]);
    };
    const free = await light(null, [ball]), outside = await light(1.7, [ball, shade]), inside = await light(3);
    near(outside, free, 8, "outside as bright as without the other ball");
    equal(inside.every((v, i) => v < free[i] - 30), true, `shadows ${inside} against ${free}`);
    near(inside[0], inside[1], 20, "the same shadow at rest");
  },

  async two_views_have_one_table() {
    const viewer = theViewer();
    const { viewer: over, element } = addViewer();
    const place = { turn: FROM_FRONT, target: [0, 0, 0], distance: 40, elevation: 0.2 };
    const [ball, low] = [[0, 0, 0], [0, -4, 0]].map((center) => ({ spheres: [{ center, radius: 1, look: RED }] }));
    const heightOf = (one) => one.camera.view(one.scene).height;
    try {
      viewer.showParts([ball, { ...low, name: "low" }]);
      over.showParts([ball]);
      for (const one of [viewer, over]) one.look(place);
      near([heightOf(viewer), heightOf(over)], [-5, -1], 1e-6, "each has its own");
      for (const one of [viewer, over]) one.light({ center: [0, 0, 0], radius: 2 });
      over.shareTable(viewer);
      near(heightOf(over), -5, 1e-6, "the same one");
      await rest(over, "with the table of the other");
      let nPictures = 0;
      over.onDraw = () => { nPictures += 1; };
      viewer.move([{ part: "low", shift: [0, -2, 0] }]);
      await rest(over, "after the other moved");
      equal([Math.abs(heightOf(over) + 7) < 1e-6, nPictures > 0], [true, true], "it follows, and is drawn again");
      fails(() => over.shareTable(over), /^A table can be shared with another view/);
      over.shareTable(null);
      near(heightOf(over), -1, 1e-6, "its own again");
      viewer.shareTable(over);
      near(heightOf(viewer), -1, 1e-6, "the other way round");
    } finally {
      over.destroy();
      element.remove();
    }
    near(heightOf(viewer), -7, 1e-6, "and its own when the other is gone");
  },

  // Atoms are a few pixels wide in a large crystal, and fingers are wider.
  async a_pointer_reaches_what_is_close() {
    const viewer = theViewer();
    const ball = (name, center, radius) => ({ name, spheres: [{ center, radius, look: RED }] });
    viewer.showParts([ball("small", [0, 0, 0], 0.1), ball("front", [0.85, 0, 3], 0.1), ball("far", [-20, 0, 0], 1), ball("other", [20, 0, 0], 1)], { turn: FROM_FRONT });
    const shrink = enlarge(viewer);
    viewer.look({ target: [0, 0, 0], distance: 30, elevation: 0 });
    const [[x, y], [frontX]] = [[0, 0, 0], [0.85, 0, 3]].map((point) => placeOf(viewer, point));
    const partAt = (...place) => viewer.pick(...place)?.part ?? null;
    equal([partAt(x, y), partAt(x - 11, y), partAt(x, y + 11), partAt(x - 15, y)], ["small", "small", "small", null], "0, 11 and 15 pixels away");
    // Beside the small one, with the other one in front of it but further from the pointer.
    equal(frontX - x > 8 && frontX - x < 15, true, `${frontX - x} pixels between the two`);
    equal([partAt(x + 3, y), partAt(frontX, y)], ["small", "front"], "what is closer to the pointer comes first");
    shrink();
  },

  // With a clock of its own, so that this computer can be fast or slow.
  async pictures_in_motion_have_the_pixels_that_there_is_time_for() {
    const { requestAnimationFrame: request, devicePixelRatio: ratio } = window;
    let [waiting, now] = [null, performance.now()];
    window.requestAnimationFrame = (act) => { waiting = act; return 1; };
    window.devicePixelRatio = 2;
    const { element, viewer } = addViewer({ quality: "auto" });
    viewer.showParts(scene(), { turn: FROM_FRONT });
    // Turns the model, with so many milliseconds between frames, and returns how many
    // pixels there are for each one that an ordinary screen has.
    const turnFor = (seconds, interval) => {
      for (const end = now + 1000 * seconds; now < end;) {
        now += interval;
        viewer.look({ turn: turnAbout([0, 1, 0], now / 1000) });
        const act = waiting;
        waiting = null;
        act(now);
      }
      return viewer.raster.screens.width / element.clientWidth;
    };
    try {
      turnFor(0.01, 80); // the browser translates the programs
      equal(turnFor(0.5, 17), 2, "all pixels after a single late frame");
      near(turnFor(2, 33), 1, 0.02, "no fewer than an ordinary screen has");
      near(turnFor(4, 200), 0.8, 0.02, "fewer only where the picture would stand still");
      equal(turnFor(8, 17), 2, "all of them while it still turns");
    } finally {
      Object.assign(window, { requestAnimationFrame: request, devicePixelRatio: ratio });
      viewer.destroy();
      element.remove();
    }
  },

  // Frames before the last one make edges smooth, but too many of them blur the picture.
  async pictures_in_motion_are_sharp() {
    const viewer = theViewer({ quality: "auto" });
    viewer.showParts([moleculePart(MOLECULE)], { turn: FROM_FRONT });
    const shrink = enlarge(viewer);
    viewer.drawNow();
    for (let k = 1; k <= 12; k += 1) {
      viewer.scale = 1; // as on a computer that is fast enough
      viewer.look({ turn: turnAbout([0, 1, 0], 0.02 * k) });
      viewer.drawNow(1);
    }
    const { width } = viewer.canvas;
    const edgesOf = (pixels) => {
      let sum = 0;
      for (let i = 4 * width; i < pixels.length - 4; i += 4) {
        sum += (pixels[i] - pixels[i + 4]) ** 2 + (pixels[i] - pixels[i - 4 * width]) ** 2;
      }
      return Math.sqrt(sum);
    };
    const moving = edgesOf(look(viewer));
    viewer.drawNow();
    const share = moving / edgesOf(look(viewer));
    equal(share > 0.9, true, `edges are ${share} as strong as in the finished picture`);
    shrink();
  },

  async a_page_can_copy_every_new_picture() {
    const viewer = theViewer({ quality: "auto" });
    const copy = new OffscreenCanvas(60, 40).getContext("2d", { willReadFrequently: true });
    let [nFrames, nDrawn, nEmpty] = [0, 0, 0];
    viewer.onFrame = () => { nFrames += 1; };
    viewer.onDraw = () => {
      nDrawn += 1;
      copy.clearRect(0, 0, 60, 40);
      copy.drawImage(viewer.canvas, 0, 0);
      nEmpty += copy.getImageData(30, 20, 1, 1).data[3] === 0;
    };
    viewer.showParts(scene(), { turn: FROM_FRONT });
    await rest(viewer, "traced");
    equal([nDrawn > 24, nDrawn < nFrames, nEmpty], [true, true, 0], `${nDrawn} pictures in ${nFrames} frames, ${nEmpty} of them empty`);
    const [drawn, frames] = [nDrawn, nFrames];
    viewer.drawNow(1);
    equal([nDrawn, nFrames], [drawn, frames + 1], "a frame with nothing new");
    viewer.markSlots({ selected: [7] });
    await rest(viewer, "marked");
    equal(nDrawn, drawn + 1, "a line around something is a new picture");
    viewer.markSlots({});
    viewer.choose({ quality: "fast" });
    nDrawn = 0;
    viewer.drawNow(3);
    equal(nDrawn, 1, "only the last one of several at once is seen");
    viewer.drawNow();
    equal(nDrawn, 2, "the finished one");
    // The picture may be all that the page wanted.
    const { element, viewer: other } = addViewer();
    other.showParts(scene());
    other.onDraw = () => other.destroy();
    other.drawNow(3);
    equal([other.isDestroyed, element.children.length], [true, 0], "ended by the page");
    element.remove();
  },

  // Everything that a picture is made from, and the picture itself.
  async parts_at_rest_look_as_if_they_had_always_been_there() {
    const viewer = theViewer();
    const glass = { color: [0.7, 0.8, 0.9], kind: "glass" };
    const places = [
      { part: "left", shift: [0, 1, 2], spheres: [{ index: 0, look: BLUE }] },
      { part: "right", shift: [0, 0, -1], spheres: [{ index: 0, look: glass }] },
      { part: 2, turn: turnAbout([1, 2, 3], 1), about: [0, 4, 0], shift: [0, -1, 0] },
    ];
    viewer.showParts(scene(), { turn: FROM_FRONT });
    await rest(viewer, "before");
    for (let step = 1; step <= 5; step += 1) {
      viewer.move(places.map((one) => ({ ...one, shift: one.shift.map((v) => (v * step) / 5) })));
      await sleep(20);
    }
    await rest(viewer, "after");
    viewer.fit();
    const moved = viewer.scene;
    const picture = await pixelsOfBlob(await viewer.picture({ width: 60, height: 40, samples: 4 }));
    const fresh = scene().map((part, i) => {
      const { spheres, part: _, ...pose } = places[i];
      return { ...part, ...pose, spheres: part.spheres.map((one) => ({ ...one, ...(spheres && { look: spheres[0].look }) })) };
    });
    viewer.showParts(fresh, { turn: FROM_FRONT });
    equal(contentOf(moved), contentOf(viewer.scene), "primitives and faces");
    for (const key of ["center", "radius", "color"]) near(moved[key], viewer.scene[key], 1e-6, key);
    equal(moved.hasGlass, true, "it has glass now");
    const other = await pixelsOfBlob(await viewer.picture({ width: 60, height: 40, samples: 4 }));
    const worst = picture.reduce((most, v, i) => Math.max(most, Math.abs(v - other[i])), 0);
    equal(worst <= 1, true, `the pictures differ by ${worst}`);
  },

  async rays_never_meet_what_has_moved_away() {
    const viewer = theViewer({ quality: "auto" });
    viewer.showParts(scene(), { turn: FROM_FRONT });
    // The tree of before is still being made.
    viewer.move([{ part: "left", shift: [0, 2, 0] }]);
    await rest(viewer, "traced");
    const treeOfNow = () => [...packPrimitives(viewer.scene.solids()).nodes].join();
    const sent = [];
    const { setTree } = viewer.raster;
    viewer.raster.setTree = function spy(tree) {
      sent.push([...tree.nodes].join() === treeOfNow());
      return setTree.call(this, tree);
    };
    equal([Boolean(viewer.raster.tree), Boolean(viewer.traced)], [true, true], "path tracing ended");
    viewer.move([{ part: "left", shift: [0, -2, 0] }]);
    await new Promise((resolve) => { viewer.onFrame = resolve; });
    await sleep(0);
    equal([viewer.raster.tree, viewer.traced, viewer.path.isRunning], [null, null, false], "it ends when something moves");
    viewer.onFrame = null;
    await rest(viewer, "traced again");
    equal([Boolean(viewer.traced), sent.length > 0, sent.every(Boolean)], [true, true, true], "rays meet what is there now");
  },

  async frames_come_as_long_as_something_changes() {
    const viewer = theViewer();
    viewer.showParts(scene(), { turn: FROM_FRONT });
    let count = 0;
    viewer.onFrame = (seconds) => {
      count += 1;
      equal(seconds >= 0 && seconds <= 0.1, true, `seconds: ${seconds}`);
      if (count < 8) viewer.move([{ part: "left", shift: [0, count / 10, 0] }]);
      if (count === 8) viewer.look({ turn: turnAbout([0, 1, 0], 0.5), target: [0, 1, 0], distance: 40, elevation: 0.4 });
    };
    await rest(viewer, "after moving");
    equal(count > 8, true, "frames until the picture is finished");
    const { turn, target, distance, elevation } = viewer.camera;
    near([...turn, ...target, distance, elevation], [...turnAbout([0, 1, 0], 0.5), 0, 1, 0, 40, 0.4], 1e-9, "the camera");
    const before = count;
    viewer.look({ target: [0, 1, 0] });
    viewer.move([{ part: "left", shift: [0, 0.7, 0] }]);
    viewer.move([]);
    await sleep(150);
    equal([count, viewer.request], [before, null], "no frame without anything new");
    viewer.look({ distance: 30 }, { isGliding: true });
    await rest(viewer, "after gliding");
    near(viewer.camera.distance, 30, 1e-9, "where it glides");
    // Changes from here are not lost either.
    viewer.onRest = () => { viewer.onRest = null; viewer.move([{ part: "left", shift: [0, 0, 0] }]); };
    viewer.look({ distance: 31 });
    await sleep(0);
    const start = count;
    while (viewer.onRest) await sleep(20);
    await rest(viewer, "moved while it came to rest");
    equal(count > start, true, "it went on");
  },

  async several_frames_can_be_drawn_at_once() {
    const viewer = theViewer({ quality: "sharp" });
    viewer.showParts(scene(), { turn: FROM_FRONT });
    await rest(viewer, "one frame after the other");
    const [slowly, before] = [look(viewer), viewer.raster.nFrames];
    let nRests = 0;
    viewer.onRest = () => { nRests += 1; };
    viewer.showParts(scene(), { turn: FROM_FRONT });
    viewer.drawNow(3);
    equal([viewer.raster.nFrames > before, nRests, viewer.request !== null], [true, 0, true], "some frames, and the others later");
    viewer.drawNow();
    equal([nRests, viewer.request], [1, null], "finished without waiting");
    const away = look(viewer).reduce((sum, v, i) => sum + Math.abs(v - slowly[i]), 0) / slowly.length;
    equal(away < 1.5, true, `the same picture, but for noise: ${away} of 255 on average`);
    fails(() => viewer.drawNow(0), /^The number of frames must be a number of at least 1/);
  },

  // No pixel is missing, nothing is left of where a part has been, and every
  // frame is almost as good as the finished picture.
  async sharp_pictures_show_only_what_is_there() {
    const viewer = theViewer({ quality: "sharp" });
    const ball = [{ name: 0, spheres: [{ center: [-4, 0, 0], radius: 1, look: { color: "#e00000" } }] },
      { name: 1, spheres: [{ center: [4, 0, 0], radius: 1, look: { color: "#202020" } }] }];
    viewer.showParts(ball, { turn: FROM_FRONT });
    await rest(viewer, "sharp");
    const finished = look(viewer);
    const redAt = (pixels, point) => {
      const [x, y] = viewer.camera.project(point);
      const { width, height } = viewer.canvas;
      const at = 4 * (Math.floor((0.5 + 0.5 * y) * height) * width + Math.floor((0.5 + 0.5 * x) * width));
      return pixels[at] - pixels[at + 1];
    };
    equal(redAt(look(viewer), [-4, 0, 0]) > 80, true, "a red ball");
    for (const scale of [0.4, 1]) {
      viewer.scale = scale; // 0.4 on a slow computer
      viewer.move([{ part: 0, shift: [scale === 1 ? 0 : 4, 0, 0] }]);
      await new Promise((resolve) => { viewer.onFrame = resolve; });
      await sleep(0);
      const { width, height } = viewer.raster.screens;
      equal([width, height], [viewer.canvas.width, viewer.canvas.height], "pixels in motion");
    }
    const pixels = look(viewer);
    equal(redAt(pixels, [-4, 0, 0]) > 80, true, "back again");
    equal(Math.abs(redAt(pixels, [0, 0, 0])) < 20, true, "nothing where it has just been");
    const away = pixels.reduce((sum, v, i) => sum + Math.abs(v - finished[i]), 0) / pixels.length;
    equal(away < 1.1, true, `difference from the finished picture, of 255: ${away}`);
    viewer.onFrame = null;
  },

  async mistakes_are_named() {
    const viewer = theViewer();
    const ball = { center: [0, 0, 0], radius: 1, look: RED };
    const show = (...parts) => () => viewer.showParts(parts);
    fails(() => viewer.showParts({}), /^The parts must be a list, not an object/);
    fails(show({ balls: [] }), /^Part 0 has "balls", .*Known are name, spheres/);
    fails(show({ name: "a" }, { name: "a" }), /^Part "a" is there twice/);
    fails(show({ name: "a", spheres: [ball, { ...ball, center: [0, NaN, 0] }] }), /^The center of sphere 1 of part "a" must be \[x, y, z\], not \[0, NaN, 0\]/);
    fails(show({ spheres: [{ ...ball, radius: -1 }] }), /^The radius of sphere 0 of part 0 must be a number of at least 0, not -1/);
    fails(show({ spheres: [{ ...ball, look: undefined }] }), /^The look of sphere 0 of part 0 must be an object, not undefined/);
    fails(show({ spheres: [{ ...ball, look: { color: "red" } }] }), /must be "#rrggbb" or three shares/);
    fails(show({ spheres: [{ ...ball, look: { ...RED, shine: 1 } }] }), /has "shine"/);
    fails(show({ spheres: [{ ...ball, look: PANE }] }), /"plastic" or "metal" or "glass", not "pane"/);
    fails(show({ spheres: [ball], cylinders: [{ between: [0, 5], radius: 1 }] }), /^"between" of cylinder 0 of part 0 names 5 of the spheres of part 0, but there are 1/);
    fails(show({ spheres: [ball], cylinders: [{ between: [0, ["b", 0]], radius: 1 }] }), /ends at part "b", which is not there/);
    fails(show({ cylinders: [{ radius: 1, look: RED }] }), /needs either "between" or "start" and "end"/);
    fails(show({ meshes: [{ points: [0, 0, 0], normals: [0, 0, 1], triangles: [0, 1, 2], look: PANE }] }), /triangles without three known points/);
    viewer.showParts([{ name: "a", spheres: [ball] }], { turn: FROM_FRONT });
    fails(() => viewer.showParts([{ spheres: [{}] }]), /center of sphere 0/);
    equal(viewer.scene.count, 1, "what was there stays");
    fails(() => viewer.move([{ part: "a", shift: [1, 0, 0] }, { part: "b" }]), /^There is no part "b"\. There are "a"/);
    fails(() => viewer.move([{ part: "a", shift: [1, 0, 0] }, { part: "a", turn: [0, 0, 0] }]), /^The turn of part "a" must be a quaternion/);
    fails(() => viewer.move([{ part: "a", spheres: [{ index: 3 }] }]), /names 3 of the spheres of part "a", but there are 1/);
    near(viewer.scene.primitives.subarray(0, 3), [0, 0, 0], 0, "a list with a mistake moves nothing");
    fails(() => viewer.look({ zoom: 1 }), /^The place of the camera has "zoom"/);
    fails(() => viewer.look({ distance: "far" }), /^The distance must be a number/);
    fails(() => viewer.choose({ light: 1 }), /^The choice has "light"/);
    fails(() => viewer.choose({ quality: "good" }), /^"quality" must be "auto" or "fast" or "best" or "sharp", not "good"/);
    fails(() => viewer.choose({ studio: { ...STUDIOS.dark, boxes: [] } }), /three boxes/);
    fails(() => moleculePart({ atoms: [["C", 0, 0]] }), /^The position of atom 0 must be \[x, y, z\]/);
    fails(() => crystalParts(CIF, { owners: [0] }), /^There are 5 atoms, but the owners of 1/);
    fails(() => crystalParts("data_empty"), /^The CIF has no _cell_length_a/);
    viewer.clear();
    fails(() => viewer.move([]), /^Only what showParts\(\) shows/);
  },

  async molecules_and_crystals_look_as_in_the_other_scenes() {
    const viewer = theViewer();
    for (const style of ["ball", "stick", "space", "polyhedra"]) {
      for (const material of ["model", "glass", "matte"]) {
        const own = new OwnScene([moleculePart(MOLECULE, { style, material })]);
        equal(contentOf(own), contentOf(blockScene(MOLECULE, { style, material })), `molecule, ${style}, ${material}`);
      }
      const owners = [0, 1, 1, 2, 2];
      const { cell, parts } = crystalParts(CIF, { owners, style });
      const drawn = drawCrystal(readCif(CIF), { owners });
      equal(contentOf(new OwnScene(parts)), contentOf(structureScene(drawn, { style, hasCell: false })), `crystal, ${style}`);
      equal([...new Set(parts.map(({ slot }) => slot))].sort(), [0, 1, 2], "slots");
      equal(parts.map(({ name }) => name), parts.map((_, i) => i), "names");
      if (style === "ball") {
        const own = [...parts, cellPart(cell, { radius: 0.1 })];
        viewer.showParts(own, { turn: turnAbout([1, 0, 0], 0) });
        const linker = parts.findIndex(({ slot }) => slot === 1);
        const atom = parts[linker].spheres[0];
        equal(pickAt(viewer, atom.center), { kind: "atom", part: linker, index: 1, slot: 1, element: "C" }, "an atom of the CIF");
        // Its bonds to the other blocks stay.
        viewer.move([{ part: linker, shift: [0, 0, 3] }]);
        const { primitives, sources, nSpheres } = viewer.scene;
        const bond = sources.findIndex((source, i) => i >= nSpheres && source?.kind === "bond" && source.slot === null && source.atoms.join() === "0,1");
        equal(Math.abs(primitives[12 * bond + 6] - primitives[12 * bond + 2]) > 1, true, "a bond to another block follows");
      }
    }
    equal(elementLook("Zn").kind, "metal", "look of a metal");
    equal(elementLook("O", { material: "glass" }).kind, "glass", "look of glass");
    equal(elementLook("O", { color: "#0000ff" }).color[2] > 0.7, true, "another color");
  },

  // Atoms that overlap have no rod between them, so rods are not as many as bonds.
  async every_rod_names_its_atoms() {
    const isBond = ({ source }) => source?.kind === "bond";
    const crowded = {
      atoms: [["C", 0, 0, 0], ["C", 0, 0, 0], ["Zr", 1.5, 0, 0], ["O", 1.6, 0.2, 0], ["O", 3.6, 0, 0], ["H", 0, 1, 0]],
      bonds: [[0, 1], [2, 0], [2, 3], [4, 2], [1, 5]],
    };
    const { spheres, cylinders } = moleculePart(crowded);
    const rods = cylinders.filter(isBond);
    equal(rods.map(({ source }) => source.atoms), [[2, 0], [4, 2], [1, 5]], "the atoms, as in the bonds");
    equal(rods.map(({ between }) => between), [[2, 0], [4, 2], [1, 5]], "their spheres");
    equal(spheres.length, crowded.atoms.length, "one sphere for each atom");
    const { parts } = crystalParts(CIF, { owners: [0, 1, 1, 2, 2] });
    const { atoms, bonds } = readCif(CIF);
    const all = parts.flatMap((part) => part.cylinders.filter(isBond).map((rod) => ({ part, ...rod })));
    equal(all.length > bonds.length, true, "copies at the edges of the cell");
    for (const { part, between, source } of all) {
      const ends = between.map((end) => (Array.isArray(end) ? parts[end[0]].spheres[end[1]] : part.spheres[end]));
      equal(ends.map((end) => end.source.index), source.atoms, "numbers in the CIF");
      // The second atom is `image` cells away from its place in the CIF, seen from the first one.
      const way = ends[1].center.map((v, k) => (v - ends[0].center[k]) / [7, 7, 9][k]);
      const [from, to] = source.atoms.map((i) => atoms[i].fraction);
      near(way, to.map((v, k) => v + source.image[k] - from[k]), 1e-6, "the cell of the second atom");
      equal(bonds.some(([i, j, image]) => `${i} ${j} ${image}` === `${source.atoms[0]} ${source.atoms[1]} ${source.image}`), true, "a bond of the CIF");
    }
  },

  async pictures_can_be_painted_without_a_view() {
    const painter = new Painter();
    const [one, two, again, empty] = await Promise.all([
      painter.paint(scene(), { width: 48, height: 32, turn: FROM_FRONT }),
      painter.paint([moleculePart(MOLECULE)], { width: 40, height: 40, studio: "transparent" }),
      painter.paint(scene(), { width: 48, height: 32, turn: FROM_FRONT }),
      painter.paint([], { width: 16, height: 16, studio: { ...STUDIOS.dark, exposure: 2 } }),
    ]);
    equal([one, two, empty].map(({ width, height }) => [width, height]), [[48, 32], [40, 40], [16, 16]], "sizes");
    const other = pixelsOf(again);
    equal(pixelsOf(one).filter((v, i) => v !== other[i]).length, 0, "different numbers in two pictures of the same");
    const alphas = pixelsOf(two).filter((_, i) => i % 4 === 3);
    equal([alphas[0], Math.max(...alphas)], [0, 255], "a model without background");
    const isColored = (canvas) => Array.from({ length: canvas.width * canvas.height }, (_, i) => pixelsOf(canvas).subarray(4 * i, 4 * i + 3))
      .filter(([r, , b]) => Math.abs(r - b) > 60).length > 20;
    equal(isColored(one), true, "red and blue");
    const traced = await painter.paint(scene(), { width: 48, height: 32, turn: FROM_FRONT, isTraced: true });
    equal(isColored(traced), true, "the same by path tracing");
    const problem = (promise) => promise.then(() => "none", (error) => error.message);
    equal(/height must be a number from 16/.test(await problem(painter.paint(scene(), { width: 48 }))), true, "a mistake is named");
    equal(await problem(painter.paint(scene(), { width: 48, height: 32, signal: AbortSignal.abort(new Error("enough")) })), "enough", "it can be stopped");
    const { gl } = painter.stage.gpu;
    const waiting = problem(painter.paint(scene(), { width: 48, height: 32 }));
    painter.destroy();
    equal(/destroyed/.test(await waiting), true, "what waits fails");
    equal(/destroyed/.test(await problem(painter.paint(scene(), { width: 48, height: 32 }))), true, "and what comes later");
    equal(gl.isContextLost(), true, "the graphics processor is free");
  },

  // Browsers take the oldest context away when there are more than 16, and what
  // still listens to the page would keep a view alive. WebKit counts views that
  // are gone, too, so there the one that stays has to come back.
  async views_leave_nothing_behind() {
    const viewer = theViewer();
    viewer.showParts(scene());
    const workers = [];
    const { Worker: Original } = window;
    window.Worker = class extends Original {
      constructor(...options) {
        super(...options);
        workers.push(this);
        this.isEnded = false;
      }

      terminate() {
        super.terminate();
        this.isEnded = true;
      }
    };
    const errors = [];
    const note = ({ reason }) => { errors.push(String(reason)); };
    window.addEventListener("unhandledrejection", note);
    const main = document.querySelector("main");
    const before = main.innerHTML;
    const open = async (i) => {
      const tools = document.createElement("div");
      const { element, viewer: one } = addViewer({ tools: i % 4 ? null : tools, quality: i ? "fast" : "auto" });
      one.showParts(scene());
      let nFrames = 0;
      one.onFrame = () => { nFrames += 1; };
      // While the tree is made, in a frame, and at rest.
      if (i === 1) await new Promise((resolve) => { one.onFrame = () => { one.destroy(); resolve(); }; });
      if (i === 2) await rest(one, "one of many");
      const picture = i === 3 ? one.picture({ width: 60, height: 40 }).catch((error) => error.name) : null;
      const { gl } = one.gpu;
      one.destroy();
      one.destroy();
      equal([element.children.length, tools.children.length, gl.isContextLost()], [0, 0, true], "elements and context");
      if (picture) equal(await picture, "AbortError", "a picture that is not finished");
      fails(() => one.showParts(scene()), /was destroyed/);
      fails(() => one.pick(0, 0), /was destroyed/);
      const last = nFrames;
      element.style.width = "80px";
      document.dispatchEvent(new Event("visibilitychange"));
      await sleep(30);
      equal(nFrames, last, "frames after the end");
      element.remove();
      return new WeakRef(one);
    };
    const views = [];
    for (let i = 0; i < 18; i += 1) views.push(await open(i));
    window.Worker = Original;
    equal(main.innerHTML, before, "the page");
    const isChrome = navigator.userAgent.includes("Chrome");
    for (const end = performance.now() + 20000; !isChrome && viewer.isLost && performance.now() < end;) await sleep(50);
    equal(viewer.gpu.gl.isContextLost(), false, "a view that stays is still there");
    equal([workers.length > 0, workers.every(({ isEnded }) => isEnded)], [true, true], "workers");
    // Only Chrome lets a page ask for a collection.
    let nAlive = window.gc || isChrome ? views.length : 0;
    // What the running code still has on its stack would count as used, so this waits
    // for a collection between two tasks. A slow computer may need several.
    for (const end = performance.now() + 20000; nAlive && performance.now() < end;) {
      await sleep(50);
      await window.gc({ type: "major", execution: "async" });
      nAlive = views.filter((one) => one.deref()).length;
    }
    window.removeEventListener("unhandledrejection", note);
    equal(nAlive, 0, "views that are still in memory");
    equal(errors, [], "errors that nobody handled");
  },
};

for (const [name, check] of Object.entries(CHECKS)) {
  let result = "ok";
  const started = performance.now();
  try {
    await check();
    const error = shared?.viewer.gpu.gl.getError();
    if (error) result = `WebGL error ${error}`;
  } catch (error) {
    result = `${error.message}\n${error.stack}`; // not every browser has both in one
  }
  console.log(name, (performance.now() - started).toFixed(0), result);
  await fetch("/results", { method: "POST", body: JSON.stringify([name, result]) });
}
