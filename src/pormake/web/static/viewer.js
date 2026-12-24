// The 3D view: shows nets, building blocks and structures, and lets the user
// turn them. See render/ for how the picture is made.

import { compute } from "./render/background.js";
import { Camera, Controls } from "./render/camera.js";
import { readCif, turnUpright } from "./render/cif.js";
import { RATE, takeFilm } from "./render/film.js";
import { Finish } from "./render/finish.js";
import { FlightCamera, cellsAround } from "./render/flight.js";
import { Gpu } from "./render/gl.js";
import { cross, fromAxes, hexToRgb, multiply, principalAxes, quasiRandom, turnAbout } from "./render/math.js";
import { makeGlb } from "./render/model.js";
import { PathTracer } from "./render/path.js";
import { drawCrystal } from "./render/pieces.js";
import { LARGEST, takePicture } from "./render/picture.js";
import { spaceOf } from "./render/pores.js";
import { Raster } from "./render/raster.js";
import { Ruler } from "./render/ruler.js";
import { blockScene, netScene, structureScene, typeColor } from "./render/scene.js";
import { makeStudio } from "./render/studio.js";
import { Tools } from "./render/tools.js";

export { typeColor };

// Structures of rods and sheets are repeated, as far as no more atoms result.
const MANY_ATOMS = 6000;
const REPEATS = { rod: [3, 3, 1], sheet: [2, 2, 2] };
const REPEATS_OF_LAYERS = [2, 2, 2];
// Frames without a change until the full number of pixels is drawn, and until
// the picture for motion is smooth.
const PAUSE_FRAMES = 3;
const STILL_FRAMES = 24;
// Samples of path tracing before they are shown, more of them for glass, and
// seconds to blend over.
const FIRST_SAMPLES = 8;
const FIRST_GLASS_SAMPLES = 24;
const BLEND = 0.5;
// Milliseconds between frames in motion that are still smooth, how many frames
// are looked at together, and what one frame may take at the very most.
const SMOOTH = 21;
const WATCHED_FRAMES = 6;
const FRAME_LIMIT = 34;
const LEAST_SCALE = 0.4;

// How much work a picture is worth. `scale` limits the pixels in motion
// relative to those of the screen, `rest` those at rest. After 256 samples, one
// pixel in 700 still changes by more than 8 of 255 steps.
const QUALITIES = {
  auto: { isTraced: true, scale: 1, rest: 1, samples: 256, noise: 0.03 },
  fast: { isTraced: false, scale: 0.7, rest: 0.7, samples: 0, noise: 0 },
  best: { isTraced: true, scale: 1, rest: 1, samples: 8192, noise: 0.004 },
};

// Width of the line around what is selected, in pixels of the page.
const MARK_WIDTH = 2;
// Pixels beside a thin bond where a click still means it.
const NEAR = 5;
// Radius in angstrom that a way through the pores needs for the camera.
const LEAST_PASSAGE = 0.8;

const NO_MARKS = { selected: [], used: new Map(), missing: new Set() };

const DEGREE = Math.PI / 180;
// Look along b with c upright, or along c, and a little from the side. The model
// stands flat on the table, and the camera is above it.
const ASIDE = turnAbout([0, 1, 0], 18 * DEGREE);
const ALONG_B = multiply(ASIDE, turnAbout([1, 0, 0], -90 * DEGREE));
const ALONG_C = turnAbout([0, 1, 0], 6 * DEGREE);

// Layers lean toward the camera: one of them a lot, so that its meshes can be
// seen, and several a little, so that the gaps between them can be seen, too.
const LAYER = multiply(turnAbout([1, 0, 0], 32 * DEGREE), ALONG_B);
const LAYERS = multiply(turnAbout([1, 0, 0], 16 * DEGREE), ALONG_B);

// Blocks this much thinner than long show their broad side.
const FLAT = 0.35;

// How a building block stands before anybody turns it. Rods and sheets go on
// along the axes of their cell.
function standingOf({ atoms, open_bonds: openBonds }) {
  if (openBonds?.length || !atoms.length) return ALONG_B;
  const { axes: [long, broad], spreads } = principalAxes(atoms.map(([, ...position]) => position));
  if (spreads[2] > FLAT * spreads[0]) return ALONG_B;
  // The same end is up and on the right, whatever the calculation gives.
  const [right, up] = [long, broad].map((axis) => (axis.reduce((a, b) => a + b) < -1e-6 ? axis.map((v) => -v) : axis));
  return multiply(ASIDE, fromAxes(right, up, cross(right, up)));
}

export class Viewer {
  constructor(element, { tools = null } = {}) {
    this.element = element;
    this.onPick = () => {};
    this.canvas = document.createElement("canvas");
    this.canvas.className = "view-canvas";
    this.canvas.setAttribute("role", "img");
    this.choices = { style: "ball", material: "model", scene: "auto", depthOfField: true, quality: "auto", poreSurface: false, largestSphere: false };
    this.marks = NO_MARKS;
    this.dark = window.matchMedia("(prefers-color-scheme: dark)");
    this.camera = new Camera();
    this.still = 0; // frames since the last change
    this.scale = 1; // of the picture in motion, as measured
    this.paces = []; // milliseconds between the last frames in motion
    this.#start();
    element.append(this.canvas);
    this.ruler = new Ruler(element);
    this.controls = new Controls(element, this.camera, {
      moved: () => this.#wake(),
      picked: (x, y) => this.#pick(x, y),
      centered: (x, y) => this.#centerAt(x, y),
      reset: () => this.#fit({ isGliding: true }),
    });
    this.dark.addEventListener("change", () => this.choose({}));
    this.canvas.addEventListener("webglcontextlost", (event) => {
      event.preventDefault(); // or it is never given back
      cancelAnimationFrame(this.request);
      this.request = null;
      this.isLost = true;
    });
    this.canvas.addEventListener("webglcontextrestored", () => {
      this.isLost = false;
      this.#start();
      if (this.scene) this.#useScene(this.scene);
    });
    new ResizeObserver(() => this.#resize()).observe(element);
    document.addEventListener("visibilitychange", () => this.#go());
    element.addEventListener("keydown", ({ key }) => { if (key === "Escape") this.#escape(); });
    this.toolbar = tools && new Tools(tools, this);
    this.#resize();
  }

  // "net", "block" or "structure", or null as long as there is nothing.
  get kind() {
    return this.scene?.kind ?? null;
  }

  get isFlying() {
    return Boolean(this.landing);
  }

  // What the controls say about the view.
  message() {
    if (this.isFlying) return "The wheel moves on or back, dragging looks around, Escape ends the flight.";
    if (this.isMeasuring) return this.ruler.describe();
    const { crystal, pores, passage, isSearching } = this.content ?? {};
    if (!crystal || !(this.choices.poreSurface || this.choices.largestSphere)) return "";
    if (isSearching && !pores) return "Looking for the pores…";
    if (!pores?.sphere) return "";
    const across = `The largest sphere that fits is ${(2 * pores.sphere.radius).toFixed(1)} Å across`;
    if (passage === undefined) return `${across}.`;
    if (!passage) return `${across}. It cannot leave its pore.`;
    return `${across}. The widest way through has a narrowest place of ${(2 * passage.narrowest).toFixed(1)} Å.`;
  }

  // Sets up everything that lives in the graphics processor.
  #start() {
    this.gpu = new Gpu(this.canvas);
    const { gl } = this.gpu;
    // Without a graphics processor, less has to be enough.
    this.isSlow = /swiftshader|llvmpipe|software/i.test(rendererName(gl));
    this.raster = new Raster(this.gpu, { isSmall: this.isSlow });
    this.finish = new Finish(this.gpu);
    this.path = this.gpu.hasFloatTargets ? new PathTracer(this.gpu, this.isSlow ? { tile: 32, budget: 60 } : {}) : null;
    this.traced = null;
    this.#setStudio();
  }

  #setStudio() {
    const { scene } = this.choices;
    const name = scene === "auto" || (this.isFlying && scene === "transparent") ? (this.dark.matches ? "dark" : "bright") : scene;
    this.studio = makeStudio(name, { view: this.landing?.view });
    this.raster.setStudio(this.studio);
  }

  #resize() {
    const ratio = window.devicePixelRatio || 1;
    const { clientWidth, clientHeight } = this.element;
    if (!clientWidth || !clientHeight || this.isLost || this.exposure) return;
    const width = Math.round(clientWidth * ratio);
    const height = Math.round(clientHeight * ratio);
    if (this.canvas.width === width && this.canvas.height === height) return;
    Object.assign(this.canvas, { width, height });
    this.camera.aspect = width / height;
    this.#wake();
  }

  // -------------------------------------------------------------- contents

  showNet(net) {
    this.marks = NO_MARKS;
    const content = { home: net.periodicity === 2 ? LAYER : ALONG_B };
    content.make = () => netScene(net, { ...this.marks, copies: content.copies });
    this.#show(content);
  }

  showBlock(block) {
    this.#show({ home: standingOf(block), make: () => blockScene(block, this.choices) });
  }

  // Structures of rods are seen along the rods, which run along c. What a net
  // of rods or sheets looks like takes more than one cell to see. `repeats` asks
  // for a number of cells along each axis, and the function returns how many
  // are drawn. `owners` holds the slot of every atom, and nothing if some of
  // the atoms belong to none.
  showStructure({ cif, kind = null, owners: slots = null, repeats: wanted = REPEATS[kind] }) {
    const crystal = readCif(cif);
    const owners = slots?.length ? slots : null;
    if (kind === "rod") crystal.cell = turnUpright(crystal.cell);
    const draw = (cells) => {
      const repeats = [...cells];
      while (Math.max(...repeats) > 1 && repeats.reduce((n, count) => n * count, crystal.atoms.length) > MANY_ATOMS) {
        repeats[repeats.indexOf(Math.max(...repeats))] -= 1;
      }
      return drawCrystal(crystal, { owners, repeats });
    };
    let drawn = draw(wanted ?? [1, 1, 1]);
    // One cell of a layer that PORMAKE built is not even one mesh.
    if (!wanted && owners && drawn.periodicity === 2) drawn = draw(REPEATS_OF_LAYERS);
    this.marks = NO_MARKS;
    const layers = drawn.periodicity === 2 && (drawn.nParts > 1 ? LAYERS : LAYER);
    const content = { crystal, owners, home: kind === "rod" ? ALONG_C : layers || ALONG_B };
    content.make = () => {
      const { poreSurface, largestSphere } = this.choices;
      return structureScene(drawn, {
        ...this.choices, copies: content.copies, pores: content.pores, hasSurface: poreSurface, hasSphere: largestSphere,
      });
    };
    this.#show(content);
    return drawn.repeats;
  }

  // Colors bonds of the structure, each given by the numbers of its atoms in
  // the CIF, for example those that are to be cut.
  markBonds(pairs) {
    if (!this.content?.crystal) return;
    this.exposure?.abort();
    this.content.cuts = pairs;
    if (!this.scene.paintBonds(pairs)) return;
    this.raster.updateScene();
    this.#plantTree();
    this.#wake();
  }

  // Gives everything with the same number the same color, for example the nets
  // or layers of a structure that consists of several. A structure takes a whole
  // number for every atom of its CIF, a net one for every slot, or "part" for a
  // color of each net of several that go through each other. `null` brings the
  // usual colors back, and so does everything that is shown next.
  colorBy(numbers) {
    if (!this.content || this.kind === "block" || (!numbers && !this.content.copies)) return;
    this.content.copies = numbers;
    this.#rebuild();
  }

  // How many separate nets the net on the screen consists of.
  get nParts() {
    return this.scene?.nParts ?? 1;
  }

  // How many hydrogen bonds are drawn, as dashed lines.
  get nHydrogenBonds() {
    return this.scene?.nHydrogenBonds ?? 0;
  }

  // Leaves nothing to see.
  clear() {
    this.#land();
    this.measure(false);
    this.exposure?.abort();
    this.path?.stop();
    this.marks = NO_MARKS;
    Object.assign(this, { content: null, scene: null, traced: null });
    this.canvas.setAttribute("aria-label", "Nothing is shown.");
    if (!this.isLost) this.gpu.clear();
    this.toolbar?.update();
  }

  // Marks slots: the selected ones by a line around them, and in a net also
  // those with a block of their own by its color, and those that are taken out
  // by leaving only a trace of them.
  markSlots({ selected = [], used = new Map(), missing = new Set() }) {
    const isOther = (key, value) => String([...this.marks[key]]) !== String([...value]);
    const isChanged = this.scene?.kind === "net" && (isOther("used", used) || isOther("missing", missing));
    this.marks = { selected, used, missing };
    if (!this.scene) return;
    if (isChanged) this.#rebuild();
    else this.#drawMarks();
  }

  // Changes some of the choices for how things look.
  choose(changes) {
    const before = this.choices;
    this.choices = { ...before, ...changes };
    this.exposure?.abort();
    const isChanged = (...keys) => keys.some((key) => before[key] !== this.choices[key]);
    this.#setStudio();
    if (isChanged("style", "material", "poreSurface", "largestSphere") && this.scene) this.#rebuild();
    else if (this.scene) this.#plantTree();
    this.toolbar?.update();
    this.#wake();
  }

  // Clicks on atoms measure instead of choosing slots.
  measure(isOn) {
    this.isMeasuring = isOn;
    this.element.classList.toggle("view-measuring", isOn);
    this.ruler.clear();
    this.toolbar?.update();
  }

  // Starts or ends a flight through the pores.
  async fly(isOn) {
    if (!isOn) {
      this.#land();
      this.#rebuild();
      return;
    }
    const { content } = this;
    if (!content?.crystal || this.isFlying) return;
    this.measure(false);
    await this.#findPassage(content);
    if (content !== this.content || this.isFlying) return;
    if (!content.passage || content.passage.narrowest < LEAST_PASSAGE) {
      throw new Error("The pores of this structure are too narrow for a way through.");
    }
    const { cell, atoms } = content.crystal;
    const { repeats, reach } = cellsAround(cell, atoms.length);
    const drawn = drawCrystal(content.crystal, { owners: content.owners, repeats });
    const make = () => structureScene(drawn, {
      ...this.choices, material: this.choices.material === "glass" ? "model" : this.choices.material, hasCell: false,
      copies: content.copies,
    });
    this.landing = { camera: this.camera, view: reach, make };
    this.#useCamera(new FlightCamera(content.passage, { cell, repeats, isReduced: this.controls.isReduced }));
    this.#setStudio();
    this.#useScene(make());
  }

  // Back to the camera outside.
  #land() {
    if (!this.landing) return;
    const { camera } = this.landing;
    this.landing = null;
    this.#useCamera(camera);
    this.#setStudio();
  }

  #useCamera(camera) {
    camera.aspect = this.camera.aspect;
    this.camera = camera;
    this.controls.camera = camera;
  }

  #escape() {
    if (this.isFlying) this.fly(false);
    else if (this.isMeasuring) this.measure(false);
  }

  // A PNG of what is seen, as a Blob. `report` is told which share of the work
  // is done, and `signal` can end it.
  picture({
    width = this.canvas.width, height = this.canvas.height, transparent = false, samples, report = () => {}, signal = null,
  } = {}) {
    return this.#expose({ width, height, signal }, async (exposure) => {
      const { gpu, raster, path, finish, scene } = this;
      const studio = transparent ? makeStudio("transparent") : this.studio;
      const isTraced = path && !this.isFlying;
      if (isTraced && !raster.tree) {
        const tree = await compute("tree", scene.solids());
        exposure.throwIfAborted();
        if (!raster.tree) raster.setTree(tree);
      }
      if (transparent) raster.setStudio(studio);
      if (!raster.shadowAxes) {
        raster.resize(this.canvas.width, this.canvas.height);
        raster.render(this.#view());
      }
      const camera = this.#cameraFor(width / height);
      const stage = { gpu, raster, path: isTraced ? path : null, finish, scene, camera, studio, lens: this.#lens() };
      return takePicture(stage, { width, height, samples, noise: 0.02, report, signal: exposure });
    });
  }

  // An MP4 as a Blob: the model turns round once, or the camera flies through
  // the pores once.
  film({ width = this.canvas.width, height = this.canvas.height, report = () => {}, signal = null } = {}) {
    const size = { width: 2 * Math.round(width / 2), height: 2 * Math.round(height / 2) };
    return this.#expose({ ...size, signal }, (exposure) => {
      Object.assign(this.canvas, size);
      const { gpu, raster, finish, scene, studio } = this;
      const camera = this.isFlying ? this.camera : this.#cameraFor(size.width / size.height);
      const stage = { gpu, raster, finish, scene, studio, camera, lens: this.#lens() };
      return takeFilm(stage, { ...camera.film(RATE), report, signal: exposure });
    });
  }

  // The model as a GLB file for other programs, as a Blob.
  model() {
    if (!this.scene) throw new Error("There is nothing to save.");
    return makeGlb(this.scene, this.isFlying ? this.landing.camera.turn : this.camera.turn);
  }

  // The camera for a picture of another shape, on which nothing is cut off
  // that is seen now.
  #cameraFor(aspect) {
    const camera = Object.assign(new Camera(), this.camera, { aspect, goal: null });
    camera.tan *= Math.max(1, this.camera.aspect / aspect);
    return camera;
  }

  // Does something that needs the graphics processor for itself, and returns
  // to the view.
  async #expose({ width, height, signal }, act) {
    if (!this.scene) throw new Error("There is nothing to take a picture of.");
    if (this.exposure) throw new Error("Another picture is still being taken.");
    const most = Math.min(LARGEST, this.gpu.maxSize);
    if (![width, height].every((v) => Number.isInteger(v) && v >= 16 && v <= most)) {
      throw new Error(`Pictures have 16 to ${most} pixels along each side.`);
    }
    this.exposure = new AbortController();
    const stop = () => this.exposure?.abort();
    signal?.addEventListener("abort", stop);
    try {
      signal?.throwIfAborted();
      return await act(this.exposure.signal);
    } finally {
      signal?.removeEventListener("abort", stop);
      this.exposure = null;
      if (!this.isLost) this.raster.setStudio(this.studio);
      this.traced = null;
      this.#resize();
      this.#wake();
    }
  }

  #show(content) {
    this.#land();
    this.ruler.clear();
    this.content = content;
    this.#useScene(content.make());
    this.#fit();
    this.#findPores();
  }

  // The same thing in another look, seen from the same side.
  #rebuild() {
    this.#useScene((this.landing ?? this.content).make());
    this.#findPores();
  }

  // The empty space is measured when it is asked for, once for a structure.
  async #findPores() {
    const { content, choices } = this;
    if (!content.crystal || !(choices.poreSurface || choices.largestSphere) || content.isSearching) return;
    this.#findPassage(content).then(() => this.toolbar?.update());
    await content.search;
    if (content === this.content && !this.isFlying) this.#rebuild();
  }

  // `content.search` ends when the pores are known, the result of this
  // function when the way through them is known, too.
  #findPassage(content) {
    if (!content.isSearching) {
      content.isSearching = true;
      const space = spaceOf(content.crystal);
      content.search = compute("pores", space).then((pores) => { content.pores = pores; });
      content.found = content.search
        .then(() => content.pores.sphere && compute("passage", { ...space, center: content.pores.sphere.center }))
        .then((passage) => { content.passage = passage; });
      this.toolbar?.update();
    }
    return content.found;
  }

  #useScene(scene) {
    this.exposure?.abort();
    this.scene = scene;
    if (this.content.cuts?.length) scene.paintBonds(this.content.cuts);
    this.#mark();
    this.raster.setScene(scene);
    this.path?.stop();
    this.#plantTree();
    this.controls.limits = [0.5, 12 * scene.radius];
    this.canvas.setAttribute("aria-label", scene.describe());
    this.toolbar?.update();
    this.#wake();
  }

  // Path tracing and glass need to find what a ray meets.
  async #plantTree() {
    const { scene, raster } = this;
    if (raster.tree || !(scene.hasGlass || this.#isTraced)) return;
    const tree = await compute("tree", scene.solids());
    if (scene !== this.scene || raster !== this.raster || raster.tree || this.isLost) return;
    raster.setTree(tree);
    if (scene.hasGlass) this.#wake();
    else this.#go();
  }

  get #isTraced() {
    return Boolean(this.path) && !this.isFlying && QUALITIES[this.choices.quality].isTraced;
  }

  #mark() {
    const selected = new Set(this.marks.selected);
    return this.scene.mark((source) => selected.has(source.slot));
  }

  // Marks are drawn on the finished picture, so nothing starts again.
  #drawMarks() {
    if (!this.#mark()) return;
    this.raster.updateScene({ isMarkOnly: true });
    this.isStale = true;
    this.#go();
  }

  #fit({ isGliding = false } = {}) {
    if (!this.scene || this.isFlying) return;
    const goal = this.camera.fit(this.scene, { turn: this.content.home });
    if (isGliding && !this.controls.isReduced) this.camera.glide(goal);
    else this.camera.jump(goal);
    this.#wake();
  }

  // -------------------------------------------------------------- pointer

  #pick(x, y) {
    if (!this.scene) return;
    const { origin, direction } = this.camera.ray(x, y);
    const isWanted = this.isMeasuring ? ({ kind }) => kind === "atom" : ({ kind }) => kind !== "cell";
    const find = (spread) => this.scene.pick(origin, direction, (source) => source && isWanted(source), spread);
    const hit = find(0) ?? find((2 * NEAR * this.camera.tan) / this.element.clientHeight);
    const source = hit && this.scene.sources[hit.id];
    if (!this.isMeasuring) {
      this.onPick(source);
      return;
    }
    if (source) this.ruler.add(source);
    else this.ruler.clear();
    this.ruler.draw(this.camera);
    this.toolbar?.update();
  }

  #centerAt(x, y) {
    if (this.isMeasuring) return;
    const { origin, direction } = this.camera.ray(x, y);
    const hit = this.scene?.pick(origin, direction);
    if (hit) this.camera.glide({ target: origin.map((v, i) => v + hit.t * direction[i]) });
    this.#wake();
  }

  // --------------------------------------------------------------- picture

  // To be called after every change: draws frames until nothing changes.
  #wake() {
    if (this.exposure) return;
    if (this.path?.isRunning || this.traced) this.#leaveRest();
    this.still = 0;
    this.#go();
  }

  // The picture for motion goes on from the traced one, so nothing jumps.
  #leaveRest() {
    this.path.stop();
    if (this.traced && this.share >= 1) {
      this.raster.continueFrom(this.traced);
      this.trust = 2;
    }
    this.traced = null;
  }

  #go() {
    if (this.request || document.hidden || this.isLost || this.exposure) return;
    this.lastTime = performance.now();
    this.request = requestAnimationFrame((time) => this.#frame(time));
  }

  #frame(time) {
    this.request = null;
    if (!this.scene || document.hidden || this.isLost || this.exposure || !this.canvas.width) return;
    this.gpu.timer.poll();
    const seconds = Math.min(0.1, Math.max(0, time - this.lastTime) / 1000);
    this.#watch(time - this.lastTime);
    this.lastTime = time;
    if (this.camera.advance(seconds)) {
      if (this.path?.isRunning || this.traced) this.#leaveRest();
      this.still = 0;
      if (this.camera.jumped) this.raster.shiftHistory(this.camera.jumped);
    }
    this.ruler.draw(this.camera);
    if (this.#draw(time)) this.request = requestAnimationFrame((t) => this.#frame(t));
  }

  // Draws one frame. Returns whether there is more to do.
  #draw(time) {
    if (this.still < STILL_FRAMES) {
      this.#drawMoving();
      return true;
    }
    if (this.isStale && !this.traced) this.#develop(this.moving);
    const quality = QUALITIES[this.choices.quality];
    if (!this.#isTraced || !this.raster.tree) return this.#rest(); // until the tree is there
    if (!this.path.isReady) return true;
    if (this.path.isDone && this.share >= 1 && this.traced) {
      if (this.isStale) this.#develop(this.traced);
      return this.#rest();
    }
    this.#drawResting(time, quality);
    return true;
  }

  #rest() {
    this.onRest?.();
    return false;
  }

  // Light to the picture on the screen.
  #develop(light, options = {}) {
    this.isStale = false;
    this.finish.develop(null, light, { exposure: this.studio.exposure, marks: this.marksOnPicture(), ...options });
  }

  // One frame of the picture for motion.
  #drawMoving() {
    const { raster, gpu, canvas } = this;
    const quality = QUALITIES[this.choices.quality];
    const isFull = this.still >= PAUSE_FRAMES;
    const scale = isFull ? quality.rest : Math.min(quality.scale, this.scale);
    raster.resize(Math.round(scale * canvas.width), Math.round(scale * canvas.height));
    const isStill = this.still > 0;
    this.trust = Math.max(1, (this.trust ?? 1) * 0.93);
    const draw = () => {
      const isProbed = raster.probe(isStill ? 8 : 4);
      const [jx, jy] = quasiRandom(raster.nFrames % 1024);
      const { width, height } = raster.screens;
      const view = this.#view([(2 * jx - 1) / width, (2 * jy - 1) / height]);
      raster.render(view, { isStill, share: isStill ? Math.max(1 / (this.still + 1), 1 / 32) : 0.12, trust: this.trust });
      this.moving = raster.focus(view, this.#lens());
      this.#develop(this.moving);
      return isProbed;
    };
    let isProbed = false;
    if (isStill || gpu.timer.isBusy) isProbed = draw();
    else gpu.timer.measure(() => { isProbed = draw(); }, (time) => {
      if (time > FRAME_LIMIT && scale === this.scale) this.#shrink(Math.sqrt(FRAME_LIMIT / 2 / time));
    });
    this.still = isProbed || !isStill ? this.still + 1 : this.still;
  }

  // Fewer pixels when frames come too late, and a few more with each new
  // motion. The time between frames tells better than the clock of the
  // graphics processor, which runs slower when there is little to do.
  #watch(interval) {
    if (this.still > 1) {
      if (this.paces.length) this.scale = Math.min(1, 1.1 * this.scale);
      this.paces = [];
      return;
    }
    this.paces.push(interval);
    if (this.paces.length < WATCHED_FRAMES) return;
    const middle = this.paces.sort((a, b) => a - b)[WATCHED_FRAMES / 2];
    this.paces = [];
    if (middle > SMOOTH) this.#shrink(Math.max(0.6, Math.sqrt(SMOOTH / 1.3 / middle)));
  }

  #shrink(share) {
    this.scale = Math.max(LEAST_SCALE, share * this.scale);
  }

  #view(shift = [0, 0]) {
    return this.camera.view(this.scene, { hasTable: this.studio.hasTable, shift });
  }

  // Some more samples of path tracing, blended over the picture for motion.
  #drawResting(time, { samples, noise }) {
    const { path } = this;
    if (!path.isRunning) {
      path.begin(this.#traceUniforms(), { width: this.canvas.width, height: this.canvas.height, samples, noise });
      this.share = 0;
      this.shownSamples = 0;
    }
    const isComplete = path.step();
    if (path.pass < (this.scene.hasGlass || this.scene.nFaces ? FIRST_GLASS_SAMPLES : FIRST_SAMPLES)) return;
    if (!this.shownSamples) this.blendStart = time;
    const share = Math.min(1, (time - this.blendStart) / 1000 / BLEND);
    // The picture changes less and less, so it is shown less and less often.
    const isNews = isComplete && (path.isDone || path.pass >= 1.2 * this.shownSamples);
    if (!isNews && share === this.share && !this.isStale) return;
    if (isNews) {
      this.shownSamples = path.pass;
      this.traced = path.develop();
    }
    this.share = share;
    this.#develop(this.traced, { from: this.moving, share });
  }

  #traceUniforms() {
    const view = this.#view();
    const lens = this.#lens();
    return {
      ...this.raster.lightUniforms(view), uEye: view.eye, uRight: view.right, uUp: view.up, uBack: view.back,
      uTan: view.tan, uShift: [0, 0], uParallel: false, uAperture: lens.aperture, uFocus: lens.focus,
    };
  }

  #lens() {
    if (this.isFlying) return { focus: 1, aperture: 0 };
    const { distance } = this.camera;
    const { radius } = this.scene;
    // Sharp in the front third, and a little soft at the far end.
    const focus = Math.max(0.3 * distance, distance - 0.35 * radius);
    return { focus, aperture: this.choices.depthOfField ? 0.0055 * focus : 0 };
  }

  // What the line around the selected slots needs.
  marksOnPicture() {
    if (!this.scene.hasMarks) return null;
    const color = getComputedStyle(this.element).getPropertyValue("--accent").trim() || "#0b5cad";
    return {
      geometry: this.raster.screens.geometry.texture, primitives: this.raster.primitives, color: hexToRgb(color),
      // In pixels of the geometry, which is smaller in motion.
      width: (MARK_WIDTH * this.raster.screens.width) / this.element.clientWidth,
      shift: this.raster.shift,
    };
  }
}

function rendererName(gl) {
  const info = gl.getExtension("WEBGL_debug_renderer_info");
  return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : "";
}
