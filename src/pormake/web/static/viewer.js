// The 3D view: shows nets, building blocks and structures, and lets the user
// turn them. See render/ for how the picture is made.

import { compute } from "./render/background.js";
import { Camera, Controls } from "./render/camera.js";
import { readCif, turnUpright } from "./render/cif.js";
import { Finish } from "./render/finish.js";
import { Gpu } from "./render/gl.js";
import { hexToRgb, multiply, quasiRandom, turnAbout } from "./render/math.js";
import { PathTracer } from "./render/path.js";
import { drawCrystal } from "./render/pieces.js";
import { Raster } from "./render/raster.js";
import { blockScene, netScene, structureScene, typeColor } from "./render/scene.js";
import { makeStudio } from "./render/studio.js";

export { typeColor };

// Structures of rods and sheets are repeated, unless this many atoms result.
const MANY_ATOMS = 6000;
const REPEATS = { rod: [3, 3, 1], sheet: [2, 2, 2] };
// Frames without a change until the full number of pixels is drawn, and until
// the picture for motion is smooth.
const PAUSE_FRAMES = 3;
const STILL_FRAMES = 24;
// Samples of path tracing before they are shown, and seconds to blend over.
const FIRST_SAMPLES = 8;
const BLEND = 0.5;
// Milliseconds between frames in motion that are still smooth, how many frames
// are looked at together, and what one frame may take at the very most.
const SMOOTH = 21;
const WATCHED_FRAMES = 6;
const FRAME_LIMIT = 34;
const LEAST_SCALE = 0.4;

// How much work a picture is worth. `scale` limits the pixels in motion
// relative to those of the screen, `rest` those at rest.
const QUALITIES = {
  auto: { isTraced: true, scale: 1, rest: 1, samples: 512, noise: 0.02 },
  fast: { isTraced: false, scale: 0.7, rest: 0.7, samples: 0, noise: 0 },
  best: { isTraced: true, scale: 1, rest: 1, samples: 8192, noise: 0.004 },
};

const DEGREE = Math.PI / 180;
// Look along b with c upright, then a little from the side and above.
const ALONG_B = multiply(turnAbout([1, 0, 0], 6 * DEGREE), multiply(turnAbout([0, 1, 0], 18 * DEGREE), turnAbout([1, 0, 0], -90 * DEGREE)));
const ALONG_C = multiply(turnAbout([1, 0, 0], -4 * DEGREE), turnAbout([0, 1, 0], 6 * DEGREE));

export class Viewer {
  constructor(element, { tools = null } = {}) {
    this.element = element;
    this.tools = tools;
    this.onPick = () => {};
    this.canvas = document.createElement("canvas");
    this.canvas.className = "view-canvas";
    this.canvas.setAttribute("role", "img");
    this.choices = { style: "ball", material: "model", scene: "auto", depthOfField: true, quality: "auto" };
    this.marks = { selected: [], used: new Map() };
    this.dark = window.matchMedia("(prefers-color-scheme: dark)");
    this.camera = new Camera();
    this.still = 0; // frames since the last change
    this.scale = 1; // of the picture in motion, as measured
    this.paces = []; // milliseconds between the last frames in motion
    this.#start();
    element.append(this.canvas);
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
    this.#resize();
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
    this.studio = makeStudio(scene === "auto" ? (this.dark.matches ? "dark" : "bright") : scene);
    this.raster.setStudio(this.studio);
  }

  #resize() {
    const ratio = window.devicePixelRatio || 1;
    const { clientWidth, clientHeight } = this.element;
    if (!clientWidth || !clientHeight || this.isLost) return;
    const width = Math.round(clientWidth * ratio);
    const height = Math.round(clientHeight * ratio);
    if (this.canvas.width === width && this.canvas.height === height) return;
    Object.assign(this.canvas, { width, height });
    this.camera.aspect = width / height;
    this.#wake();
  }

  // -------------------------------------------------------------- contents

  showNet(net) {
    this.marks = { selected: [], used: new Map() };
    this.#show({ home: ALONG_B, make: () => netScene(net, this.marks) });
  }

  showBlock(block) {
    this.#show({ home: ALONG_B, make: () => blockScene(block, this.choices) });
  }

  // Structures of rods are seen along the rods, which run along c. What a net
  // of rods or sheets looks like takes more than one cell to see. Returns how
  // many are drawn along each axis.
  showStructure({ cif, kind = null, owners = null }) {
    const crystal = readCif(cif);
    if (kind === "rod") crystal.cell = turnUpright(crystal.cell);
    let repeats = REPEATS[kind] ?? [1, 1, 1];
    if (repeats.reduce((n, count) => n * count, crystal.atoms.length) > MANY_ATOMS) repeats = [1, 1, 1];
    const drawn = drawCrystal(crystal, { owners, repeats });
    this.marks = { selected: [], used: new Map() };
    this.#show({ home: kind === "rod" ? ALONG_C : ALONG_B, make: () => structureScene(drawn, this.choices) });
    return repeats;
  }

  // Marks slots: the selected ones by a line around them, and in a net those
  // with a block of their own by its color.
  markSlots({ selected = [], used = new Map() }) {
    const isRecolored = this.scene?.kind === "net" && String([...this.marks.used]) !== String([...used]);
    this.marks = { selected, used };
    if (!this.scene) return;
    if (isRecolored) this.#rebuild();
    else this.#drawMarks();
  }

  // Changes some of the choices for how things look.
  choose(changes) {
    const before = this.choices;
    this.choices = { ...before, ...changes };
    const isChanged = (...keys) => keys.some((key) => before[key] !== this.choices[key]);
    this.#setStudio();
    if (isChanged("style", "material") && this.scene) this.#rebuild();
    else if (this.scene) this.#plantTree();
    this.#wake();
  }

  #show(content) {
    this.content = content;
    this.#useScene(content.make());
    this.#fit();
  }

  // The same thing in another look, seen from the same side.
  #rebuild() {
    this.#useScene(this.content.make());
  }

  #useScene(scene) {
    this.scene = scene;
    this.#mark();
    this.raster.setScene(scene);
    this.path?.stop();
    this.#plantTree();
    this.controls.limits = [0.5, 12 * scene.radius];
    this.canvas.setAttribute("aria-label", scene.describe());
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
    return Boolean(this.path) && QUALITIES[this.choices.quality].isTraced;
  }

  #mark() {
    const selected = new Set(this.marks.selected);
    return this.scene.mark((source) => selected.has(source.slot));
  }

  // Marks are drawn on the finished picture, so nothing starts again.
  #drawMarks() {
    if (!this.#mark()) return;
    this.raster.updateScene();
    this.isStale = true;
    this.#go();
  }

  #fit({ isGliding = false } = {}) {
    if (!this.scene) return;
    const goal = this.camera.fit(this.scene, { turn: this.content.home });
    if (isGliding && !this.controls.isReduced) this.camera.glide(goal);
    else this.camera.jump(goal);
    this.#wake();
  }

  // -------------------------------------------------------------- pointer

  #pick(x, y) {
    if (!this.scene) return;
    const { origin, direction } = this.camera.ray(x, y);
    const hit = this.scene.pick(origin, direction, (source) => source && source.kind !== "cell");
    this.onPick(hit ? this.scene.sources[hit.id] : null);
  }

  #centerAt(x, y) {
    const { origin, direction } = this.camera.ray(x, y);
    const hit = this.scene?.pick(origin, direction);
    if (hit) this.camera.glide({ target: origin.map((v, i) => v + hit.t * direction[i]) });
    this.#wake();
  }

  // --------------------------------------------------------------- picture

  // To be called after every change: draws frames until nothing changes.
  #wake() {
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
    if (this.request || document.hidden || this.isLost) return;
    this.lastTime = performance.now();
    this.request = requestAnimationFrame((time) => this.#frame(time));
  }

  #frame(time) {
    this.request = null;
    if (!this.scene || document.hidden || this.isLost || !this.canvas.width) return;
    this.gpu.timer.poll();
    const seconds = Math.min(0.1, Math.max(0, time - this.lastTime) / 1000);
    this.#watch(time - this.lastTime);
    this.lastTime = time;
    if (this.camera.advance(seconds)) {
      if (this.path?.isRunning || this.traced) this.#leaveRest();
      this.still = 0;
    }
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
    this.finish.develop(null, light, { exposure: this.studio.exposure, marks: this.#marks(), ...options });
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
    if (path.pass < FIRST_SAMPLES) return;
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
    const { distance } = this.camera;
    const { radius } = this.scene;
    // Sharp in the front third, and a little soft at the far end.
    const focus = Math.max(0.3 * distance, distance - 0.35 * radius);
    return { focus, aperture: this.choices.depthOfField ? 0.0055 * focus : 0 };
  }

  #marks() {
    if (!this.scene.hasMarks) return null;
    const color = getComputedStyle(this.element).getPropertyValue("--accent").trim() || "#0b5cad";
    return {
      ids: this.raster.screens.ids.texture, primitives: this.raster.primitives, color: hexToRgb(color),
      width: 2.5 * (window.devicePixelRatio || 1),
    };
  }
}

function rendererName(gl) {
  const info = gl.getExtension("WEBGL_debug_renderer_info");
  return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : "";
}
