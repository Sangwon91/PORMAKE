// The 3D view: shows nets, building blocks, structures and scenes of other pages,
// and lets the user turn them. See render/ for how the picture is made.
//
// What this file exports is what other pages can rely on, together with the
// methods and fields of `Viewer` that have a comment with two stars. Everything
// in render/ may change at any time. The Handbook says more, in "The 3D view for
// other pages" of docs/handbook/architecture.md.

import { Background } from "./render/background.js";
import { ALONG_B, ALONG_C, Camera, Controls, LAYER, LAYERS, readAllowed, readPlace, standingOf } from "./render/camera.js";
import { readChoice, readNumber, readObject } from "./render/check.js";
import { readCif, turnUpright } from "./render/cif.js";
import { RATE, takeFilm } from "./render/film.js";
import { Finish } from "./render/finish.js";
import { FlightCamera, cellsAround } from "./render/flight.js";
import { FRAMES_AT_ONCE, Frames, QUALITIES } from "./render/frames.js";
import { Gpu } from "./render/gl.js";
import { hexToRgb, multiply, turnAbout } from "./render/math.js";
import { makeGlb } from "./render/model.js";
import { OwnScene } from "./render/own.js";
import { Painter } from "./render/painter.js";
import { cellPart, crystalParts, elementLook, moleculePart } from "./render/parts.js";
import { drawCrystal } from "./render/pieces.js";
import { LARGEST, takePicture } from "./render/picture.js";
import { spaceOf } from "./render/pores.js";
import { PROBE_DIRECTIONS, Raster } from "./render/raster.js";
import { Ruler } from "./render/ruler.js";
import { MATERIALS, STYLES, blockScene, netScene, structureScene, typeColor } from "./render/scene.js";
import { STUDIOS, makeStudio, readLight, readStudio } from "./render/studio.js";
import { Tools } from "./render/tools.js";

export { Painter, STUDIOS, cellPart, multiply as combineTurns, crystalParts, elementLook, moleculePart, turnAbout, typeColor };

/**
 * What a surface looks like.
 *
 * @typedef {object} Look
 * @property {string|number[]} color "#rrggbb" of paint, or the shares of red,
 *   green and blue light that come back or, for glass, go through
 * @property {"plastic"|"metal"|"glass"|"pane"} [kind] "pane" is for meshes and
 *   nothing else, the others are for spheres and cylinders
 * @property {number} [roughness] from 0, a mirror, to 1
 * @property {number} [coat] how much clear coat there is, from 0 to 1
 * @property {number} [coatRoughness]
 * @property {number} [index] of refraction, from 1 to 3
 */

/**
 * Something that moves as a whole. Lengths are in angstrom. A radius of 0 hides
 * a sphere, with the cylinders that end there.
 *
 * `source` is what a click reports, with `kind`, `part` and `index` added if it
 * has none, and `null` lets clicks through. Meshes are never clicked.
 *
 * @typedef {object} Part
 * @property {string|number} [name] else its place in the list
 * @property {{center: number[], radius: number, look: Look, source?: object|null}[]} [spheres]
 * @property {object[]} [cylinders] `{ between, radius, look, seams, source }` from
 *   the surface of one sphere to that of another, or `{ start, end, radius, … }`.
 *   `between` holds two spheres: numbers of this part, or `[name, number]` of any
 *   part. The cylinder follows both, and has their looks if it has none. `look`
 *   can be a list of two, one for each half. `seams` adds up 1 for a joint at the
 *   start, 2 at the end and 4 in the middle.
 * @property {{points: number[], normals: number[], triangles: number[], look: Look}[]} [meshes]
 *   thin glass: three numbers for each point and normal, three points for each triangle
 * @property {number[]} [turn] see `Viewer.move`, like `shift` and `about`
 * @property {number[]} [shift]
 * @property {number[]} [about]
 * @property {*} [slot] the slot in clicks, and for `markSlots`
 */

// Structures of rods and sheets are repeated, as far as no more atoms result.
const MANY_ATOMS = 6000;
const REPEATS = { rod: [3, 3, 1], sheet: [2, 2, 2] };
const REPEATS_OF_LAYERS = [2, 2, 2];
// Width of the line around what is selected, in pixels of the page.
const MARK_WIDTH = 3;
// Pixels around a pointer in which things are looked for, one circle after the
// other. What is right under it comes first, then what is close to it.
const REACHES = [0, 5, 12];
// Radius in angstrom that a way through the pores needs for the camera.
const LEAST_PASSAGE = 0.8;
// Milliseconds until a view asks again for a graphics processor that the browser
// took away. Every further time takes twice as long, or views would take it from
// each other all the time on a page that has too many of them.
const ASK_AGAIN = 2000;

const NO_MARKS = { selected: [], used: new Map(), missing: new Set() };

// How things look before anybody chooses.
const CHOICES = {
  style: "ball", material: "model", studio: "auto", depthOfField: true, quality: "auto", poreSurface: false, largestSphere: false,
};

function readChoices(changes) {
  readObject(changes, Object.keys(CHOICES), "The choice");
  const known = { style: STYLES, material: MATERIALS, quality: Object.keys(QUALITIES) };
  for (const [key, value] of Object.entries(changes)) {
    if (key === "studio") readStudio(value, ["auto", "transparent", ...Object.keys(STUDIOS)]);
    else readChoice(value, known[key] ?? [true, false], `"${key}"`);
  }
  return changes;
}

export class Viewer {
  /**
   * What the page wants to know. `onPick(source)` is called with what a click
   * hit, or null, and `onRest()` when the picture is finished. `onFrame(seconds)`
   * is called before every frame, with the time since the last one but no more
   * than 0.1, so that nothing jumps after a pause. It may move parts or the
   * camera. Frames follow each other as long as something changes.
   * `onDraw()` is called when `canvas` has a new picture, which not every frame
   * brings. Only until it returns, the picture can be copied, for example with
   * `drawImage`: browsers may empty the canvas after that.
   * `onZoom(factor)` is called instead of coming closer when the wheel, two fingers
   * or a key want the model so many times larger. Then the page does it, with `look`.
   *
   * @type {(function(object|null): void)|null}
   */
  onPick = null;

  /** @type {(function(): void)|null} */
  onRest = null;

  /** @type {(function(number): void)|null} */
  onFrame = null;

  /** @type {(function(): void)|null} */
  onDraw = null;

  /** @type {(function(number): void)|null} */
  onZoom = null;

  #frames = new Frames(this, () => this.#settle());

  #light = null;

  // The views whose table is where this one has it, and the one that this follows.
  #followers = new Set();
  #leader = null;

  // Everything that is added to the page or to other objects ends with this.
  #end = new AbortController();
  #background = new Background();

  /**
   * Adds a view to an element, which gives it its size.
   *
   * @param {HTMLElement} element
   * @param {object} [options] `tools` is an element for the controls below the
   *   view; everything else is as for `choose`
   */
  constructor(element, { tools = null, ...choices } = {}) {
    this.element = element;
    /** The picture. It is another element after the browser lost the first one. */
    this.canvas = this.#makeCanvas();
    this.wait = ASK_AGAIN;
    this.choices = { ...CHOICES, ...readChoices(choices) };
    this.marks = NO_MARKS;
    this.dark = window.matchMedia("(prefers-color-scheme: dark)");
    this.camera = new Camera();
    this.#start();
    element.append(this.canvas);
    this.ruler = new Ruler(element);
    this.controls = new Controls(element, this.camera, {
      moved: () => this.#frames.wake(),
      picked: (x, y) => this.#pick(x, y),
      centered: (x, y) => this.#centerAt(x, y),
      reset: () => this.#reset(),
      zoomed: (factor) => this.#isZoomedByPage(factor),
    });
    const { signal } = this.#end;
    this.dark.addEventListener("change", () => this.choose({}), { signal });
    this.observer = new ResizeObserver(() => this.#frames.resize());
    this.observer.observe(element);
    // The size stays the same when the page is enlarged or gets to another screen.
    window.addEventListener("resize", () => this.#frames.resize(), { signal });
    document.addEventListener("visibilitychange", () => (this.isLost ? this.#askAgain() : this.#frames.go()), { signal });
    element.addEventListener("pointerdown", () => {
      this.wait = ASK_AGAIN;
      this.#askAgain();
    }, { signal });
    element.addEventListener("keydown", ({ key }) => { if (key === "Escape") this.#escape(); }, { signal });
    this.toolbar = tools && new Tools(tools, this);
    this.#frames.resize();
  }

  /**
   * Ends the view and gives back everything it holds. The element is as it was
   * before. Nothing else can be done with the view after that.
   */
  destroy() {
    if (this.isDestroyed) return;
    const error = new DOMException("The 3D view was destroyed.", "AbortError");
    this.isDestroyed = true;
    this.#end.abort(error);
    this.controls.end(error);
    for (const view of [this, ...this.#followers]) view.shareTable(null);
    this.observer.disconnect();
    cancelAnimationFrame(this.request);
    this.request = null;
    clearTimeout(this.asking);
    this.exposure?.abort(error);
    this.path?.stop();
    this.#background.stop(error);
    this.gpu.destroy();
    this.canvas.remove();
    this.ruler.svg.remove();
    this.element.classList.remove("view-measuring");
    this.toolbar?.destroy();
    Object.assign(this, { content: null, scene: null, traced: null, toolbar: null });
    Object.assign(this, { onPick: null, onRest: null, onFrame: null, onDraw: null, onZoom: null });
  }

  #demandAlive() {
    if (this.isDestroyed) throw new Error("The 3D view was destroyed. Make a new one.");
  }

  /** "net", "block", "structure" or "parts", or null as long as there is nothing. */
  get kind() {
    return this.scene?.kind ?? null;
  }

  get isFlying() {
    return Boolean(this.landing);
  }

  // What the controls say about the view.
  message() {
    if (this.isLost) return "The browser took the graphics processor away from this view. Click it to get the picture back.";
    if (this.trouble) return `The browser cannot draw the 3D view. ${this.trouble}`;
    if (this.isFlying) return "The wheel moves on or back, dragging looks around, Escape ends the flight.";
    if (this.isMeasuring) return this.ruler.describe();
    const { crystal, pores, passage, isSearching } = this.content ?? {};
    if (!crystal || !(this.choices.poreSurface || this.choices.largestSphere)) {
      const isPlain = this.path === null && QUALITIES[this.choices.quality].isTraced;
      return isPlain ? "This browser cannot trace rays here, so the picture at rest is no better than the one in motion." : "";
    }
    if (isSearching && !pores) return "Looking for the pores…";
    if (!pores?.sphere) return "";
    const across = `The largest sphere that fits is ${(2 * pores.sphere.radius).toFixed(1)} Å across`;
    if (passage === undefined) return `${across}.`;
    if (!passage) return `${across}. It cannot leave its pore.`;
    return `${across}. The widest way through has a narrowest place of ${(2 * passage.narrowest).toFixed(1)} Å.`;
  }

  #makeCanvas() {
    const { signal } = this.#end;
    const canvas = document.createElement("canvas");
    canvas.className = "view-canvas";
    canvas.setAttribute("role", "img");
    canvas.addEventListener("webglcontextlost", (event) => {
      event.preventDefault(); // or it is never given back
      if (canvas !== this.canvas) return;
      cancelAnimationFrame(this.request);
      this.request = null;
      this.isLost = true;
      this.toolbar?.update();
      this.#askLater();
    }, { signal });
    canvas.addEventListener("webglcontextrestored", () => {
      if (canvas !== this.canvas) return;
      this.#start();
      this.#resume();
    }, { signal });
    return canvas;
  }

  #askLater() {
    clearTimeout(this.asking);
    this.asking = setTimeout(() => this.#askAgain(), this.wait);
    this.wait *= 2;
  }

  // Browsers give only some views a graphics processor and take it from the
  // oldest, WebKit even for views that are gone. They never give that back, but
  // a new canvas gets one. A page that is hidden waits until it is seen.
  #askAgain() {
    if (!this.isLost || document.hidden) return;
    const old = this.canvas;
    const { width, height } = old;
    this.canvas = Object.assign(this.#makeCanvas(), { width, height });
    this.canvas.setAttribute("aria-label", old.getAttribute("aria-label") ?? "");
    try {
      this.#start();
    } catch {
      this.canvas = old;
      this.#askLater();
      return;
    }
    old.replaceWith(this.canvas);
    this.#resume();
  }

  #resume() {
    clearTimeout(this.asking);
    this.isLost = false;
    this.#frames.resize();
    if (this.scene) this.#useScene(this.scene);
    else this.toolbar?.update();
  }

  // Sets up everything that lives in the graphics processor.
  #start() {
    this.gpu = new Gpu(this.canvas);
    this.trouble = "";
    this.raster = new Raster(this.gpu);
    this.finish = new Finish(this.gpu);
    this.path = undefined;
    this.traced = null;
    if (QUALITIES[this.choices.quality].isTraced) this.#frames.preparePath();
    this.#setStudio();
  }

  #setStudio() {
    const { studio } = this.choices;
    const isUsual = studio === "auto" || (this.isFlying && studio === "transparent");
    this.studio = makeStudio(isUsual ? (this.dark.matches ? "dark" : "bright") : studio, { view: this.landing?.view });
    this.raster.setStudio(this.studio);
  }

  // -------------------------------------------------------------- contents

  /**
   * Shows a scene of one's own. The camera frames all of it.
   *
   * @param {Part[]} parts
   * @param {object} [options]
   * @param {number[]} [options.turn] how the scene stands at first
   * @param {string} [options.description] for those who do not see the picture
   */
  showParts(parts, { turn = ALONG_B, description } = {}) {
    this.#demandAlive();
    const scene = new OwnScene(parts, { description });
    this.#show({ home: readPlace({ turn }).turn, make: () => scene });
  }

  /**
   * Moves or changes some of the parts, as often as wanted. The next frame shows
   * it, and when nothing moves any more the picture gets as good as if the parts
   * had been there from the beginning.
   *
   * Every change is `{ part, turn, shift, about, spheres, cylinders }`. A point p of
   * the part goes to about + turn(p - about) + shift, always counted from where
   * `showParts` had it. `spheres` holds `{ index, center, radius, look }` and
   * `cylinders` `{ index, start, end, radius, look }`, with places before the part
   * moved. What is left out stays as it is.
   *
   * @param {object[]} changes if one is wrong, none is made
   */
  move(changes) {
    this.#demandAlive();
    if (this.kind !== "parts") throw new Error("Only what showParts() shows has parts that move.");
    if (!this.scene.move(changes)) return;
    this.exposure?.abort();
    this.isOld = true; // what the graphics processor has
    this.#moveTables();
    if (this.ruler.atoms.length) this.measure(true);
    this.#frames.wake();
  }

  /** The net as `/api/topologies` of the web app describes it. */
  showNet(net) {
    this.marks = NO_MARKS;
    const content = { home: net.periodicity === 2 ? LAYER : ALONG_B };
    content.make = () => netScene(net, { ...this.marks, copies: content.copies });
    this.#show(content);
  }

  /** The building block as `/api/building-blocks` describes it. */
  showBlock(block) {
    this.#show({ home: standingOf(block), make: () => blockScene(block, this.choices) });
  }

  /**
   * The structure in a CIF that PORMAKE wrote. Structures of rods are seen along
   * the rods, which run along c. What a net of rods or sheets looks like takes
   * more than one cell to see.
   *
   * @param {object} structure
   * @param {string} structure.cif
   * @param {"rod"|"sheet"|null} [structure.kind]
   * @param {number[]|null} [structure.owners] the slot of every atom, and nothing
   *   if some of the atoms belong to none
   * @param {number[]} [structure.repeats] cells along each axis
   * @returns {number[]} how many cells are drawn
   */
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

  /**
   * Colors bonds of the structure, each given by the numbers of its atoms in
   * the CIF, for example those that are to be cut.
   */
  markBonds(pairs) {
    this.#demandAlive();
    if (!this.content?.crystal) return;
    this.exposure?.abort();
    this.content.cuts = pairs;
    if (!this.scene.paintBonds(pairs)) return;
    this.raster.updateScene();
    this.#plantTree();
    this.#frames.wake();
  }

  /**
   * Gives everything with the same number the same color, for example the nets
   * or layers of a structure that consists of several. A structure takes a whole
   * number for every atom of its CIF, a net one for every slot, or "part" for a
   * color of each net of several that go through each other. `null` brings the
   * usual colors back, and so does everything that is shown next.
   */
  colorBy(numbers) {
    this.#demandAlive();
    if (!["net", "structure"].includes(this.kind) || (!numbers && !this.content.copies)) return;
    this.content.copies = numbers;
    this.#rebuild();
  }

  /** How many separate nets the net on the screen consists of. */
  get nParts() {
    return this.scene?.nParts ?? 1;
  }

  /** How many hydrogen bonds are drawn, as dashed lines. */
  get nHydrogenBonds() {
    return this.scene?.nHydrogenBonds ?? 0;
  }

  /** Leaves nothing to see. */
  clear() {
    this.#demandAlive();
    this.#land();
    this.measure(false);
    this.exposure?.abort();
    this.path?.stop();
    this.marks = NO_MARKS;
    Object.assign(this, { content: null, scene: null, traced: null });
    this.canvas.setAttribute("aria-label", "Nothing is shown.");
    if (!this.isLost) this.gpu.clear();
    this.#moveTables();
    this.toolbar?.update();
  }

  /**
   * Marks slots: the selected ones by a line around them, and in a net also
   * those with a block of their own by its color, and those that are taken out
   * by leaving only a trace of them.
   */
  markSlots({ selected = [], used = new Map(), missing = new Set() }) {
    this.#demandAlive();
    const isOther = (key, value) => String([...this.marks[key]]) !== String([...value]);
    const isChanged = this.scene?.kind === "net" && (isOther("used", used) || isOther("missing", missing));
    this.marks = { selected, used, missing };
    if (!this.scene) return;
    if (isChanged) this.#rebuild();
    else this.#drawMarks();
  }

  /**
   * Changes some of the choices for how things look; `choices` holds all of them.
   *
   * @param {object} changes
   * @param {"ball"|"stick"|"space"|"polyhedra"} [changes.style] not for parts,
   *   like `material`
   * @param {"model"|"glass"|"matte"} [changes.material]
   * @param {string|object} [changes.studio] "auto" for bright or dark like the
   *   page, "bright", "dark", "transparent" or an object like those in `STUDIOS`
   * @param {"auto"|"fast"|"best"|"sharp"} [changes.quality] "auto" and "best" trace
   *   rays when nothing moves. In motion they have as many pixels as there is time
   *   for, and at least one for each of the page unless it would stand still.
   *   "sharp" traces no rays, but has all pixels in motion, too, and is made for
   *   small pictures
   * @param {boolean} [changes.depthOfField]
   * @param {boolean} [changes.poreSurface] of structures
   * @param {boolean} [changes.largestSphere] that fits into a structure
   */
  choose(changes) {
    this.#demandAlive();
    const before = this.choices;
    this.choices = { ...before, ...readChoices(changes) };
    this.exposure?.abort();
    const isChanged = (...keys) => keys.some((key) => before[key] !== this.choices[key]);
    if (QUALITIES[this.choices.quality].isTraced && !this.isLost) this.#frames.preparePath();
    this.#setStudio();
    const isFixed = this.kind === "parts";
    if (isChanged("style", "material", "poreSurface", "largestSphere") && this.scene && !isFixed) this.#rebuild();
    else if (this.scene) this.#plantTree();
    this.toolbar?.update();
    this.#frames.wake();
  }

  /** Whether clicks on atoms measure distances and angles instead of reporting them. */
  measure(isOn) {
    this.#demandAlive();
    this.isMeasuring = isOn;
    this.element.classList.toggle("view-measuring", isOn);
    this.ruler.clear();
    this.toolbar?.update();
  }

  /** Starts or ends a flight through the pores of a structure. */
  async fly(isOn) {
    this.#demandAlive();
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

  /**
   * A PNG of what is seen, by path tracing. `report` is told which share of the
   * work is done, and `signal` can end it.
   *
   * @returns {Promise<Blob>}
   */
  picture({
    width = this.canvas.width, height = this.canvas.height, transparent = false, samples, report = () => {}, signal = null,
  } = {}) {
    return this.#expose({ width, height, signal }, async (exposure) => {
      this.#frames.preparePath();
      const isTraced = this.#frames.canTrace() && !this.isFlying;
      const { gpu, raster, path, finish, scene } = this;
      const studio = transparent ? makeStudio("transparent") : this.studio;
      if (isTraced && !raster.tree) {
        const tree = await this.#background.compute("tree", scene.solids());
        exposure.throwIfAborted();
        if (!raster.tree) raster.setTree(tree);
      }
      if (transparent) raster.setStudio(studio);
      if (!raster.shadowAxes) {
        raster.resize(this.canvas.width, this.canvas.height);
        raster.render(this.#frames.view());
      }
      const camera = this.#cameraFor(width / height);
      const stage = { gpu, raster, path: isTraced ? path : null, finish, scene, camera, studio, lens: this.#frames.lens() };
      return takePicture(stage, { width, height, samples, noise: 0.02, report, signal: exposure });
    });
  }

  /**
   * An MP4: the model turns round once, or the camera flies through the pores once.
   *
   * @returns {Promise<Blob>}
   */
  film({ width = this.canvas.width, height = this.canvas.height, report = () => {}, signal = null } = {}) {
    const size = { width: 2 * Math.round(width / 2), height: 2 * Math.round(height / 2) };
    return this.#expose({ ...size, signal }, (exposure) => {
      Object.assign(this.canvas, size);
      const { gpu, raster, finish, scene, studio } = this;
      const camera = this.isFlying ? this.camera : this.#cameraFor(size.width / size.height);
      const stage = { gpu, raster, finish, scene, studio, camera, lens: this.#frames.lens() };
      return takeFilm(stage, { ...camera.film(RATE), report, signal: exposure });
    });
  }

  /** The model as a GLB file for other programs. @returns {Blob} */
  model() {
    this.#demandAlive();
    if (!this.scene) throw new Error("There is nothing to save.");
    return makeGlb(this.scene, this.isFlying ? this.landing.camera.turn : this.camera.turn);
  }

  // The camera for a picture of another shape, on which nothing is cut off
  // that is seen now.
  #cameraFor(aspect) {
    const camera = Object.assign(new Camera(), this.camera, { aspect, goal: null });
    const wider = Math.max(1, this.camera.aspect / aspect);
    camera.tan *= wider;
    camera.offset = camera.offset.map((v) => v / wider); // it is as many angstrom as before
    return camera;
  }

  // Does something that needs the graphics processor for itself, and returns
  // to the view.
  async #expose({ width, height, signal }, act) {
    this.#demandAlive();
    if (!this.scene) throw new Error("There is nothing to take a picture of.");
    if (this.exposure) throw new Error("Another picture is still being taken.");
    const most = Math.min(LARGEST, this.gpu.maxSize);
    if (![width, height].every((v) => Number.isInteger(v) && v >= 16 && v <= most)) {
      throw new Error(`Pictures have 16 to ${most} pixels along each side.`);
    }
    this.exposure = new AbortController();
    this.#settle();
    const stop = () => this.exposure?.abort();
    signal?.addEventListener("abort", stop);
    try {
      signal?.throwIfAborted();
      return await act(this.exposure.signal);
    } finally {
      signal?.removeEventListener("abort", stop);
      this.exposure = null;
      if (!this.isDestroyed) this.#leaveExposure();
    }
  }

  #leaveExposure() {
    if (!this.isLost) this.raster.setStudio(this.studio);
    this.traced = null;
    this.#frames.resize();
    this.#frames.wake();
  }

  #show(content) {
    this.#demandAlive();
    const scene = content.make(); // before anything changes, as it may fail
    this.#askAgain();
    this.#land();
    this.ruler.clear();
    this.#light = null;
    this.content = content;
    this.#useScene(scene);
    this.raster.lastView = null; // nothing of what was there before
    this.fit();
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
    this.#findPassage(content).then(() => this.toolbar?.update()).catch(this.#ignoreEnd);
    try {
      await content.search;
    } catch (error) {
      this.#ignoreEnd(error);
      return;
    }
    if (content === this.content && !this.isFlying) this.#rebuild();
  }

  // Nobody waits for what is calculated for a view that is gone.
  #ignoreEnd = (error) => {
    if (!this.isDestroyed) throw error;
  };

  // `content.search` ends when the pores are known, the result of this
  // function when the way through them is known, too.
  #findPassage(content) {
    if (!content.isSearching) {
      content.isSearching = true;
      const space = spaceOf(content.crystal);
      content.search = this.#background.compute("pores", space).then((pores) => { content.pores = pores; });
      content.found = content.search
        .then(() => content.pores.sphere && this.#background.compute("passage", { ...space, center: content.pores.sphere.center }))
        .then((passage) => { content.passage = passage; });
      this.toolbar?.update();
    }
    return content.found;
  }

  #useScene(scene) {
    this.exposure?.abort();
    this.scene = scene;
    this.isOld = false;
    if (this.content.cuts?.length) scene.paintBonds(this.content.cuts);
    this.#mark();
    this.raster.setScene(scene, this.#light);
    this.path?.stop();
    this.#moveTables();
    this.#plantTree();
    this.patience = 1; // it may be faster than what was there before
    this.controls.limits = [0.5, 12 * scene.radius];
    this.canvas.setAttribute("aria-label", scene.describe());
    this.toolbar?.update();
    this.#frames.wake();
  }

  // Path tracing and glass need to find what a ray meets. A tree that is ready
  // after something moved is of no use any more.
  async #plantTree() {
    const { scene, raster } = this;
    if (raster.tree || !(scene.hasGlass || this.#frames.isTraced)) return;
    const { revision } = scene;
    const isCurrent = () => scene === this.scene && raster === this.raster && revision === scene.revision && !this.isLost;
    if (this.planting?.isCurrent()) return;
    const planting = { isCurrent };
    this.planting = planting;
    try {
      const tree = await this.#background.compute("tree", scene.solids());
      if (!isCurrent() || raster.tree) return;
      raster.setTree(tree);
      if (scene.hasGlass) this.#frames.wake();
    } catch (error) {
      this.#ignoreEnd(error);
    } finally {
      if (this.planting === planting) this.planting = null;
      this.#frames.go();
    }
  }

  // Parts that moved are at rest: from here on, the scene is like a new one.
  #settle() {
    if (!this.scene?.isRough || this.isLost) return;
    this.scene.settle();
    this.raster.setScene(this.scene, this.#light);
    this.isOld = false;
    // At once, as the picture is there already and would become darker.
    this.raster.probe(PROBE_DIRECTIONS);
    this.controls.limits = [0.5, 12 * this.scene.radius];
    this.#plantTree();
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
    this.#frames.go();
  }

  /**
   * Moves the camera; what is left out stays as it is, also when it is just
   * turning or gliding. So a page can place the model in every frame while a hand
   * turns it. `camera` holds the same numbers of now, and `camera.project(point)`
   * tells where a point appears: x and y from -1 to 1, to the right and up, and how
   * far away it is.
   *
   * @param {object} place
   * @param {number[]} [place.turn] of the model, as a quaternion [x, y, z, w]
   * @param {number[]} [place.target] the point of the model that stays at its place in
   *   the picture when the model turns or comes closer
   * @param {number[]} [place.offset] this place, to the right and up from the middle,
   *   in halves of the height of the picture. It is [0, 0] until it is given
   * @param {number} [place.distance] from there, in angstrom
   * @param {number} [place.elevation] of the camera above the table, in radians
   * @param {{isGliding?: boolean}} [options] whether it takes a moment
   */
  look(place, { isGliding = false } = {}) {
    this.#demandAlive();
    const { elevation = this.camera.elevation, ...goal } = readPlace(place);
    if (this.isFlying) throw new Error("The camera flies through the pores and cannot be moved.");
    const { camera } = this;
    const isNew = (key) => String(goal[key]) !== String(camera[key]);
    const isTurning = goal.turn && Math.hypot(...camera.spin) > 0;
    if (elevation === camera.elevation && !camera.goal && !isTurning && !Object.keys(goal).some(isNew)) return;
    camera.elevation = elevation;
    if (isGliding && !this.controls.isReduced) camera.glide(goal);
    else camera.jump(goal);
    this.#frames.wake();
  }

  /**
   * Fits the lamps and shadows to a sphere, leaving the camera and table in
   * place. Shadows fade to nothing at the edge. A new scene or null lights
   * the whole scene again. Moving parts keeps the sphere.
   *
   * @param {{center: number[], radius: number}|null} sphere in the coordinates
   *   of the target of `look`, with a positive radius in angstrom
   */
  light(sphere) {
    this.#demandAlive();
    const next = readLight(sphere);
    const before = this.#light;
    if (next === before || (next?.radius === before?.radius && next.center.every((v, i) => v === before.center[i]))) return;
    this.#light = next;
    this.raster.light = next;
    this.#frames.wake();
  }

  /**
   * Says what hands, the wheel and keys can do with the model; `allowed` holds all of
   * it, and at first everything is true. What they cannot do is left to the page: it
   * scrolls with the wheel, for example, and is enlarged by two fingers.
   *
   * @param {object} changes
   * @param {boolean} [changes.turn] with one finger, the mouse or the arrows
   * @param {boolean} [changes.roll] with two fingers that turn
   * @param {boolean} [changes.pan] with two fingers, the right button, or Shift and the
   *   mouse or arrows
   * @param {boolean} [changes.zoom] with two fingers, the wheel, + and -
   * @param {boolean|function(Event): boolean} [changes.wheel] whether the wheel, or two
   *   fingers on a trackpad, are for the model, for example only at some places
   * @param {boolean} [changes.center] by a double click on what is to be in the middle
   */
  allow(changes) {
    this.#demandAlive();
    this.controls.allow(readAllowed(changes));
  }

  get allowed() {
    return { ...this.controls.allowed };
  }

  // The key 0. It moves only what hands could have moved.
  #reset() {
    if (!this.scene || this.isFlying) return;
    const { turn, pan, center, zoom } = this.controls.allowed;
    const goal = this.camera.fit(this.scene, { turn: this.content.home });
    const isMoved = { turn, target: pan || center, distance: zoom && !this.onZoom };
    this.look(Object.fromEntries(Object.entries(goal).filter(([key]) => isMoved[key])), { isGliding: true });
  }

  #isZoomedByPage(factor) {
    if (!this.onZoom || this.isFlying) return false;
    this.onZoom(factor);
    return true;
  }

  /**
   * Puts the table where another view has it, right below what that one shows. Two
   * pictures on top of each other have one table then, although one of them shows
   * less. Both have to look from the same place.
   *
   * @param {Viewer|null} other null for a table of its own again
   */
  shareTable(other) {
    if (other !== null && (!(other instanceof Viewer) || other === this)) throw new Error("A table can be shared with another view, or null.");
    other?.#demandAlive();
    this.#leader?.#followers.delete(this);
    this.#leader = other;
    other?.#followers.add(this);
    (this.landing ?? this).camera.ground = other && (() => other.scene);
    if (!this.isDestroyed) this.#frames.wake();
  }

  // Views that rest do not see for themselves that the table has moved.
  #moveTables() {
    for (const view of this.#followers) view.#frames.wake();
  }

  /**
   * Frames everything that is shown. With an `offset`, as much of the picture is used
   * as there is around that place.
   *
   * @param {{turn?: number[], isGliding?: boolean}} [options] `turn` is that of the
   *   first moment if it is not given
   */
  fit({ turn = this.content?.home, isGliding = false } = {}) {
    this.#demandAlive();
    if (!this.scene || this.isFlying) return;
    const goal = this.camera.fit(this.scene, { turn: readPlace({ turn }).turn });
    if (isGliding && !this.controls.isReduced) this.camera.glide(goal);
    else this.camera.jump(goal);
    this.#frames.wake();
  }

  // -------------------------------------------------------------- pointer

  /**
   * What is at a point of the page, such as that of a pointer event, or up to 12
   * pixels beside it, or null. It is the same as `onPick` would get.
   *
   * @param {number} clientX
   * @param {number} clientY
   * @returns {object|null}
   */
  pick(clientX, clientY) {
    this.#demandAlive();
    const { left, top, width, height } = this.element.getBoundingClientRect();
    const [x, y] = [(2 * (clientX - left)) / width - 1, 1 - (2 * (clientY - top)) / height];
    return Math.max(Math.abs(x), Math.abs(y)) <= 1 ? this.#find(x, y, ({ kind }) => kind !== "cell")?.source ?? null : null;
  }

  // What is wanted there, or else close to it, and where that is.
  #find(x, y, isWanted) {
    if (!this.scene) return null;
    const { origin, direction } = this.camera.ray(x, y);
    let hit = null;
    for (const reach of REACHES) {
      const spread = (2 * reach * this.camera.tan) / this.element.clientHeight;
      hit ??= this.scene.pick(origin, direction, (source) => source && isWanted(source), spread);
    }
    return hit && { source: this.scene.sources[hit.id], position: [...this.scene.primitives.subarray(12 * hit.id, 12 * hit.id + 3)] };
  }

  #pick(x, y) {
    if (!this.scene) return;
    if (!this.isMeasuring) {
      this.onPick?.(this.#find(x, y, ({ kind }) => kind !== "cell")?.source ?? null);
      return;
    }
    const hit = this.#find(x, y, ({ kind }) => kind === "atom");
    if (hit) this.ruler.add({ position: hit.position, ...hit.source });
    else this.ruler.clear();
    this.ruler.draw(this.camera);
    this.toolbar?.update();
  }

  #centerAt(x, y) {
    if (this.isMeasuring) return;
    const { origin, direction } = this.camera.ray(x, y);
    const hit = this.scene?.pick(origin, direction);
    if (hit) this.camera.glide({ target: origin.map((v, i) => v + hit.t * direction[i]) });
    this.#frames.wake();
  }

  // --------------------------------------------------------------- picture

  /**
   * Draws several frames of the picture at once, without waiting for the screen,
   * which shows the last one. The usual number finishes the picture, except for
   * path tracing. A page with many small views does not have to wait
   * for a frame of the screen for each frame of each view. `onDraw` is called once,
   * for the last picture.
   *
   * @param {number} [count]
   */
  drawNow(count = FRAMES_AT_ONCE) {
    this.#demandAlive();
    readNumber(count, "The number of frames", { low: 1 });
    if (this.isDrawing || this.exposure) return;
    this.#frames.drawNow(count);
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
