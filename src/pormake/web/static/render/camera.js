// Where the camera is and how the pointer, fingers and keys move it.
//
// The camera and the light stay in the studio; what turns is the model, which
// always lies on the table with its lowest point.

import { demand, readNumber, readObject, readPoint, readSpot, readTurn } from "./check.js";
import { HIDDEN } from "./scene.js";
import {
  add, clamp, conjugate, cross, dot, fromAxes, interpolate, multiply, multiplyMatrices, normalize, perspective, principalAxes, rotate, scale, subtract,
  turnAbout, viewMatrix,
} from "./math.js";

const HALF_ANGLE = (14 * Math.PI) / 180; // a long lens, as for products
const TURN_SECONDS = 10; // of the model in a film
const FRICTION = 0.22; // seconds until a turn has lost two thirds of its speed
const EASE = 0.09; // seconds that zooming and keys take to catch up

const DEGREE = Math.PI / 180;
// Look along b with c upright, or along c, and a little from the side. The model
// stands flat on the table, and the camera is above it.
export const ASIDE = turnAbout([0, 1, 0], 18 * DEGREE);
export const ALONG_B = multiply(ASIDE, turnAbout([1, 0, 0], -90 * DEGREE));
export const ALONG_C = turnAbout([0, 1, 0], 6 * DEGREE);

// Layers lean toward the camera: one of them a lot, so that its meshes can be
// seen, and several a little, so that the gaps between them can be seen, too.
export const LAYER = multiply(turnAbout([1, 0, 0], 32 * DEGREE), ALONG_B);
export const LAYERS = multiply(turnAbout([1, 0, 0], 16 * DEGREE), ALONG_B);

// Blocks this much thinner than long show their broad side.
const FLAT = 0.35;

// How a building block stands before anybody turns it. Rods and sheets go on
// along the axes of their cell.
export function standingOf({ atoms, open_bonds: openBonds }) {
  if (openBonds?.length || !atoms.length) return ALONG_B;
  const { axes: [long, broad], spreads } = principalAxes(atoms.map(([, ...position]) => position));
  if (spreads[2] > FLAT * spreads[0]) return ALONG_B;
  // The same end is up and on the right, whatever the calculation gives.
  const [right, up] = [long, broad].map((axis) => (axis.reduce((a, b) => a + b) < -1e-6 ? axis.map((v) => -v) : axis));
  return multiply(ASIDE, fromAxes(right, up, cross(right, up)));
}

// Where another page wants the camera to be: what is not given is left out.
export function readPlace(place) {
  const what = "The place of the camera";
  readObject(place, ["turn", "target", "distance", "elevation", "offset"], what);
  const readers = {
    turn: (value) => readTurn(value, "The turn"),
    target: (value) => readPoint(value, "The target"),
    distance: (value) => readNumber(value, "The distance", { low: 0.5 }),
    elevation: (value) => readNumber(value, "The elevation", { low: 0, high: Math.PI / 2 }),
    offset: (value) => readSpot(value, "The offset"),
  };
  return Object.fromEntries(Object.entries(place).filter(([, value]) => value !== undefined).map(([key, value]) => [key, readers[key](value)]));
}

// What hands can do, see `Viewer.allow`.
const ALL = { turn: true, roll: true, pan: true, zoom: true, wheel: true, center: true };

export function readAllowed(changes) {
  readObject(changes, Object.keys(ALL), "What is allowed");
  for (const [key, value] of Object.entries(changes)) {
    const isRight = typeof value === "boolean" || (key === "wheel" && typeof value === "function");
    demand(isRight, `"${key}" must be true or false${key === "wheel" ? ", or a function that tells it" : ""}.`);
  }
  return changes;
}

export class Camera {
  constructor() {
    this.turn = [0, 0, 0, 1]; // from the model to the studio
    this.target = [0, 0, 0]; // point of the model that stays where it is in the picture
    this.offset = [0, 0]; // of it from the middle of the picture, in halves of its height
    this.distance = 10;
    this.elevation = 0.23; // of the camera above the table, in radians
    this.tan = Math.tan(HALF_ANGLE);
    this.spin = [0, 0]; // speed of turning about x and y, radians per second
    this.goal = null; // turn, target, distance and offset to glide to
    this.aspect = 1;
    this.ground = null; // returns the scene that the table is below, if it is another one
  }

  // Directions of the camera in the studio.
  get studioAxes() {
    const [s, c] = [Math.sin(this.elevation), Math.cos(this.elevation)];
    return { right: [1, 0, 0], up: [0, c, -s], back: [0, s, c] };
  }

  // The point of the model in the middle of the picture.
  #middle() {
    const inverse = conjugate(this.turn);
    const { right, up } = this.studioAxes;
    const [x, y] = this.offset.map((v) => v * this.distance * this.tan);
    return subtract(this.target, rotate(inverse, add(scale(right, x), scale(up, y))));
  }

  // Everything that the shaders need, in the coordinates of the model.
  view(scene, { hasTable = true, shift = [0, 0] } = {}) {
    const inverse = conjugate(this.turn);
    const { right, up, back } = this.studioAxes;
    const axes = { right: rotate(inverse, right), up: rotate(inverse, up), back: rotate(inverse, back) };
    const middle = this.#middle();
    const eye = add(middle, scale(axes.back, this.distance));
    const ground = this.ground?.() ?? scene;
    const tan = [this.tan * this.aspect, this.tan];
    const reach = Math.abs(dot(subtract(eye, scene.center), axes.back));
    const near = Math.max(0.05, 0.6 * (reach - scene.radius));
    const far = reach + 3 * Math.max(scene.radius, ground.radius) + 10;
    const skyward = rotate(inverse, [0, 1, 0]);
    const height = hasTable ? this.#lowest(ground, skyward) : 0;
    const matrix = viewMatrix(eye, axes.right, axes.up, axes.back);
    return {
      ...axes,
      eye,
      tan,
      shift,
      near,
      far,
      studio: [0, 1, 2].flatMap((k) => rotate(this.turn, [0, 1, 2].map((i) => Number(i === k)))),
      skyward,
      height,
      projection: multiplyMatrices(perspective(tan[0], tan[1], near, far, shift), matrix),
      steady: multiplyMatrices(perspective(tan[0], tan[1], near, far), matrix),
      turn: this.turn,
      middle,
    };
  }

  // How far along a direction the model begins.
  #lowest({ primitives, nSpheres, count, corners = [] }, [x, y, z]) {
    let lowest = Infinity;
    for (let i = 0; i < count; i += 1) {
      const at = 12 * i;
      if (primitives[at + 3] <= HIDDEN) continue;
      const a = primitives[at] * x + primitives[at + 1] * y + primitives[at + 2] * z;
      const b = i < nSpheres ? a : primitives[at + 4] * x + primitives[at + 5] * y + primitives[at + 6] * z;
      lowest = Math.min(lowest, Math.min(a, b) - primitives[at + 3]);
    }
    for (let at = 0; at < corners.length; at += 3) {
      lowest = Math.min(lowest, corners[at] * x + corners[at + 1] * y + corners[at + 2] * z);
    }
    return Number.isFinite(lowest) ? lowest : 0;
  }

  // The ray through a point of the picture, from (-1, -1) to (1, 1).
  ray(x, y) {
    const inverse = conjugate(this.turn);
    const { right, up, back } = this.studioAxes;
    const inStudio = add(add(scale(right, x * this.tan * this.aspect), scale(up, y * this.tan)), scale(back, -1));
    const direction = rotate(inverse, inStudio);
    const length = Math.hypot(...direction);
    return { origin: add(this.#middle(), scale(rotate(inverse, back), this.distance)), direction: scale(direction, 1 / length) };
  }

  // Where a point appears, from (-1, -1) to (1, 1), and its depth.
  project(point) {
    const { right, up, back } = this.studioAxes;
    const p = rotate(this.turn, subtract(point, this.#middle()));
    const depth = this.distance - dot(p, back);
    return [dot(p, right) / (depth * this.tan * this.aspect), dot(p, up) / (depth * this.tan), depth];
  }

  // The target and distance that fill the picture with the scene, or as much of it
  // as there is around the place of the target.
  fit({ primitives, nSpheres, count, center, corners = [] }, { margin = 1.12, turn = this.turn } = {}) {
    const { right, up, back } = this.studioAxes;
    const [r, u, b] = [right, up, back].map((axis) => rotate(conjugate(turn), axis));
    // Shifting the camera sideways changes which points touch the border, so
    // a few rounds are needed.
    let target = center;
    let distance = 1;
    const { offset } = this;
    const space = [this.aspect, 1].map((v, k) => Math.max(0.1, v - Math.abs(offset[k])) / margin);
    const tan = space.map((v) => v * this.tan);
    for (let round = 0; round < 6; round += 1) {
      const sides = [[-Infinity, -Infinity], [-Infinity, -Infinity]];
      const include = (point, radius) => {
        const f = subtract(point, target);
        const z = dot(f, b) + radius;
        [r, u].forEach((axis, k) => {
          const x = dot(f, axis);
          const slant = offset[k] / space[k]; // the camera looks past the target
          sides[k][0] = Math.max(sides[k][0], (x + radius) / tan[k] + (1 + slant) * z);
          sides[k][1] = Math.max(sides[k][1], (radius - x) / tan[k] + (1 - slant) * z);
        });
      };
      for (let i = 0; i < count; i += 1) {
        const radius = primitives[12 * i + 3];
        if (radius <= HIDDEN) continue;
        for (const at of i < nSpheres ? [12 * i] : [12 * i, 12 * i + 4]) {
          include([primitives[at], primitives[at + 1], primitives[at + 2]], radius);
        }
      }
      for (let at = 0; at < corners.length; at += 3) include([corners[at], corners[at + 1], corners[at + 2]], 0);
      if (!Number.isFinite(sides[0][0])) return { target, distance: 10, turn }; // nothing to see
      distance = Math.max(...sides.flat());
      const move = sides.map(([high, low], k) => ((high - low) / 2) * tan[k]);
      target = add(target, add(scale(r, move[0]), scale(u, move[1])));
    }
    return { target, distance: Math.max(distance, 1), turn };
  }

  // At once. What the goal does not name goes on turning or gliding.
  jump(goal) {
    Object.assign(this, goal);
    if (goal.turn) this.spin = [0, 0];
    this.goal &&= { ...this.goal, ...goal };
  }

  glide(goal) {
    const { turn, target, distance, offset } = this;
    // While the model swings, no turn is its goal.
    const isSwinging = !goal.turn && !this.goal?.turn && Math.hypot(...this.spin) > 0;
    this.goal = { turn: isSwinging ? null : turn, target, distance, offset, ...this.goal, ...goal };
    if (goal.turn) this.spin = [0, 0];
  }

  // Turns by angles about the horizontal and the upright axis of the studio.
  rotateBy(aboutX, aboutY) {
    this.goal = this.goal && { ...this.goal, turn: null };
    this.turn = this.#turned(this.turn, aboutX, aboutY);
  }

  #turned(turn, aboutX, aboutY) {
    return normalize(multiply(turnAbout([1, 0, 0], aboutX), multiply(turnAbout([0, 1, 0], aboutY), turn)));
  }

  stepBy(aboutX, aboutY) {
    this.glide({ turn: this.#turned(this.goal?.turn ?? this.turn, aboutX, aboutY) });
  }

  rollBy(angle) {
    this.turn = normalize(multiply(turnAbout(this.studioAxes.back, angle), this.turn));
  }

  // Moves the model with the pointer; in halves of the height of the picture.
  panBy(x, y) {
    const inverse = conjugate(this.turn);
    const { right, up } = this.studioAxes;
    const move = add(scale(rotate(inverse, right), -x), scale(rotate(inverse, up), -y));
    const target = add(this.target, scale(move, this.distance * this.tan));
    if (this.goal?.target) this.goal = { ...this.goal, target };
    this.target = target;
  }

  // One turn of the model as a film: the number of frames, and a function that
  // goes to one of them.
  film(rate) {
    const { turn } = this;
    const nFrames = TURN_SECONDS * rate;
    return { nFrames, place: (i) => { this.turn = this.#turned(turn, 0, (2 * Math.PI * i) / nFrames); } };
  }

  // At once, between two fingers.
  scaleBy(factor, limits) {
    this.distance = clamp(this.distance / factor, ...limits);
    this.goal = null;
  }

  zoomBy(factor, limits) {
    const distance = clamp((this.goal?.distance ?? this.distance) / factor, ...limits);
    this.glide({ distance });
  }

  // Moves on by some seconds. Returns whether anything changed.
  advance(seconds) {
    let isMoving = false;
    const speed = Math.hypot(...this.spin);
    if (speed > 0) {
      this.turn = this.#turned(this.turn, this.spin[0] * seconds, this.spin[1] * seconds);
      const slower = Math.exp(-seconds / FRICTION);
      this.spin = speed * slower < 0.02 ? [0, 0] : this.spin.map((v) => v * slower);
      isMoving = true;
    }
    if (this.goal) {
      const share = 1 - Math.exp(-seconds / EASE);
      const { turn, target, distance, offset } = this.goal;
      if (turn) this.turn = interpolate(this.turn, turn, share);
      this.target = this.target.map((v, i) => v + share * (target[i] - v));
      this.offset = this.offset.map((v, i) => v + share * (offset[i] - v));
      this.distance *= (distance / this.distance) ** share;
      const isThere = (!turn || Math.abs(turn.reduce((sum, v, i) => sum + v * this.turn[i], 0)) > 1 - 1e-7)
        && Math.hypot(...subtract(this.target, target)) < 2e-4 * this.distance
        && Math.abs(this.distance / distance - 1) < 2e-4
        && this.offset.every((v, i) => Math.abs(v - offset[i]) < 1e-4);
      if (isThere) {
        Object.assign(this, { turn: turn ?? this.turn, target, distance, offset, goal: null });
      }
      isMoving = true;
    }
    return isMoving;
  }
}

// Connects a camera with an element. `actions` holds what the page wants to
// know: `moved()`, `picked(x, y)`, `centered(x, y)`, `reset()`, and `zoomed(factor)`,
// which returns whether the page does it. What `allowed` forbids is left to the
// page: nobody hears of it here, and the browser does with it what it usually does.
export class Controls {
  constructor(element, camera, actions) {
    Object.assign(this, { element, camera, actions });
    this.pointers = new Map();
    this.limits = [1, 1000];
    this.allow(ALL);
    this.stop = new AbortController();
    const { signal } = this.stop;
    const on = (type, handler, options = {}) => element.addEventListener(type, handler, { signal, ...options });
    on("pointerdown", (event) => this.#down(event));
    on("pointermove", (event) => this.#move(event));
    on("pointerup", (event) => this.#up(event));
    on("pointercancel", (event) => this.#up(event, true));
    on("wheel", (event) => this.#wheel(event), { passive: false });
    // Safari on a Mac tells of two fingers on the trackpad only by these, and
    // else enlarges the whole page. On a touch screen, the pointers tell it.
    on("gesturestart", (event) => this.#gesture(event), { passive: false });
    on("gesturechange", (event) => this.#gesture(event), { passive: false });
    on("dblclick", (event) => { if (this.allowed.center) actions.centered(...this.#place(event)); });
    on("contextmenu", (event) => { if (this.allowed.pan) event.preventDefault(); });
    on("keydown", (event) => this.#key(event));
  }

  allow(changes) {
    this.allowed = { ...this.allowed, ...changes };
    const { turn, roll, pan, zoom } = this.allowed;
    this.element.classList.toggle("view-no-finger", !turn);
    this.element.classList.toggle("view-no-fingers", !(roll || pan || zoom));
  }

  // Takes away the classes that `allow` gave.
  end(reason) {
    this.stop.abort(reason);
    this.element.classList.remove("view-no-finger", "view-no-fingers");
  }

  get isReduced() {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  #place({ clientX, clientY }) {
    const { left, top, width, height } = this.element.getBoundingClientRect();
    return [(2 * (clientX - left)) / width - 1, 1 - (2 * (clientY - top)) / height];
  }

  #down(event) {
    if (event.target.closest("button, a, input, select")) return;
    this.element.setPointerCapture(event.pointerId);
    this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    Object.assign(this.camera, { spin: [0, 0], isHeld: true });
    this.travel = this.pointers.size > 1 ? Infinity : 0;
    this.lastMove = event.timeStamp;
    this.speed = [0, 0];
  }

  #move(event) {
    const pointer = this.pointers.get(event.pointerId);
    if (!pointer) return;
    const [dx, dy] = [event.clientX - pointer.x, event.clientY - pointer.y];
    const before = [...this.pointers.values()].map((p) => ({ ...p }));
    Object.assign(pointer, { x: event.clientX, y: event.clientY });
    this.travel += Math.hypot(dx, dy);
    if (this.travel < 4) return;
    const height = this.element.clientHeight;
    if (this.pointers.size === 2) {
      this.#pinch(before, [...this.pointers.values()], height);
    } else if (event.shiftKey || event.buttons & 6) {
      if (!this.allowed.pan) return;
      this.camera.panBy((2 * dx) / height, (-2 * dy) / height);
    } else {
      if (!this.allowed.turn) return;
      const angles = [(dy / height) * 3.4, (dx / height) * 3.4];
      this.camera.rotateBy(...angles);
      const seconds = Math.max(0.001, (event.timeStamp - this.lastMove) / 1000);
      this.speed = this.speed.map((v, i) => 0.6 * v + 0.4 * (angles[i] / seconds));
    }
    this.lastMove = event.timeStamp;
    this.actions.moved();
  }

  #pinch([a, b], [c, d], height) {
    const [before, after] = [[b.x - a.x, b.y - a.y], [d.x - c.x, d.y - c.y]];
    this.#scale(Math.hypot(...after) / Math.max(1, Math.hypot(...before)));
    this.#roll(Math.atan2(before[1], before[0]) - Math.atan2(after[1], after[0]));
    if (this.allowed.pan) this.camera.panBy((c.x + d.x - a.x - b.x) / height, -(c.y + d.y - a.y - b.y) / height);
  }

  #scale(factor) {
    if (this.allowed.zoom && !this.actions.zoomed(factor)) this.camera.scaleBy(factor, this.limits);
  }

  #zoom(factor) {
    if (!this.actions.zoomed(factor)) this.camera.zoomBy(factor, this.limits);
  }

  #roll(angle) {
    if (this.allowed.roll) this.camera.rollBy(angle);
  }

  // Whether the wheel, or two fingers beside the screen, are for the model.
  #isWheelHere(event) {
    const { wheel } = this.allowed;
    return typeof wheel === "function" ? Boolean(wheel(event)) : wheel;
  }

  #gesture(event) {
    if (!this.pointers.size && !((this.allowed.zoom || this.allowed.roll) && this.#isWheelHere(event))) return;
    event.preventDefault();
    const { scale = 1, rotation = 0 } = event;
    const last = event.type === "gesturestart" || !this.gesture ? { scale: 1, rotation: 0 } : this.gesture;
    this.gesture = { scale, rotation };
    if (this.pointers.size) return;
    this.#scale(scale / last.scale);
    this.#roll(((last.rotation - rotation) * Math.PI) / 180);
    this.actions.moved();
  }

  #up(event, isCanceled = false) {
    const isKnown = this.pointers.delete(event.pointerId);
    this.camera.isHeld = this.pointers.size > 0;
    if (!isKnown || isCanceled) return;
    if (this.travel < 4) {
      this.actions.picked(...this.#place(event));
    } else if (event.timeStamp - this.lastMove < 60 && !this.isReduced && !event.shiftKey && this.pointers.size === 0) {
      this.camera.spin = this.speed.map((v) => clamp(v, -8, 8));
      this.actions.moved();
    }
    this.travel = Infinity;
  }

  #wheel(event) {
    if (!this.allowed.zoom || !this.#isWheelHere(event)) return;
    event.preventDefault();
    // In pixels, lines or pages.
    const unit = [1, 30, 240][event.deltaMode];
    this.#zoom(Math.exp(clamp(-event.deltaY * unit, -240, 240) * (event.ctrlKey ? 0.01 : 0.0022)));
    this.actions.moved();
  }

  #key(event) {
    if (event.target !== this.element || event.ctrlKey || event.metaKey || event.altKey) return;
    const { camera, allowed } = this;
    const step = (10 * Math.PI) / 180;
    const pan = allowed.pan && ((x, y) => camera.panBy(x, y));
    const turn = allowed.turn && ((x, y) => camera.stepBy(x, y));
    const zoom = allowed.zoom && ((factor) => this.#zoom(factor));
    const arrow = (x, y) => (event.shiftKey ? pan && (() => pan(0.1 * x, 0.1 * y)) : turn && (() => turn(-step * y, step * x)));
    const actions = {
      ArrowLeft: arrow(-1, 0),
      ArrowRight: arrow(1, 0),
      ArrowUp: arrow(0, 1),
      ArrowDown: arrow(0, -1),
      "+": zoom && (() => zoom(1.2)),
      "=": zoom && (() => zoom(1.2)),
      "-": zoom && (() => zoom(1 / 1.2)),
      0: (pan || turn || zoom) && (() => this.actions.reset()),
    };
    if (!actions[event.key]) return;
    event.preventDefault();
    actions[event.key]();
    if (this.isReduced && camera.goal) camera.jump({ ...camera.goal, turn: camera.goal.turn ?? camera.turn });
    this.actions.moved();
  }
}
