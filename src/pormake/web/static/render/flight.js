// A camera that flies through the pores of a crystal along a closed path. It
// stays in the middle one of the cells that are drawn and comes in again on
// the other side when it leaves that cell, which looks the same.

import { Camera } from "./camera.js";
import {
  add, clamp, cross, distance, fromAxes, inverseCell, mix, scale, subtract, toCartesian, toFractional, unit,
} from "./math.js";

const HALF_ANGLE = (31 * Math.PI) / 180;
const SPEED = 4.5; // angstrom per second
const AHEAD = 4; // the camera looks at the point of the path this far ahead
const REACH = 32; // of the view, in angstrom
const MOST_ATOMS = 32000;
const RETURN = 0.8; // seconds after which a look to the side has mostly faded

// How many cells have to be drawn so that their end is lost in the haze, and
// how far one then sees.
export function cellsAround(cell, nAtoms) {
  const heights = inverseCell(cell).map((row) => 1 / Math.hypot(...row));
  for (let reach = REACH; ; reach *= 0.85) {
    const rings = heights.map((height) => Math.ceil(reach / height));
    const repeats = rings.map((n) => 2 * n + 1);
    if (repeats.reduce((n, count) => n * count, nAtoms) <= MOST_ATOMS || rings.every((n) => n === 1)) {
      return { repeats, reach: Math.min(...rings.map((n, k) => n * heights[k])) };
    }
  }
}

export class FlightCamera extends Camera {
  // `path` holds the points of the way, `shift` leads from its first point to
  // the copy of it where the path ends.
  constructor({ path, shift }, { cell, repeats, isReduced }) {
    super();
    const count = path.length / 3;
    this.points = Array.from({ length: count }, (_, i) => [...path.subarray(3 * i, 3 * i + 3)]);
    Object.assign(this, { shift, cell, inverse: inverseCell(cell), elevation: 0, tan: Math.tan(HALF_ANGLE), distance: 1 });
    this.middle = repeats.map((n) => Math.floor(n / 2));
    this.lengths = this.points.map((p, i) => distance(p, this.#point(i + 1)));
    this.total = this.lengths.reduce((a, b) => a + b, 0);
    this.speed = isReduced ? 0 : SPEED;
    this.way = 0;
    this.pending = 0; // way that the wheel still adds
    this.look = [0, 0]; // to the side and up, in radians
    this.upward = [0, 0, 1];
    this.#place();
  }

  // Points of the path go on in the next cells.
  #point(i) {
    const count = this.points.length;
    return add(this.points[((i % count) + count) % count], scale(this.shift, Math.floor(i / count)));
  }

  // Where the path is after some way (a spline through the points, Catmull and
  // Rom, 1974).
  at(way) {
    const rounds = Math.floor(way / this.total);
    let rest = way - rounds * this.total;
    let i = 0;
    while (i < this.lengths.length - 1 && rest > this.lengths[i]) {
      rest -= this.lengths[i];
      i += 1;
    }
    const t = this.lengths[i] ? rest / this.lengths[i] : 0;
    const [a, b, c, d] = [-1, 0, 1, 2].map((k) => this.#point(i + k));
    const place = [0, 1, 2].map((k) => 0.5 * (2 * b[k] + (c[k] - a[k]) * t
      + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3));
    return add(place, scale(this.shift, rounds));
  }

  // To frame number `i` of a film of the whole way, of which this returns the
  // number of frames.
  film(rate) {
    const from = this.way;
    const nFrames = Math.round((this.total / SPEED) * rate);
    this.look = [0, 0];
    return {
      nFrames,
      place: (i) => {
        this.way = from + (this.total * i) / nFrames;
        this.#place();
      },
    };
  }

  #place() {
    const eye = this.at(this.way);
    const forward = unit(subtract(mix(this.at(this.way + AHEAD), this.at(this.way + 2 * AHEAD), 0.4), eye));
    let side = cross(forward, this.upward);
    if (Math.hypot(...side) < 1e-3) side = cross(forward, [1, 0, 0]);
    side = unit(side);
    this.upward = cross(side, forward);
    // A look to the side.
    const [aside, above] = this.look;
    const level = add(scale(forward, Math.cos(aside)), scale(side, Math.sin(aside)));
    const right = unit(cross(level, this.upward));
    const direction = add(scale(level, Math.cos(above)), scale(this.upward, Math.sin(above)));
    const back = scale(direction, -1);
    this.turn = fromAxes(right, cross(back, right), back);
    const cells = toFractional(eye, this.inverse).map((v, k) => this.middle[k] - Math.floor(v));
    // How far the picture moves when the camera comes in on the other side.
    if (this.cells) this.jumped = toCartesian(subtract(cells, this.cells), this.cell);
    this.cells = cells;
    this.target = subtract(add(eye, toCartesian(cells, this.cell)), back);
    this.distance = 1;
  }

  advance(seconds) {
    const fade = Math.exp(-seconds / RETURN);
    const isLooking = Math.abs(this.look[0]) + Math.abs(this.look[1]) > 1e-3;
    const step = this.pending * (1 - Math.exp(-seconds / 0.15));
    this.pending = Math.abs(this.pending) < 0.01 ? 0 : this.pending - step;
    if (!this.speed && !this.pending && !step && !this.isTouched) return false;
    this.isTouched = false;
    this.way += this.speed * seconds + step;
    if (isLooking && this.speed && !this.isHeld) this.look = this.look.map((v) => v * fade);
    this.#place();
    return true;
  }

  // The same movements as those of the camera outside.
  rotateBy(aboutX, aboutY) {
    this.look = [clamp(this.look[0] - 0.7 * aboutY, -2.6, 2.6), clamp(this.look[1] + 0.7 * aboutX, -1.3, 1.3)];
    this.isTouched = true;
  }

  stepBy(aboutX, aboutY) {
    this.rotateBy(2 * aboutX, 2 * aboutY);
  }

  zoomBy(factor) {
    this.pending = clamp(this.pending + 6 * Math.log(factor), -40, 40);
    this.isTouched = true;
  }

  scaleBy(factor) {
    this.zoomBy(factor);
  }

  panBy() {}

  rollBy() {}

  glide() {}
}
