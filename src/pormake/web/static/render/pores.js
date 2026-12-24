// The empty space in a crystal: how much room there is at a point, the largest
// sphere that fits, the surface that a probe can reach, and a way through.
// Everything here is periodic. It takes seconds in large cells and therefore
// runs in worker.js.

import { elementOf } from "./elements.js";
import { add, cross, dot, norm, scale, subtract, toCartesian } from "./math.js";

const BIN = 3; // width in angstrom of the boxes in which atoms are looked up

// Sizes of the cell that the functions below share.
function measure(cell) {
  const [a, b, c] = cell;
  const volume = dot(a, cross(b, c));
  const reciprocal = [cross(b, c), cross(c, a), cross(a, b)].map((v) => scale(v, 1 / volume));
  // Distances between opposite faces.
  return { cell, volume: Math.abs(volume), reciprocal, heights: reciprocal.map((v) => 1 / norm(v)) };
}
const wrap = (v) => v - Math.floor(v);
const remainder = (i, n) => ((i % n) + n) % n;

// What the functions of this file need to know about a crystal from cif.js.
export function spaceOf({ cell, atoms }) {
  return {
    cell,
    points: new Float32Array(atoms.flatMap(({ fraction }) => fraction)),
    radii: atoms.map(({ symbol }) => elementOf(symbol).vanDerWaals),
  };
}

// Finds the distance from a point to the surface of the nearest atom.
class Room {
  // `points` holds three fractions for each atom, `radii` one number.
  constructor({ cell, points, radii }) {
    Object.assign(this, measure(cell), { radii });
    this.bins = this.heights.map((height) => Math.max(1, Math.floor(height / BIN)));
    this.width = Math.min(...this.heights.map((height, k) => height / this.bins[k]));
    this.widest = Math.max(0, ...radii);
    const [nx, ny, nz] = this.bins;
    this.lists = Array.from({ length: nx * ny * nz }, () => []);
    for (let i = 0; i < radii.length; i += 1) {
      const f = [0, 1, 2].map((k) => wrap(points[3 * i + k]));
      const [x, y, z] = f.map((v, k) => Math.min(this.bins[k] - 1, Math.floor(v * this.bins[k])));
      this.lists[(z * ny + y) * nx + x].push(...toCartesian(f, cell), radii[i]);
    }
  }

  // At a point in fractions of the cell. Looks into further boxes until they
  // cannot hold anything nearer.
  at(fraction) {
    if (!this.radii.length) return Infinity;
    const { bins, cell, lists } = this;
    const f = fraction.map(wrap);
    const [px, py, pz] = toCartesian(f, cell);
    const home = f.map((v, k) => Math.min(bins[k] - 1, Math.floor(v * bins[k])));
    let best = Infinity;
    for (let ring = 0; ; ring += 1) {
      for (let k = -ring; k <= ring; k += 1) {
        for (let j = -ring; j <= ring; j += 1) {
          const step = Math.max(Math.abs(k), Math.abs(j)) === ring ? 1 : 2 * ring;
          for (let i = -ring; i <= ring; i += step) {
            const [x, y, z] = [home[0] + i, home[1] + j, home[2] + k];
            const image = [Math.floor(x / bins[0]), Math.floor(y / bins[1]), Math.floor(z / bins[2])];
            const list = lists[((z - image[2] * bins[2]) * bins[1] + y - image[1] * bins[1]) * bins[0] + x - image[0] * bins[0]];
            if (!list.length) continue;
            const [ox, oy, oz] = toCartesian(image, cell);
            for (let m = 0; m < list.length; m += 4) {
              const away = Math.hypot(list[m] + ox - px, list[m + 1] + oy - py, list[m + 2] + oz - pz) - list[m + 3];
              if (away < best) best = away;
            }
          }
        }
      }
      if (ring * this.width - this.widest >= best) return best;
    }
  }
}

// The largest sphere that touches no atom. Room changes by no more than the
// way that one goes, so boxes whose middle has too little of it are left out
// and the others are divided. Among equal ones, the most central is taken.
export function largestSphere(room, tolerance = 0.004) {
  const { cell, heights } = room;
  if (!room.radii.length) return null;
  let counts = heights.map((height) => Math.max(2, Math.ceil(height / 2.5)));
  let boxes = [];
  for (let i = 0; i < counts[0]; i += 1) {
    for (let j = 0; j < counts[1]; j += 1) {
      for (let k = 0; k < counts[2]; k += 1) boxes.push([(i + 0.5) / counts[0], (j + 0.5) / counts[1], (k + 0.5) / counts[2]]);
    }
  }
  const corners = [[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]];
  for (;;) {
    const half = Math.max(...corners.map((corner) => norm(toCartesian(corner.map((v, k) => (0.5 * v) / counts[k]), cell))));
    const values = boxes.map((f) => room.at(f));
    const best = values.reduce((a, b) => Math.max(a, b), -Infinity);
    if (half < tolerance) {
      const offCenter = (f) => norm(toCartesian(f.map((v) => v - 0.5), cell));
      const equal = boxes.filter((_, i) => values[i] > best - tolerance);
      const center = equal.reduce((a, b) => (offCenter(b) < offCenter(a) - 1e-3 ? b : a));
      return { center, radius: room.at(center) };
    }
    const kept = boxes.filter((_, i) => values[i] + half > best + 0.5 * tolerance);
    counts = counts.map((n) => 2 * n);
    boxes = kept.flatMap((f) => [0, 1, 2, 3, 4, 5, 6, 7].map(
      (bits) => f.map((v, k) => v + (((bits >> k) & 1) - 0.5) / counts[k]),
    ));
  }
}

// ----------------------------------------------------------------- surface

const SOFT = 0.22; // angstrom over which the spheres of atoms melt together
const MOST_POINTS = 1.6e6;

// Room on a grid, rounded where the spheres of two atoms meet, so that the
// surface has no creases. It is right near `level` only.
function softRoom({ cell, points, radii }, level, spacing) {
  const { heights, volume } = measure(cell);
  const step = Math.max(spacing, Math.cbrt(volume / MOST_POINTS));
  const n = heights.map((_, k) => Math.max(4, Math.ceil(norm(cell[k]) / step)));
  const sums = new Float32Array(n[0] * n[1] * n[2]);
  const margin = level + Math.max(1.2, 2.5 * step);
  const [a, b, c] = cell.map((v, k) => scale(v, 1 / n[k]));
  for (let m = 0; m < radii.length; m += 1) {
    const reach = radii[m] + margin;
    const middle = [0, 1, 2].map((k) => wrap(points[3 * m + k]) * n[k]);
    const low = middle.map((v, k) => Math.ceil(v - (reach / heights[k]) * n[k]));
    const high = middle.map((v, k) => Math.floor(v + (reach / heights[k]) * n[k]));
    for (let k = low[2]; k <= high[2]; k += 1) {
      const dz = k - middle[2];
      for (let j = low[1]; j <= high[1]; j += 1) {
        const dy = j - middle[1];
        const row = (remainder(k, n[2]) * n[1] + remainder(j, n[1])) * n[0];
        for (let i = low[0]; i <= high[0]; i += 1) {
          const dx = i - middle[0];
          const x = dx * a[0] + dy * b[0] + dz * c[0];
          const y = dx * a[1] + dy * b[1] + dz * c[1];
          const z = dx * a[2] + dy * b[2] + dz * c[2];
          const away = Math.sqrt(x * x + y * y + z * z);
          if (away < reach) sums[row + remainder(i, n[0])] += Math.exp((radii[m] - away) / SOFT);
        }
      }
    }
  }
  const values = sums.map((sum) => (sum > 0 ? Math.min(margin, -SOFT * Math.log(sum)) : margin));
  return { n, values };
}

// Fills the pockets from which no way leads out of the cell, unless there is
// nothing else.
function closePockets({ n, values }, level) {
  const labels = new Int32Array(values.length);
  const images = new Int8Array(3 * values.length);
  const queue = new Int32Array(values.length);
  const isOpen = [false];
  const steps = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  for (let seed = 0; seed < values.length; seed += 1) {
    if (labels[seed] || values[seed] <= level) continue;
    const label = isOpen.length;
    isOpen.push(false);
    labels[seed] = label;
    let end = 1;
    queue[0] = seed;
    for (let at = 0; at < end; at += 1) {
      const here = queue[at];
      const place = [here % n[0], Math.floor(here / n[0]) % n[1], Math.floor(here / (n[0] * n[1]))];
      for (const step of steps) {
        const to = place.map((v, k) => v + step[k]);
        const image = to.map((v, k) => images[3 * here + k] + Math.floor(v / n[k]));
        const [x, y, z] = to.map((v, k) => remainder(v, n[k]));
        const there = (z * n[1] + y) * n[0] + x;
        if (values[there] <= level) continue;
        if (!labels[there]) {
          labels[there] = label;
          images.set(image, 3 * there);
          queue[end] = there;
          end += 1;
        } else if (image.some((v, k) => v !== images[3 * there + k])) isOpen[label] = true;
      }
    }
  }
  if (!isOpen.includes(true)) return false;
  labels.forEach((label, i) => { if (label && !isOpen[label]) values[i] = level - 0.5; });
  return true;
}

// The surface at a level, cut off at the faces of the cell: one corner in each
// box of the grid that the surface passes, at the middle of its crossings
// (Gibson, "Constrained elastic surface nets", 1998). Three numbers for every
// corner of every triangle.
function surfaceAt({ n, values }, level, { cell, reciprocal }) {
  const [nx, ny, nz] = n;
  const valueAt = (i, j, k) => values[(remainder(k, nz) * ny + remainder(j, ny)) * nx + remainder(i, nx)] - level;
  const between = (x, y, z) => {
    const [i, j, k] = [Math.floor(x), Math.floor(y), Math.floor(z)];
    const [u, v, w] = [x - i, y - j, z - k];
    let sum = 0;
    for (let m = 0; m < 8; m += 1) {
      const [p, q, r] = [m & 1, (m >> 1) & 1, m >> 2];
      sum += (p ? u : 1 - u) * (q ? v : 1 - v) * (r ? w : 1 - w) * valueAt(i + p, j + q, k + r);
    }
    return sum;
  };
  const corners = new Map();
  // Place and direction in the grid, relative to the box.
  const cornerOf = (i, j, k) => {
    const [x, y, z] = [remainder(i, nx), remainder(j, ny), remainder(k, nz)];
    const key = (z * ny + y) * nx + x;
    if (!corners.has(key)) {
      const sum = [0, 0, 0];
      let count = 0;
      for (let axis = 0; axis < 3; axis += 1) {
        for (let m = 0; m < 4; m += 1) {
          const from = [0, 0, 0];
          from[(axis + 1) % 3] = m & 1;
          from[(axis + 2) % 3] = m >> 1;
          const to = [...from];
          to[axis] = 1;
          const [a, b] = [from, to].map((p) => valueAt(x + p[0], y + p[1], z + p[2]));
          if (a > 0 === b > 0) continue;
          from[axis] = a / (a - b);
          for (let d = 0; d < 3; d += 1) sum[d] += from[d];
          count += 1;
        }
      }
      const place = sum.map((v) => v / count);
      const [gx, gy, gz] = [x + place[0], y + place[1], z + place[2]];
      const slope = [
        between(gx + 0.7, gy, gz) - between(gx - 0.7, gy, gz),
        between(gx, gy + 0.7, gz) - between(gx, gy - 0.7, gz),
        between(gx, gy, gz + 0.7) - between(gx, gy, gz - 0.7),
      ];
      const normal = reciprocal.reduce((all, row, d) => add(all, scale(row, slope[d] * n[d])), [0, 0, 0]);
      corners.set(key, [...place, ...scale(normal, 1 / (norm(normal) || 1))]);
    }
    const [px, py, pz, ...normal] = corners.get(key);
    return [i + px, j + py, k + pz, ...normal];
  };
  const points = [];
  const normals = [];
  const emit = (polygon) => {
    for (let m = 2; m < polygon.length; m += 1) {
      for (const [x, y, z, ...normal] of [polygon[0], polygon[m - 1], polygon[m]]) {
        points.push(...toCartesian([x / nx, y / ny, z / nz], cell));
        normals.push(...normal);
      }
    }
  };
  for (let k = 0; k <= nz; k += 1) {
    for (let j = 0; j <= ny; j += 1) {
      for (let i = 0; i <= nx; i += 1) {
        const here = valueAt(i, j, k) > 0;
        if (i < nx && here !== valueAt(i + 1, j, k) > 0) {
          emit(clip([cornerOf(i, j - 1, k - 1), cornerOf(i, j, k - 1), cornerOf(i, j, k), cornerOf(i, j - 1, k)], n));
        }
        if (j < ny && here !== valueAt(i, j + 1, k) > 0) {
          emit(clip([cornerOf(i - 1, j, k - 1), cornerOf(i, j, k - 1), cornerOf(i, j, k), cornerOf(i - 1, j, k)], n));
        }
        if (k < nz && here !== valueAt(i, j, k + 1) > 0) {
          emit(clip([cornerOf(i - 1, j - 1, k), cornerOf(i, j - 1, k), cornerOf(i, j, k), cornerOf(i - 1, j, k)], n));
        }
      }
    }
  }
  return { points: new Float32Array(points), normals: new Float32Array(normals) };
}

// What lies within the box from 0 to `n` (Sutherland and Hodgman, 1974).
function clip(polygon, n) {
  let kept = polygon;
  for (let axis = 0; axis < 3; axis += 1) {
    for (const [limit, sign] of [[0, 1], [n[axis], -1]]) {
      const inside = (p) => sign * (p[axis] - limit) >= 0;
      if (kept.every(inside)) continue;
      kept = kept.flatMap((p, i) => {
        const q = kept[(i + 1) % kept.length];
        const all = inside(p) ? [p] : [];
        if (inside(p) !== inside(q)) {
          const share = (limit - p[axis]) / (q[axis] - p[axis]);
          all.push(p.map((v, k) => v + share * (q[k] - v)));
        }
        return all;
      });
    }
  }
  return kept;
}

// The surface on which the middle of a probe can roll, and the largest sphere.
export function findPores({ cell, points, radii, probe = 1.4, spacing = 0.55 }) {
  const grid = softRoom({ cell, points, radii }, probe, spacing);
  const isOpen = closePockets(grid, probe);
  const surface = surfaceAt(grid, probe, measure(cell));
  return { ...surface, isOpen, sphere: largestSphere(new Room({ cell, points, radii })) };
}

// ------------------------------------------------------------------ passage

const PASSAGE_POINTS = 1.5e5;

// The way out of the middle of a pore into the next copy of that pore which
// leaves the most room, and how wide it is at its narrowest place.
export function findPassage({ cell, points, radii, center }) {
  const room = new Room({ cell, points, radii });
  const step = Math.max(0.7, Math.cbrt(room.volume / PASSAGE_POINTS));
  const n = cell.map((v) => Math.max(3, Math.ceil(norm(v) / step)));
  const count = n[0] * n[1] * n[2];
  // The middle of the pore is a point of the grid.
  const fractionOf = (x, y, z) => [x / n[0] + center[0], y / n[1] + center[1], z / n[2] + center[2]];
  const values = new Float32Array(count);
  for (let i = 0; i < count; i += 1) {
    values[i] = room.at(fractionOf(i % n[0], Math.floor(i / n[0]) % n[1], Math.floor(i / (n[0] * n[1]))));
  }
  const goal = widestLoop(n, values);
  if (!goal) return null;
  const way = shortestWay(n, values, goal);
  const shift = toCartesian(goal.image, cell);
  const inverse = (p) => room.reciprocal.map((row) => dot(row, p));
  const roomAt = (p) => room.at(inverse(p));
  let path = way.map((place) => toCartesian(fractionOf(...place), cell));
  // Rounds off the steps of the grid without coming closer to an atom.
  const total = path.length;
  for (let round = 0; round < 60; round += 1) {
    path = path.map((p, i) => {
      const before = i ? path[i - 1] : subtract(path[total - 1], shift);
      const after = i < total - 1 ? path[i + 1] : add(path[0], shift);
      const wanted = add(scale(p, 0.4), scale(add(before, after), 0.3));
      return roomAt(wanted) >= Math.min(roomAt(p), 0.9 * goal.room + 0.1 * roomAt(p)) ? wanted : p;
    });
  }
  return { path: new Float32Array(path.flat()), shift, image: goal.image, narrowest: Math.min(...path.map(roomAt)) };
}

// Adds the points of the grid, those with the most room first, until the first
// one is joined to a copy of itself in another cell.
function widestLoop(n, values) {
  const order = Uint32Array.from(values, (_, i) => i).sort((a, b) => values[b] - values[a]);
  const parents = new Int32Array(values.length).fill(-1);
  // A point in the cell `images[i]` is joined to its parent in the first cell.
  const images = Array.from({ length: values.length }, () => null);
  const loops = new Map();
  const rootOf = (i) => {
    let [at, image] = [i, [0, 0, 0]];
    while (parents[at] !== at) {
      image = add(image, images[at]);
      at = parents[at];
    }
    if (at !== i) [parents[i], images[i]] = [at, image];
    return [at, image];
  };
  for (const i of order) {
    if (values[i] <= 0) return null;
    parents[i] = i;
    images[i] = [0, 0, 0];
    const place = [i % n[0], Math.floor(i / n[0]) % n[1], Math.floor(i / (n[0] * n[1]))];
    for (let axis = 0; axis < 3; axis += 1) {
      for (const way of [1, -1]) {
        const to = [...place];
        to[axis] += way;
        const crossed = [0, 0, 0];
        crossed[axis] = Math.floor(to[axis] / n[axis]);
        to[axis] = remainder(to[axis], n[axis]);
        const j = (to[2] * n[1] + to[1]) * n[0] + to[0];
        if (parents[j] < 0) continue;
        const [a, imageA] = rootOf(i);
        const [b, imageB] = rootOf(j);
        // The cell in which the root of j is joined to that of i.
        const between = subtract(add(imageA, crossed), imageB);
        if (a !== b) {
          parents[b] = a;
          images[b] = between;
          if (loops.has(b) && !loops.has(a)) loops.set(a, loops.get(b));
        } else if (between.some((v) => v !== 0) && !loops.has(a)) loops.set(a, between);
      }
    }
    if (parents[0] >= 0) {
      const [root] = rootOf(0);
      if (loops.has(root)) return { image: loops.get(root), room: values[i] };
    }
  }
  return null;
}

// From the first point of the grid to its copy, rather through wide places.
function shortestWay(n, values, { image, room }) {
  const key = (place) => place.join();
  const indexOf = (place) => {
    const [x, y, z] = place.map((v, k) => remainder(v, n[k]));
    return (z * n[1] + y) * n[0] + x;
  };
  const goal = key(image.map((v, k) => v * n[k]));
  const start = [0, 0, 0];
  const best = new Map([[key(start), { cost: 0, before: null, place: start, isDone: false }]]);
  const heap = [[0, start]];
  const steps = [];
  for (let m = 0; m < 27; m += 1) if (m !== 13) steps.push([(m % 3) - 1, (Math.floor(m / 3) % 3) - 1, Math.floor(m / 9) - 1]);
  while (heap.length) {
    const [, place] = pop(heap);
    const here = best.get(key(place));
    if (here.isDone) continue;
    here.isDone = true;
    if (key(place) === goal) {
      const way = [];
      for (let at = here; at.before; at = best.get(at.before)) way.push(at.place);
      // The last one is the first one again, in the next cell.
      return [start, ...way.slice(1).reverse()];
    }
    for (const step of steps) {
      const to = add(place, step);
      const space = values[indexOf(to)];
      if (space < room) continue;
      const cost = here.cost + norm(step) * (1 + 30 / (1 + space * space));
      const name = key(to);
      const known = best.get(name);
      if (known && known.cost <= cost) continue;
      best.set(name, { cost, before: key(place), place: to, isDone: false });
      push(heap, [cost, to]);
    }
  }
  return [start];
}

// A heap with the smallest first number on top.
function push(heap, item) {
  let i = heap.length;
  heap.push(item);
  while (i > 0) {
    const up = (i - 1) >> 1;
    if (heap[up][0] <= item[0]) break;
    heap[i] = heap[up];
    i = up;
  }
  heap[i] = item;
}
function pop(heap) {
  const top = heap[0];
  const item = heap.pop();
  if (!heap.length) return top;
  let i = 0;
  for (;;) {
    let next = 2 * i + 1;
    if (next >= heap.length) break;
    if (next + 1 < heap.length && heap[next + 1][0] < heap[next][0]) next += 1;
    if (heap[next][0] >= item[0]) break;
    heap[i] = heap[next];
    i = next;
  }
  heap[i] = item;
  return top;
}
