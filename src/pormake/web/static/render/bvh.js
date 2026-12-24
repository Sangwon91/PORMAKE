// Sorts primitives into nested boxes, so that a ray meets few of them. The
// boxes are divided where rays are expected to have the least work (surface
// area heuristic, in bins: Wald, "On fast construction of SAH-based bounding
// volume hierarchies", 2007).

const BINS = 16;
const LEAF = 2; // primitives in a box that is not divided any more
const VISIT = 1.2; // cost of opening a box, relative to meeting a primitive

// Boxes of all primitives and faces as six numbers each: the lowest corner and
// the highest one. See `Scene` for how both are stored.
export function boundPrimitives(primitives, nSpheres, faces = new Float32Array()) {
  const count = primitives.length / 12;
  const bounds = new Float32Array(6 * (count + faces.length / 16));
  for (let i = 0; i < count; i += 1) {
    const at = 12 * i;
    const r = primitives[at + 3];
    const axis = [0, 1, 2].map((k) => primitives[at + 4 + k] - primitives[at + k]);
    const length = Math.hypot(...axis) || 1;
    for (let k = 0; k < 3; k += 1) {
      const wide = i < nSpheres ? r : r * Math.sqrt(Math.max(0, 1 - (axis[k] / length) ** 2));
      const [a, b] = [primitives[at + k], primitives[at + 4 + k]];
      bounds[6 * i + k] = Math.min(a, b) - wide;
      bounds[6 * i + 3 + k] = Math.max(a, b) + wide;
    }
  }
  for (let i = 0; i < faces.length / 16; i += 1) {
    for (let k = 0; k < 3; k += 1) {
      const corners = [faces[16 * i + k], faces[16 * i + 4 + k], faces[16 * i + 8 + k]];
      bounds[6 * (count + i) + k] = Math.min(...corners) - 1e-4;
      bounds[6 * (count + i) + 3 + k] = Math.max(...corners) + 1e-4;
    }
  }
  return bounds;
}

// Returns `nodes`, sixteen numbers for each: the corners of its two parts,
// where the fourth number of the first two corners tells what is inside: a
// node, or -(8 * first + number) of the primitives in `order`.
export function buildTree(bounds) {
  const count = bounds.length / 6;
  const order = new Uint32Array(count).map((_, i) => i);
  const nodes = new Float32Array(16 * Math.max(1, count));
  let nNodes = 1;

  const boxOf = (first, last) => {
    const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (let i = first; i < last; i += 1) grow(box, bounds, 6 * order[i]);
    return box;
  };
  const write = (node, side, box, inside) => {
    nodes.set(box.slice(0, 3), 16 * node + 8 * side);
    nodes.set(box.slice(3), 16 * node + 8 * side + 4);
    nodes[16 * node + 4 * side + 3] = inside;
  };

  const waiting = [];
  const place = (node, side, first, last) => {
    const box = boxOf(first, last);
    const middle = last - first > 1 ? divide(bounds, order, first, last, box) : null;
    if (middle === null) {
      write(node, side, box, -(8 * first + last - first));
      return;
    }
    const child = nNodes;
    nNodes += 1;
    write(node, side, box, child);
    waiting.push([child, first, middle, last]);
  };
  // The first node holds everything in one part, and nothing in the other.
  write(0, 1, [1e30, 1e30, 1e30, 1e30, 1e30, 1e30], -0.0);
  if (count) place(0, 0, 0, count);
  else write(0, 0, [1e30, 1e30, 1e30, 1e30, 1e30, 1e30], -0.0);
  while (waiting.length) {
    const [node, first, middle, last] = waiting.pop();
    place(node, 0, first, middle);
    place(node, 1, middle, last);
  }
  return { nodes: nodes.slice(0, 16 * nNodes), order };
}

function grow(box, bounds, at) {
  for (let k = 0; k < 3; k += 1) {
    if (bounds[at + k] < box[k]) box[k] = bounds[at + k];
    if (bounds[at + 3 + k] > box[3 + k]) box[3 + k] = bounds[at + 3 + k];
  }
}

function area([a, b, c, d, e, f]) {
  const [x, y, z] = [d - a, e - b, f - c];
  return x < 0 ? 0 : x * y + y * z + z * x;
}

// Reorders the primitives from `first` to `last` into two groups. Returns
// where the second one begins, or null if they better stay together.
function divide(bounds, order, first, last, box) {
  const middleOf = (i, k) => bounds[6 * i + k] + bounds[6 * i + 3 + k];
  const low = [Infinity, Infinity, Infinity];
  const high = [-Infinity, -Infinity, -Infinity];
  for (let i = first; i < last; i += 1) {
    for (let k = 0; k < 3; k += 1) {
      const m = middleOf(order[i], k);
      if (m < low[k]) low[k] = m;
      if (m > high[k]) high[k] = m;
    }
  }
  const total = area(box);
  let best = { cost: last - first <= LEAF ? last - first : Infinity };
  for (let k = 0; k < 3; k += 1) {
    const width = high[k] - low[k];
    if (width < 1e-6) continue;
    const bins = Array.from({ length: BINS }, () => ({ n: 0, box: [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity] }));
    for (let i = first; i < last; i += 1) {
      const bin = bins[Math.min(BINS - 1, Math.floor((BINS * (middleOf(order[i], k) - low[k])) / width))];
      bin.n += 1;
      grow(bin.box, bounds, 6 * order[i]);
    }
    const right = new Array(BINS);
    let sum = 0;
    let all = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (let b = BINS - 1; b > 0; b -= 1) {
      sum += bins[b].n;
      grow(all, bins[b].box, 0);
      right[b] = sum * area(all);
    }
    sum = 0;
    all = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (let b = 1; b < BINS; b += 1) {
      sum += bins[b - 1].n;
      grow(all, bins[b - 1].box, 0);
      if (!sum || sum === last - first) continue;
      const cost = VISIT + (sum * area(all) + right[b]) / total;
      if (cost < best.cost) best = { cost, k, edge: b, width };
    }
  }
  if (best.k === undefined) {
    // All in one place: any division is as good as another.
    return last - first <= LEAF ? null : (first + last) >> 1;
  }
  let i = first;
  let j = last - 1;
  while (i <= j) {
    const bin = Math.min(BINS - 1, Math.floor((BINS * (middleOf(order[i], best.k) - low[best.k])) / best.width));
    if (bin < best.edge) {
      i += 1;
    } else {
      [order[i], order[j]] = [order[j], order[i]];
      j -= 1;
    }
  }
  return i;
}

// Tree and primitives as the shaders read them: for each primitive, in the
// order of the tree, both ends, the radius, and eight times its number, plus one
// for cylinders, two for what light passes through and four for faces.
export function packPrimitives({ primitives, nSpheres, faces, isClear = [] }) {
  const { nodes, order } = buildTree(boundPrimitives(primitives, nSpheres, faces));
  const solids = new Float32Array(8 * order.length);
  const count = primitives.length / 12;
  order.forEach((i, k) => {
    if (i < count) solids.set(primitives.subarray(12 * i, 12 * i + 7), 8 * k);
    solids[8 * k + 7] = 8 * i + (i < count ? (i < nSpheres ? 0 : 1) + (isClear[i] ? 2 : 0) : 6);
  });
  return { nodes, solids };
}
