// Tells which building blocks of a structure are on a face of the cell, so that
// they belong to both sides of it.
//
// The place of a block alone does not say it. Bent linkers push blocks aside, by
// more than 2 angstrom, and large nets have blocks that are closer to a face without
// being on it. But the net says which blocks lie in one plane with each other:
// those that do when every block is put in the middle between its neighbors
// (Delgado-Friedrichs and O'Keeffe, Acta Cryst. A 2003, 59, 351). Such a plane is
// on the face if its blocks are, taken together.

// A plane is exactly on a face if it is this close to it, in angstrom.
const EXACT = 0.1;
// It can be this far away, because the middle of the atoms is not that of a block
// with a group on one side, if all other planes are so many times further away.
const NEAR = 1.2;
const CLEARLY = 3;
// Blocks of a plane on the face that are further away from it than this share of
// the cell are not drawn twice.
const MOST = 0.15;
// Blocks with the same place along an axis, in cell lengths.
const SAME = 1e-4;

const wrap = (x) => x - Math.round(x);

// Where the net puts each block, in cell lengths, if every block is in the middle
// between its neighbors. A link [u, v, shift] joins block u to the copy of block v
// that is `shift` cells away. These are linear equations, solved with conjugate
// gradients.
function placeBetweenNeighbors(count, links, axis) {
  const apply = (x) => {
    const result = new Float64Array(count);
    for (const [u, v] of links) {
      result[u] += x[u] - x[v];
      result[v] += x[v] - x[u];
    }
    return result;
  };
  const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
  const place = new Float64Array(count);
  const rest = new Float64Array(count);
  for (const [u, v, shift] of links) {
    rest[u] += shift[axis];
    rest[v] -= shift[axis];
  }
  let direction = rest.slice();
  let size = dot(rest, rest);
  for (let round = 0; round < 4 * count && size > 1e-16; round += 1) {
    const change = apply(direction);
    const step = size / dot(direction, change);
    for (let i = 0; i < count; i += 1) {
      place[i] += step * direction[i];
      rest[i] -= step * change[i];
    }
    const next = dot(rest, rest);
    direction = direction.map((v, i) => rest[i] + (next / size) * v);
    size = next;
  }
  return place;
}

// The blocks that are joined to each other, as one list for each net.
function findNets(count, links) {
  const netOf = Array.from({ length: count }, (_, i) => i);
  const first = (i) => {
    let at = i;
    while (netOf[at] !== at) {
      netOf[at] = netOf[netOf[at]];
      at = netOf[at];
    }
    return at;
  };
  for (const [u, v] of links) netOf[first(u)] = first(v);
  const nets = new Map();
  for (let i = 0; i < count; i += 1) nets.set(first(i), [...(nets.get(first(i)) ?? []), i]);
  return [...nets.values()];
}

// Groups of blocks with the same place along an axis, no matter in which cell.
function findPlanes(net, place) {
  const start = place[net[0]];
  const along = net.map((u) => [u, place[u] - start - Math.floor(place[u] - start + SAME)]).sort(([, a], [, b]) => a - b);
  const planes = [];
  along.forEach(([u, x], i) => {
    if (!i || x - along[i - 1][1] > SAME) planes.push([]);
    planes.at(-1).push(u);
  });
  return planes;
}

// How far from the face a plane is, in cell lengths: the median of its blocks.
function heightOf(plane, centers, axis) {
  const first = centers[plane[0]][axis];
  const away = plane.map((u) => wrap(centers[u][axis] - first)).sort((a, b) => a - b);
  const { length } = away;
  return wrap(first + (away[(length - 1) >> 1] + away[length >> 1]) / 2);
}

// Whether each block is on the faces across the three axes. `centers` holds the
// middle of each block in cell lengths, and `heights` how far the faces are from
// each other in angstrom. Blocks that are joined to nothing are never on a face
// by this rule.
export function findOnFaces(centers, links, heights) {
  const isOn = centers.map(() => [false, false, false]);
  const nets = findNets(centers.length, links).filter((net) => net.length > 1 || links.some(([u]) => u === net[0]));
  if (!nets.length) return isOn;
  for (const axis of [0, 1, 2]) {
    const place = placeBetweenNeighbors(centers.length, links, axis);
    const planes = nets.flatMap((net) => findPlanes(net, place))
      .map((blocks) => ({ blocks, away: heights[axis] * Math.abs(heightOf(blocks, centers, axis)) }))
      .sort((a, b) => a.away - b.away);
    planes.forEach(({ blocks, away }, i) => {
      const isAlone = i === 0 && (planes.length === 1 || CLEARLY * away <= planes[1].away);
      if (away > EXACT && !(isAlone && away <= NEAR && away <= MOST * heights[axis])) return;
      for (const u of blocks) isOn[u][axis] = Math.abs(wrap(centers[u][axis])) <= MOST;
    });
  }
  return isOn;
}
