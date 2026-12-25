// Chooses which part of an endless structure is drawn, so that it could stand
// on a table: only whole building blocks, and none that is joined to nothing.

import { findOnFaces } from "./faces.js";
import { findHydrogenBonds } from "./hydrogen.js";
import { add, distance, inverseCell, norm, scale, subtract, toCartesian, toFractional } from "./math.js";

// What is on a face of the cell belongs to both sides. The nodes of a net and
// single atoms are exactly there, apart from rounding: in cell lengths for a net,
// and in angstrom for an atom. Blocks that are joined are not, see faces.js.
const ROUNDING = 0.01;
const ATOM_ON_FACE = 0.1;
const NONE = [0, 0, 0];
// A net is drawn over this many lengths of its shortest edge along each axis, as
// far as that takes no more than so many nodes.
const NET_LENGTHS = 2;
const NET_NODES = 100;

const isNearFace = (x, margin) => Math.abs(x - Math.round(x)) <= margin;

// Finds the copies of pieces to draw. `centers` holds a point in each piece, in
// cell lengths. A link [u, v, shift] joins piece u to the copy of piece v that
// is `shift` cells away. `isClosed` tells along which axes the pieces on the
// first face of the drawn cells are repeated on the last one, and `isOnFace(u, k)`
// whether piece u is on a face across axis k.
//
// Returns `chosen`, [piece, image, part] for each copy, where `part` counts what
// is not joined to each other; how many such parts there are; and in how many
// directions they go on without end, 2 for layers.
function choosePieces(centers, links, repeats, { isClosed = [true, true, true], isOnFace }) {
  const neighbors = centers.map(() => []);
  for (const [u, v, shift] of links) {
    neighbors[u].push([v, shift]);
    neighbors[v].push([u, subtract(NONE, shift)]);
  }
  const chosen = [];
  const { strandOf, periodicity } = findStrands(neighbors);
  const strands = new Map();
  const keyOf = (u, image) => `${u} ${image}`;
  centers.forEach((center, u) => {
    const [xs, ys, zs] = center.map((x, k) => {
      const isOn = isOnFace(u, k);
      const first = isOn ? -Math.round(x) : -Math.floor(x);
      const count = repeats[k] + (isOn && isClosed[k] ? 1 : 0);
      return Array.from({ length: count }, (_, i) => first + i);
    });
    for (const x of xs) {
      for (const y of ys) {
        for (const z of zs) {
          const image = [x, y, z];
          const strand = strandOf(u, image);
          if (!strands.has(strand)) strands.set(strand, new Map());
          strands.get(strand).set(keyOf(u, image), [u, image]);
        }
      }
    }
  });
  [...strands.values()].forEach((copies, part) => {
    for (const [u, image] of joinPieces(copies, neighbors, keyOf).values()) chosen.push([u, image, part]);
  });
  return { chosen, nParts: strands.size, periodicity };
}

// Structures may consist of parts that are separate by nature: layers, rods,
// nets that go through each other. Returns a function that names the part to
// which a copy of a piece belongs, and in how many directions the parts repeat.
function findStrands(neighbors) {
  const place = neighbors.map(() => null); // of a piece, seen from the first one
  const lattice = []; // for each group, the shifts that lead back to the same part
  const group = [];
  neighbors.forEach((_, first) => {
    if (place[first]) return;
    const number = lattice.length;
    const basis = [];
    place[first] = NONE;
    group[first] = number;
    const waiting = [first];
    while (waiting.length) {
      const u = waiting.pop();
      for (const [v, shift] of neighbors[u]) {
        const there = add(place[u], shift);
        if (!place[v]) {
          place[v] = there;
          group[v] = number;
          waiting.push(v);
        } else {
          extendLattice(basis, subtract(there, place[v]));
        }
      }
    }
    lattice.push(basis);
  });
  return {
    strandOf: (u, image) => `${group[u]} ${reduce(lattice[group[u]], subtract(image, place[u]))}`,
    periodicity: lattice.reduce((most, basis) => Math.max(most, basis.length), 0),
  };
}

// Adds a vector of whole numbers to a basis in echelon form: every row has its
// first number further right than the row before.
function extendLattice(basis, vector) {
  let rest = vector;
  for (let k = 0; k < 3; k += 1) {
    while (rest[k] !== 0) {
      const at = basis.findIndex((row) => row.findIndex((v) => v !== 0) === k);
      if (at < 0) {
        basis.push(rest[k] > 0 ? rest : subtract(NONE, rest));
        return;
      }
      // Euclid's algorithm on the first numbers of both.
      const row = basis[at];
      const times = Math.floor(rest[k] / row[k]);
      const smaller = rest.map((v, i) => v - times * row[i]);
      if (smaller[k] !== 0) {
        basis[at] = smaller;
        rest = row;
      } else {
        rest = smaller;
      }
    }
  }
}

function reduce(basis, vector) {
  let rest = vector;
  for (let k = 0; k < 3; k += 1) {
    const row = basis.find((one) => one.findIndex((v) => v !== 0) === k);
    if (!row) continue;
    const times = Math.floor(rest[k] / row[k]);
    rest = rest.map((v, i) => v - times * row[i]);
  }
  return rest.map((v) => v + 0); // no -0
}

// Joins the copies of one part into one group: by a further copy where a
// single one is enough, else by leaving out what is drawn elsewhere already.
function joinPieces(copies, neighbors, keyOf) {
  const around = ([u, image]) => neighbors[u].map(([v, shift]) => [v, add(image, shift)]);
  const groups = [];
  const seen = new Set();
  for (const [key, copy] of copies) {
    if (seen.has(key)) continue;
    seen.add(key);
    const group = new Map([[key, copy]]);
    const waiting = [copy];
    while (waiting.length) {
      for (const next of around(waiting.pop())) {
        const nextKey = keyOf(...next);
        if (!copies.has(nextKey) || seen.has(nextKey)) continue;
        seen.add(nextKey);
        group.set(nextKey, next);
        waiting.push(next);
      }
    }
    groups.push(group);
  }
  groups.sort((a, b) => b.size - a.size);
  const main = groups.shift();
  let isGrowing = true;
  while (isGrowing) {
    isGrowing = false;
    for (let i = 0; i < groups.length; i += 1) {
      const bridge = findBridge(main, groups[i], around, keyOf);
      if (!bridge) continue;
      main.set(keyOf(...bridge), bridge);
      for (const [key, copy] of groups[i]) main.set(key, copy);
      groups.splice(i, 1);
      i -= 1;
      isGrowing = true;
    }
  }
  const drawn = new Set([...main.values()].map(([u]) => u));
  for (const group of groups) {
    for (const [u] of group.values()) growToward(main, drawn, u, around, keyOf);
  }
  return main;
}

// A copy that is joined to both groups, or null.
function findBridge(main, group, around, keyOf) {
  for (const copy of group.values()) {
    for (const next of around(copy)) {
      if (around(next).some((other) => main.has(keyOf(...other)))) return next;
    }
  }
  return null;
}

// Adds the shortest chain of copies that ends with one of the wanted piece.
function growToward(main, drawn, wanted, around, keyOf) {
  if (drawn.has(wanted)) return;
  const before = new Map([...main].map(([key]) => [key, null]));
  let front = [...main];
  while (front.length) {
    const next = [];
    for (const [key, copy] of front) {
      for (const other of around(copy)) {
        const otherKey = keyOf(...other);
        if (before.has(otherKey)) continue;
        before.set(otherKey, [key, copy]);
        next.push([otherKey, other]);
        if (other[0] !== wanted) continue;
        let step = [otherKey, other];
        while (step) {
          main.set(...step);
          drawn.add(step[1][0]);
          step = before.get(step[0]);
        }
        return;
      }
    }
    front = next;
  }
}

// The atoms and bonds to draw of a crystal: whole building blocks if `owners`
// tells to which slot every atom belongs, else connected atoms, and in that
// case every bond.
//
// Atoms are [symbol, x, y, z] and bonds [i, j]. `origins` tells for each atom
// its index in the crystal, its slot, its cell and the number of the drawn piece,
// and `bondOrigins` the bond of the crystal. `hydrogenBonds` are pairs of atoms
// like `bonds`, `nParts` and `periodicity` are those of `choosePieces`.
export function drawCrystal(crystal, { owners = null, repeats = [1, 1, 1] } = {}) {
  const { cell, atoms: all, bonds: links } = crystal;
  const contacts = findHydrogenBonds(crystal);
  // A linker may consist of two molecules that hydrogen bonds hold together.
  const { pieceOf, shifts, pieces } = findBlocks(all.length, links, contacts, owners);
  const middle = (fractions) => scale(fractions.reduce(add), 1 / fractions.length);
  const centers = pieces.map((members) => middle(members.map((i) => add(all[i].fraction, shifts[i]))));
  const joints = links.map(([i, j, image]) => [pieceOf[i], pieceOf[j], subtract(add(shifts[i], image), shifts[j])])
    .filter(([u, v, shift]) => u !== v || shift.some((n) => n !== 0));

  const heights = inverseCell(cell).map((row) => 1 / norm(row));
  const joined = new Set(owners ? joints.flatMap(([u, v]) => [u, v]) : []);
  const joinedOnFace = findOnFaces(centers, owners ? joints : [], heights);
  const isOnFace = (u, k) => (joined.has(u) ? joinedOnFace[u][k] : isNearFace(centers[u][k], ATOM_ON_FACE / heights[k]));
  const { chosen, ...facts } = choosePieces(centers, joints, repeats, { isOnFace });
  const drawn = { cell, repeats, ...facts, atoms: [], bonds: [], hydrogenBonds: [], origins: [], bondOrigins: [] };
  const places = new Map();
  const addAtom = (i, place, piece) => {
    if (places.has(`${i} ${place}`)) return;
    places.set(`${i} ${place}`, drawn.atoms.length);
    drawn.atoms.push([all[i].symbol, ...toCartesian(add(all[i].fraction, place), cell)]);
    drawn.origins.push({ index: i, slot: owners?.[i] ?? null, image: place, piece });
  };
  let nPieces = 0;
  for (const [u, image] of chosen) {
    for (const i of pieces[u]) addAtom(i, add(image, shifts[i]), nPieces);
    nPieces += 1;
  }
  if (!owners) showEveryBond(links, drawn.origins.slice(), places, (i, place) => {
    addAtom(i, place, nPieces);
    nPieces += 1;
  });
  const forEachDrawn = (pairs, act) => {
    const from = all.map(() => []);
    for (const pair of pairs) from[pair[0]].push(pair);
    drawn.origins.forEach(({ index, image: place }, here) => {
      for (const [i, j, image] of from[index]) {
        const there = places.get(`${j} ${add(place, image)}`);
        if (there !== undefined) act(here, there, { atoms: [i, j], image });
      }
    });
  };
  forEachDrawn(links, (i, j, origin) => {
    drawn.bonds.push([i, j]);
    drawn.bondOrigins.push(origin);
  });
  forEachDrawn(contacts, (h, acceptor) => drawn.hydrogenBonds.push([h, acceptor]));
  return drawn;
}

// Adds atoms until every bond of the crystal can be seen, and clicked, at least
// once: also those with which a framework goes on.
function showEveryBond(links, origins, places, addAtom) {
  const copies = new Map();
  for (const { index, image } of origins) copies.set(index, [...(copies.get(index) ?? []), image]);
  for (const [i, j, image] of links) {
    const here = copies.get(i);
    if (!here.some((place) => places.has(`${j} ${add(place, image)}`))) addAtom(j, add(here[0], image));
  }
}

// Connected atoms of the same slot belong together, and what `contacts` hold
// together. `shifts` moves the atoms of a block to the cells in which it is in
// one piece.
function findBlocks(count, links, contacts, owners) {
  const pieceOf = new Array(count).fill(-1);
  const shifts = new Array(count).fill(NONE);
  const pieces = [];
  const neighborsBy = (pairs) => {
    const neighbors = Array.from({ length: count }, () => []);
    for (const [i, j, image] of pairs) {
      if (!owners || owners[i] !== owners[j]) continue;
      neighbors[i].push([j, image]);
      neighbors[j].push([i, subtract(NONE, image)]);
    }
    return neighbors;
  };
  const [bonded, held] = [links, contacts].map(neighborsBy);
  for (let first = 0; first < count; first += 1) {
    if (pieceOf[first] >= 0) continue;
    const members = [first];
    pieceOf[first] = pieces.length;
    const addNext = (i, neighbors) => {
      for (const [j, image] of neighbors[i]) {
        if (pieceOf[j] >= 0) continue;
        pieceOf[j] = pieces.length;
        shifts[j] = add(shifts[i], image);
        members.push(j);
      }
    };
    // In the order of the distance, so that long blocks do not become longer.
    // Contacts count only when no bond leads any further.
    for (let [k, m] = [0, 0]; m < members.length;) {
      if (k < members.length) {
        addNext(members[k], bonded);
        k += 1;
      } else {
        addNext(members[m], held);
        m += 1;
      }
    }
    pieces.push(members);
  }
  return { pieceOf, shifts, pieces };
}

// The nodes and edges to draw of a net: one position for a node, and two for an
// edge with the slots of its nodes. `part` counts the nets that go through each
// other.
export function drawNet({ cell, periodicity, nodes, edges }) {
  const inverse = inverseCell(cell);
  const fractionOf = (position) => toFractional(position, inverse);
  const numbers = new Map(nodes.map(({ slot }, i) => [slot, i]));
  const centers = [
    ...nodes.map(({ position }) => fractionOf(position)),
    ...edges.map(({ ends: [a, b] }) => scale(fractionOf(add(a.position, b.position)), 0.5)),
  ];
  const links = edges.flatMap(({ ends }, k) => ends.map(({ slot, position }) => {
    const node = numbers.get(slot);
    return [nodes.length + k, node, subtract(fractionOf(position), centers[node]).map(Math.round)];
  }));
  // One layer is enough.
  const isFlat = periodicity === 2;
  const repeats = isFlat ? [0, 1].map(() => (nodes.length > 8 ? 1 : 3)).concat(1) : repeatsOf(cell, nodes.length, edges);
  const isOnFace = (u, k) => isNearFace(centers[u][k], ROUNDING);
  const { chosen } = nodes.length ? choosePieces(centers, links, repeats, { isClosed: [true, true, !isFlat], isOnFace }) : { chosen: [] };
  return chosen.map(([k, image, part]) => {
    const shift = toCartesian(image, cell);
    if (k < nodes.length) return { slot: nodes[k].slot, part, positions: [add(nodes[k].position, shift)] };
    const { slot, ends } = edges[k - nodes.length];
    return { slot, part, positions: ends.map(({ position }) => add(position, shift)), nodes: ends.map((end) => end.slot) };
  });
}

// It takes some nodes to see what a net looks like, and nets that go through
// each other may have a cell that is much shorter than their edges.
function repeatsOf(cell, nNodes, edges) {
  const lengths = edges.map(({ ends: [a, b] }) => distance(a.position, b.position)).filter((length) => length > 1e-6);
  if (!lengths.length) return [1, 1, 1];
  const wanted = NET_LENGTHS * lengths.reduce((a, b) => Math.min(a, b));
  const heights = inverseCell(cell).map((row) => 1 / norm(row));
  const repeats = [1, 1, 1];
  for (;;) {
    const count = repeats.reduce((product, n) => product * n, nNodes);
    const reach = heights.map((height, k) => height * repeats[k]);
    const k = reach.indexOf(Math.min(...reach));
    if (reach[k] > 0.99 * wanted || (count / repeats[k]) * (repeats[k] + 1) > NET_NODES) return repeats;
    repeats[k] += 1;
  }
}
