// Chooses which part of an endless structure is drawn, so that it could stand
// on a table: only whole building blocks, and none that is joined to nothing.

import { add, inverseCell, scale, subtract, toCartesian, toFractional } from "./math.js";

// Blocks this close to a face of the cell, in cell lengths, belong to both sides.
const ON_FACE = 0.01;
const NONE = [0, 0, 0];

// Finds the copies of pieces to draw. `centers` holds a point in each piece, in
// cell lengths. A link [u, v, shift] joins piece u to the copy of piece v that
// is `shift` cells away. `isClosed` tells along which axes the pieces on the
// first face of the drawn cells are repeated on the last one.
//
// Returns [piece, image] for each copy.
function choosePieces(centers, links, repeats, isClosed = [true, true, true]) {
  const neighbors = centers.map(() => []);
  for (const [u, v, shift] of links) {
    neighbors[u].push([v, shift]);
    neighbors[v].push([u, subtract(NONE, shift)]);
  }
  const chosen = new Map(); // of all strands, by their keys
  const strandOf = findStrands(neighbors);
  const strands = new Map();
  const keyOf = (u, image) => `${u} ${image}`;
  centers.forEach((center, u) => {
    const [xs, ys, zs] = center.map((x, k) => {
      const first = -Math.floor(x + ON_FACE);
      const count = repeats[k] + (isClosed[k] && x + first <= ON_FACE ? 1 : 0);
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
  for (const copies of strands.values()) {
    for (const [key, copy] of joinPieces(copies, neighbors, keyOf)) chosen.set(key, copy);
  }
  return [...chosen.values()];
}

// Structures may consist of parts that are separate by nature: layers, rods,
// nets that go through each other. Returns a function that names the part to
// which a copy of a piece belongs.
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
  return (u, image) => `${group[u]} ${reduce(lattice[group[u]], subtract(image, place[u]))}`;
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
// its index in the crystal, its slot and its cell, and `bondOrigins` the bond
// of the crystal.
export function drawCrystal({ cell, atoms: all, bonds: links }, { owners = null, repeats = [1, 1, 1] } = {}) {
  const { pieceOf, shifts, pieces } = findBlocks(all.length, links, owners);
  const middle = (fractions) => scale(fractions.reduce(add), 1 / fractions.length);
  const centers = pieces.map((members) => middle(members.map((i) => add(all[i].fraction, shifts[i]))));
  const joints = links.map(([i, j, image]) => [pieceOf[i], pieceOf[j], subtract(add(shifts[i], image), shifts[j])])
    .filter(([u, v, shift]) => u !== v || shift.some((n) => n !== 0));

  const drawn = { cell, repeats, atoms: [], bonds: [], origins: [], bondOrigins: [] };
  const places = new Map();
  const addAtom = (i, place) => {
    if (places.has(`${i} ${place}`)) return;
    places.set(`${i} ${place}`, drawn.atoms.length);
    drawn.atoms.push([all[i].symbol, ...toCartesian(add(all[i].fraction, place), cell)]);
    drawn.origins.push({ index: i, slot: owners?.[i] ?? null, image: place });
  };
  for (const [u, image] of choosePieces(centers, joints, repeats)) {
    for (const i of pieces[u]) addAtom(i, add(image, shifts[i]));
  }
  if (!owners) showEveryBond(links, drawn.origins.slice(), places, addAtom);
  const bondsOf = all.map(() => []);
  for (const bond of links) bondsOf[bond[0]].push(bond);
  drawn.origins.forEach(({ index, image: place }, from) => {
    for (const [i, j, image] of bondsOf[index]) {
      const to = places.get(`${j} ${add(place, image)}`);
      if (to === undefined) continue;
      drawn.bonds.push([from, to]);
      drawn.bondOrigins.push({ atoms: [i, j], image });
    }
  });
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

// Connected atoms of the same slot belong together. `shifts` moves the atoms
// of a block to the cells in which it is in one piece.
function findBlocks(count, links, owners) {
  const pieceOf = new Array(count).fill(-1);
  const shifts = new Array(count).fill(NONE);
  const pieces = [];
  const inside = Array.from({ length: count }, () => []);
  for (const [i, j, image] of links) {
    if (!owners || owners[i] !== owners[j]) continue;
    inside[i].push([j, image]);
    inside[j].push([i, subtract(NONE, image)]);
  }
  for (let first = 0; first < count; first += 1) {
    if (pieceOf[first] >= 0) continue;
    const members = [first];
    pieceOf[first] = pieces.length;
    // In the order of the distance, so that long blocks do not become longer.
    for (let k = 0; k < members.length; k += 1) {
      const i = members[k];
      for (const [j, image] of inside[i]) {
        if (pieceOf[j] >= 0) continue;
        pieceOf[j] = pieces.length;
        shifts[j] = add(shifts[i], image);
        members.push(j);
      }
    }
    pieces.push(members);
  }
  return { pieceOf, shifts, pieces };
}

// The nodes and edges to draw of a net: one position for a node, and two for an
// edge with the slots of its nodes.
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
  // It takes some nodes to see what a net looks like. One layer is enough.
  const isFlat = periodicity === 2;
  const n = nodes.length > 8 ? 1 : isFlat ? 3 : nodes.length < 3 ? 2 : 1;
  const chosen = nodes.length ? choosePieces(centers, links, [n, n, isFlat ? 1 : n], [true, true, !isFlat]) : [];
  return chosen.map(([k, image]) => {
    const shift = toCartesian(image, cell);
    if (k < nodes.length) return { slot: nodes[k].slot, positions: [add(nodes[k].position, shift)] };
    const { slot, ends } = edges[k - nodes.length];
    return { slot, positions: ends.map(({ position }) => add(position, shift)), nodes: ends.map((end) => end.slot) };
  });
}
