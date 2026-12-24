// Finds hydrogen bonds. CIF files and building blocks do not list them, but they
// hold pairs of linkers and whole crystals together.

import { add, cross, dot, inverseCell, norm, scale, subtract, toCartesian, unit } from "./math.js";

// The shorter and straighter ones, which nobody doubts (Steiner, "The hydrogen
// bond in the solid state", Angew. Chem. Int. Ed. 2002, 41, 48). Atoms closer
// than that overlap, which is no bond but a mistake.
const LONGEST = 2.2;
const SHORTEST = 1.2;
const LEAST_COSINE = Math.cos((40 * Math.PI) / 180); // between donor to H and H to acceptor
const takesPart = (symbol) => symbol === "N" || symbol === "O";

// For a crystal as `readCif` in cif.js returns it. The result is a list of
// [hydrogen, acceptor, image], where `image` is the cell of the acceptor.
export function findHydrogenBonds({ cell, atoms, bonds }) {
  const donors = [];
  for (const [i, j, image] of bonds) {
    if (atoms[j].symbol === "H" && takesPart(atoms[i].symbol)) donors.push([j, i, scale(image, -1)]);
    if (atoms[i].symbol === "H" && takesPart(atoms[j].symbol)) donors.push([i, j, image]);
  }
  if (!donors.length) return [];
  // The cell is divided into boxes that are at least as wide as the longest
  // bond, so that only the boxes next to that of a hydrogen atom matter.
  const widths = [0, 1, 2].map((k) => dot(cell[k], unit(cross(cell[(k + 1) % 3], cell[(k + 2) % 3]))));
  const counts = widths.map((width) => Math.max(1, Math.floor(Math.abs(width) / LONGEST)));
  const reach = widths.map((width, k) => Math.ceil((LONGEST * counts[k]) / Math.abs(width)));
  const boxes = new Map();
  const keyOf = ([x, y, z]) => x + counts[0] * (y + counts[1] * z);
  const boxOf = (fraction) => fraction.map((v, k) => Math.floor(v * counts[k]));
  // A box may lie in another cell: returns the same box in the first one, and
  // how many cells away it was.
  const fold = (box) => {
    const away = box.map((v, k) => Math.floor(v / counts[k]));
    return [box.map((v, k) => v - away[k] * counts[k]), away];
  };
  atoms.forEach(({ symbol, fraction }, i) => {
    if (!takesPart(symbol)) return;
    const [box, away] = fold(boxOf(fraction));
    const key = keyOf(box);
    if (!boxes.has(key)) boxes.set(key, []);
    boxes.get(key).push([i, away]);
  });
  const found = [];
  for (const [h, donor, donorImage] of donors) {
    const here = atoms[h].fraction;
    const between = (i, image) => toCartesian(subtract(add(atoms[i].fraction, image), here), cell);
    const outward = scale(unit(between(donor, donorImage)), -1);
    const middle = boxOf(here);
    for (let x = -reach[0]; x <= reach[0]; x += 1) {
      for (let y = -reach[1]; y <= reach[1]; y += 1) {
        for (let z = -reach[2]; z <= reach[2]; z += 1) {
          const [box, shift] = fold(add(middle, [x, y, z]));
          for (const [i, away] of boxes.get(keyOf(box)) ?? []) {
            const image = subtract(shift, away);
            const line = between(i, image);
            const length = norm(line);
            if (length < SHORTEST || length > LONGEST || dot(line, outward) < LEAST_COSINE * length) continue;
            found.push([h, i, image]);
          }
        }
      }
    }
  }
  return found;
}

// The same for atoms [symbol, x, y, z] and bonds [i, j] in empty space, as
// pairs [hydrogen, acceptor].
export function findHydrogenBondsOf(atoms, bonds) {
  if (!atoms.length) return [];
  // In a cell that is so large that nothing meets its own copy.
  const cell = [0, 1, 2].map((k) => {
    const places = atoms.map((atom) => atom[1 + k]);
    const side = [0, 0, 0];
    side[k] = places.reduce((a, b) => Math.max(a, b)) - places.reduce((a, b) => Math.min(a, b)) + 3 * LONGEST;
    return side;
  });
  const inverse = inverseCell(cell);
  const placed = atoms.map(([symbol, ...position]) => ({ symbol, fraction: inverse.map((row) => dot(row, position)) }));
  return findHydrogenBonds({ cell, atoms: placed, bonds: bonds.map(([i, j]) => [i, j, [0, 0, 0]]) }).map(([h, i]) => [h, i]);
}
