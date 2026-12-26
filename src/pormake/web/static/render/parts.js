// Parts for `Viewer.showParts` made from molecules, crystals and cells, with
// the looks that the scenes of PORMAKE have.

import { demand, readChoice, readList, readNumber, readPoint } from "./check.js";
import { readCif } from "./cif.js";
import { elementOf } from "./elements.js";
import { findHydrogenBondsOf } from "./hydrogen.js";
import { add, scale } from "./math.js";
import { drawCrystal } from "./pieces.js";
import { MATERIALS, Parts, STYLES, addMolecule, addPolyhedra, dye, makeLook } from "./scene.js";

const KINDS = ["plastic", "metal", "glass", "pane"];

// The numbers of `Parts.look` with their names.
function nameLook([r, g, b, kind, roughness, coat, coatRoughness, index]) {
  return { color: [r, g, b], kind: KINDS[kind], roughness, coat, coatRoughness, index };
}

/**
 * The look that an element has in the view, for spheres and cylinders of one's own.
 *
 * @param {string} symbol
 * @param {{material?: "model"|"glass"|"matte", color?: string|null}} [options]
 *   `color` as "#rrggbb" replaces the one of the element.
 * @returns {Look}
 */
export function elementLook(symbol, { material = "model", color = null } = {}) {
  readChoice(material, MATERIALS, "The material");
  const element = elementOf(symbol);
  const parts = new Parts();
  makeLook(parts, color ? dye(element, readColor(color)) : element, material);
  return nameLook(parts.looks[0]);
}

function readColor(color) {
  demand(/^#[0-9a-f]{6}$/i.test(color), `A color must be "#rrggbb", not ${JSON.stringify(color)}.`);
  return color;
}

// Adds a molecule to `Parts` as the scenes do.
function build(atoms, bonds, { style, material, hydrogenBonds, colorOf, ...sources }) {
  const parts = new Parts();
  readChoice(style, STYLES, "The style");
  readChoice(material, MATERIALS, "The material");
  if (style === "polyhedra") addPolyhedra(parts, atoms, bonds, colorOf);
  addMolecule(parts, atoms, bonds, {
    ...sources, style: style === "polyhedra" ? "stick" : style, material, hydrogenBonds, colorOf,
  });
  return parts;
}

// Primitives as the plain data of `showParts`. `place(i)` tells the part of a
// sphere and its number there.
function describe({ spheres, cylinders, meshes, looks: numbers }, names, place) {
  const looks = numbers.map(nameLook);
  const parts = names.map((name) => ({ name, spheres: [], cylinders: [], meshes: [] }));
  spheres.forEach(({ center, radius, look, source }, i) => {
    parts[place(i)[0]].spheres.push({ center, radius, look: looks[look], source });
  });
  for (const { start, end, radius, looks: pair, probes, seams, source, atom } of cylinders) {
    const isBond = probes[0] >= 0;
    const [owner] = isBond || atom !== null ? place(isBond ? probes[0] : atom) : [0];
    const ends = isBond && probes.map((id) => {
      const [part, index] = place(id);
      return part === owner ? index : [names[part], index];
    });
    // Without a look of its own, a bond takes on new ones of its atoms, too.
    const isAlike = isBond && probes.every((id, k) => spheres[id].look === pair[k]);
    parts[owner].cylinders.push({
      ...(isBond ? { between: ends } : { start, end }), ...(isAlike ? {} : { look: pair.map((i) => looks[i]) }),
      radius, seams, source,
    });
  }
  for (const { points, normals, triangles, look, atom } of meshes) {
    parts[atom === null ? 0 : place(atom)[0]].meshes.push({ points, normals, triangles, look: looks[look] });
  }
  return parts;
}

/**
 * One part that looks like a building block in the view.
 *
 * A click on an atom reports `{ kind: "atom", part, index, element }`, one on a
 * bond `{ kind: "bond", part, index, atoms }`. Sphere i of the part is atom i.
 *
 * Cylinder `index` is not bond `index`: atoms that overlap have no cylinder between
 * them, and the dashes of hydrogen bonds and the edges of polyhedra are cylinders,
 * too. Those of bonds have a `source` of the kind "bond", whose `atoms` are the two
 * numbers in `bonds`.
 *
 * @param {{atoms: Array, bonds?: Array}} molecule atoms as `[symbol, x, y, z]`
 *   and bonds as `[i, j]`; the symbol "X" stands for a connection point.
 * @param {object} [options]
 * @param {string|number} [options.name] of the part
 * @param {"ball"|"stick"|"space"|"polyhedra"} [options.style]
 * @param {"model"|"glass"|"matte"} [options.material]
 * @param {Array<string|null>} [options.colors] "#rrggbb" for each atom, or
 *   `null` for the color of its element
 * @returns {Part}
 */
export function moleculePart({ atoms, bonds = [] }, { name = "molecule", style = "ball", material = "model", colors = [] } = {}) {
  readList(atoms, "The atoms").forEach(([symbol, ...position], i) => {
    demand(typeof symbol === "string", `Atom ${i} must begin with the symbol of its element.`);
    readPoint(position, `The position of atom ${i}`);
  });
  readList(bonds, "The bonds").forEach((bond, k) => {
    demand([0, 1].every((end) => Number.isInteger(bond[end]) && atoms[bond[end]]), `Bond ${k} must name two of the ${atoms.length} atoms.`);
  });
  const parts = build(atoms, bonds, {
    style,
    material,
    hydrogenBonds: findHydrogenBondsOf(atoms, bonds),
    colorOf: (i) => (colors[i] ? readColor(colors[i]) : null),
    sourceOf: (i) => ({ kind: "atom", element: atoms[i][0] }),
    bondSourceOf: (k) => ({ kind: "bond", atoms: [bonds[k][0], bonds[k][1]] }),
  });
  return describe(parts, [name], (i) => [0, i])[0];
}

/**
 * The building blocks of a structure as one part each, so that they can move
 * one by one. Bonds between two blocks follow both.
 *
 * The parts are numbered from 0 and also hold `slot`, that of the block, and
 * `center`, the middle of its atoms. Blocks at the edge of the cell are drawn on
 * both sides, so several parts can have the same slot. A click on an atom reports
 * `{ kind: "atom", part, slot, index, element }` with its number in the CIF, one on
 * a bond `{ kind: "bond", part, slot, index, atoms, image }`.
 *
 * The cylinder of a bond has the same in its `source`: `atoms` are the numbers of its
 * two atoms in the CIF, `image` tells how many cells away the second one is, and
 * `slot` is null between two blocks. Its `between` names the two spheres. A bond has a
 * cylinder for each copy that is drawn, and none if its atoms overlap.
 *
 * @param {string} cif as PORMAKE writes it, with bonds
 * @param {object} [options]
 * @param {number[]|null} [options.owners] the slot of every atom, see
 *   `Framework.atom_slots`; without them, every atom is a part of its own
 * @param {number[]} [options.repeats] cells along each axis
 * @param {"ball"|"stick"|"space"|"polyhedra"} [options.style]
 * @param {"model"|"glass"|"matte"} [options.material]
 * @param {Array<string|null>} [options.colors] "#rrggbb" for each atom of the CIF
 * @returns {{parts: Part[], cell: number[][]}} the cell with one vector per row
 */
export function crystalParts(cif, { owners = null, repeats = [1, 1, 1], style = "ball", material = "model", colors = [] } = {}) {
  const crystal = readCif(cif);
  demand(!owners || owners.length === crystal.atoms.length, `There are ${crystal.atoms.length} atoms, but the owners of ${owners?.length}.`);
  readPoint(repeats, "The repeats").forEach((n) => demand(Number.isInteger(n) && n > 0, "The repeats must be whole numbers above 0."));
  const { atoms, bonds, hydrogenBonds, origins, bondOrigins } = drawCrystal(crystal, { owners, repeats });
  const parts = build(atoms, bonds, {
    style,
    material,
    hydrogenBonds,
    colorOf: (i) => (colors[origins[i].index] ? readColor(colors[origins[i].index]) : null),
    sourceOf: (i) => ({ kind: "atom", index: origins[i].index, element: atoms[i][0] }),
    bondSourceOf: (k) => {
      const [slot, other] = bonds[k].map((i) => origins[i].slot);
      return { kind: "bond", slot: slot === other ? slot : null, ...bondOrigins[k] };
    },
  });
  const members = [];
  const places = origins.map(({ piece }, i) => {
    members[piece] ??= [];
    return [piece, members[piece].push(i) - 1];
  });
  const described = describe(parts, members.map((_, piece) => piece), (i) => places[i]);
  return {
    cell: crystal.cell,
    parts: described.map((part, piece) => ({
      ...part,
      slot: origins[members[piece][0]].slot,
      center: scale(members[piece].map((i) => atoms[i].slice(1)).reduce(add), 1 / members[piece].length),
    })),
  };
}

/**
 * The edges of a unit cell as thin steel rods. Clicks go through them.
 *
 * @param {number[][]} cell one vector per row
 * @param {{name?: string|number, radius?: number, base?: number[]}} [options]
 *   `base` is where the cell begins
 * @returns {Part}
 */
export function cellPart(cell, { name = "cell", radius = 0.05, base = [0, 0, 0] } = {}) {
  readList(cell, "The cell").forEach((row, k) => readPoint(row, `Vector ${k} of the cell`));
  demand(cell.length === 3, "The cell must have three vectors.");
  const parts = new Parts();
  parts.cell(cell, readNumber(radius, "The radius", { low: 0 }), { base: readPoint(base, "The base") });
  for (const one of [...parts.spheres, ...parts.cylinders]) one.source = null;
  return describe(parts, [name], (i) => [0, i])[0];
}
