// Reads the CIF files that PORMAKE writes, so that the view shows exactly what
// is downloaded.

import { cross, dot, unit } from "./math.js";

// Atoms are numbered as in the file. A bond [i, j, image] joins atom i to the
// copy of atom j that is `image` cells away.
export function readCif(text) {
  const lines = text.split("\n").map((line) => line.trim()).filter((line) => line && !line.startsWith("#"));
  const number = (key) => {
    const line = lines.find((one) => one.startsWith(key));
    if (!line) throw new Error(`The CIF has no ${key}.`);
    return Number(line.split(/\s+/)[1]);
  };
  const [a, b, c] = ["a", "b", "c"].map((k) => number(`_cell_length_${k}`));
  const [alpha, beta, gamma] = ["alpha", "beta", "gamma"].map((k) => number(`_cell_angle_${k}`) * Math.PI / 180);
  const cx = Math.cos(beta);
  const cy = (Math.cos(alpha) - Math.cos(beta) * Math.cos(gamma)) / Math.sin(gamma);
  const cell = [
    [a, 0, 0],
    [b * Math.cos(gamma), b * Math.sin(gamma), 0],
    [c * cx, c * cy, c * Math.sqrt(1 - cx * cx - cy * cy)],
  ];

  const rows = (first) => {
    const start = lines.indexOf(first);
    if (start < 0) return [];
    let i = start;
    while (lines[i].startsWith("_")) i += 1;
    const found = [];
    for (; i < lines.length && !/^(loop_|_|data_)/.test(lines[i]); i += 1) found.push(lines[i].split(/\s+/));
    return found;
  };

  const indexOf = new Map();
  const atoms = rows("_atom_site_label").map(([label, symbol, ...rest], index) => {
    indexOf.set(label, index);
    return { symbol, fraction: rest.slice(0, 3).map(Number) };
  });
  const bonds = rows("_geom_bond_atom_site_label_1").map(([label1, label2, , symmetry]) => {
    const image = symmetry === "." ? [0, 0, 0] : [...symmetry.split("_")[1]].map((digit) => Number(digit) - 5);
    return [indexOf.get(label1), indexOf.get(label2), image];
  });
  return { cell, atoms, bonds };
}

// Turns a cell so that c points along z.
export function turnUpright(cell) {
  const z = unit(cell[2]);
  const y = unit(cross(z, cell[0]));
  const axes = [cross(y, z), y, z];
  return cell.map((v) => axes.map((axis) => dot(axis, v)));
}
