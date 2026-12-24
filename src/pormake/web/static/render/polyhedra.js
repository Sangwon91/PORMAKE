// Coordination polyhedra: the hull of the atoms around a metal.

import { add, cross, distance, dot, norm, scale, subtract, unit } from "./math.js";

const FLAT = 0.12; // angstrom that corners of one face may differ from its plane

// The faces of the hull of a few points, each as its corners in order. Points
// in one plane give both sides of it.
export function hullFaces(points) {
  const faces = new Map();
  for (let i = 0; i < points.length; i += 1) {
    for (let j = i + 1; j < points.length; j += 1) {
      for (let k = j + 1; k < points.length; k += 1) {
        const normal = cross(subtract(points[j], points[i]), subtract(points[k], points[i]));
        if (norm(normal) < 1e-3) continue;
        const n = unit(normal);
        const heights = points.map((p) => dot(n, subtract(p, points[i])));
        for (const side of [1, -1]) {
          if (heights.some((h) => side * h > FLAT)) continue;
          const corners = heights.flatMap((h, m) => (Math.abs(h) <= FLAT ? [m] : []));
          const key = `${corners} ${points.length === corners.length ? side : ""}`;
          if (!faces.has(key)) faces.set(key, order(points, corners, scale(n, side)));
        }
      }
    }
  }
  // A face may appear with and without a corner that is almost in its plane.
  const all = [...faces.values()];
  return all.filter((face) => !all.some((other) => other.corners.length > face.corners.length
    && dot(other.normal, face.normal) > 0.9 && face.corners.every((corner) => other.corners.includes(corner))));
}

// Corners of a face around its middle, against the clock seen from outside.
function order(points, corners, normal) {
  const middle = scale(corners.map((i) => points[i]).reduce(add), 1 / corners.length);
  const x = unit(subtract(points[corners[0]], middle));
  const y = cross(normal, x);
  const angle = (i) => {
    const f = subtract(points[i], middle);
    return Math.atan2(dot(f, y), dot(f, x));
  };
  return { normal, corners: [...corners].sort((a, b) => angle(a) - angle(b)) };
}

// Polyhedra around all metals with at least four neighbors that are no metals:
// the metal, corners and faces of each.
export function findPolyhedra(atoms, bonds, isMetal) {
  const neighbors = atoms.map(() => []);
  for (const [i, j] of bonds) {
    if (isMetal(i) && !isMetal(j) && atoms[j][0] !== "X") neighbors[i].push(j);
    if (isMetal(j) && !isMetal(i) && atoms[i][0] !== "X") neighbors[j].push(i);
  }
  return neighbors.flatMap((around, center) => {
    if (around.length < 4) return [];
    let points = around.map((i) => atoms[i].slice(1));
    let faces = hullFaces(points);
    if (faces.length === 2) {
      // A square plane becomes a low pyramid with the metal at its top.
      const top = atoms[center].slice(1);
      const height = Math.abs(dot(faces[0].normal, subtract(top, points[0])));
      if (height > FLAT) {
        points = [...points, top];
        faces = hullFaces(points);
      } else {
        faces = [faces[0]];
      }
    }
    return faces.length ? [{ center, points, faces }] : [];
  });
}

// Points, normals and triangles of polyhedra, with flat faces, and their edges.
export function meshPolyhedron({ points, faces }) {
  const mesh = { points: [], normals: [], triangles: [] };
  const edges = new Map();
  for (const { normal, corners } of faces) {
    const first = mesh.points.length / 3;
    corners.forEach((corner, k) => {
      mesh.points.push(...points[corner]);
      mesh.normals.push(...normal);
      if (k > 1) mesh.triangles.push(first, first + k - 1, first + k);
      const next = corners[(k + 1) % corners.length];
      const key = [Math.min(corner, next), Math.max(corner, next)].join();
      if (distance(points[corner], points[next]) > 1e-3) edges.set(key, [points[corner], points[next]]);
    });
  }
  return { ...mesh, edges: [...edges.values()] };
}
