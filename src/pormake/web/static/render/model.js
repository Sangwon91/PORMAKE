// The model as a file for other programs, such as Blender or the viewers of
// phones: binary glTF 2.0 (ISO/IEC 12113). It has to consist of triangles.

import { HIDDEN } from "./scene.js";
import { add, basis, cross, dot, rotate, scale, subtract, unit } from "./math.js";

const METER = 0.01; // of an angstrom, so a large cell fits on a table
// Triangles are spent on atoms and bonds as long as there are few of them:
// up to this many spheres get that many rounds of division and sides of bonds.
const DETAILS = [[400, 3, 24], [4000, 2, 14], [Infinity, 1, 8]];
const [PLASTIC, METAL, GLASS] = [0, 1, 2];

// A sphere of radius 1: an icosahedron whose triangles are divided.
function makeSphere(rounds) {
  const g = (1 + Math.sqrt(5)) / 2;
  const points = [
    [-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g],
    [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1],
  ].map(unit);
  let triangles = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  for (let round = 0; round < rounds; round += 1) {
    const middles = new Map();
    const middle = (i, j) => {
      const key = i < j ? `${i},${j}` : `${j},${i}`;
      if (!middles.has(key)) middles.set(key, points.push(unit(add(points[i], points[j]))) - 1);
      return middles.get(key);
    };
    triangles = triangles.flatMap(([a, b, c]) => {
      const [p, q, r] = [middle(a, b), middle(b, c), middle(c, a)];
      return [[a, p, r], [p, b, q], [r, q, c], [p, q, r]];
    });
  }
  return { points, triangles: triangles.flat() };
}

// The triangles of one material.
class Shape {
  constructor() {
    this.points = [];
    this.normals = [];
    this.triangles = [];
  }

  sphere(center, radius, { points, triangles }) {
    const first = this.points.length;
    for (const p of points) {
      this.points.push(add(center, scale(p, radius)));
      this.normals.push(p);
    }
    for (const i of triangles) this.triangles.push(first + i);
  }

  tube(start, end, radius, sides) {
    const first = this.points.length;
    const [x, y] = basis(unit(subtract(end, start)));
    for (let i = 0; i < sides; i += 1) {
      const angle = (2 * Math.PI * i) / sides;
      const normal = add(scale(x, Math.cos(angle)), scale(y, Math.sin(angle)));
      for (const at of [start, end]) {
        this.points.push(add(at, scale(normal, radius)));
        this.normals.push(normal);
      }
      const [a, b] = [first + 2 * i, first + 2 * ((i + 1) % sides)];
      this.triangles.push(a, b, b + 1, a, b + 1, a + 1);
    }
  }

  // Corners of single triangles, turned so that their front is outside.
  face(corners, normals) {
    const first = this.points.length;
    this.points.push(...corners);
    this.normals.push(...normals);
    const front = cross(subtract(corners[1], corners[0]), subtract(corners[2], corners[0]));
    this.triangles.push(...(dot(front, normals[0]) < 0 ? [first, first + 2, first + 1] : [first, first + 1, first + 2]));
  }
}

// Colors in a scene are linear, as in glTF.
function describeMaterial([r, g, b, kind, roughness, coat, coatRoughness, index]) {
  const isClear = kind === GLASS;
  const isPane = kind > GLASS;
  return {
    pbrMetallicRoughness: {
      baseColorFactor: [r, g, b, isPane ? 0.3 : 1], metallicFactor: kind === METAL ? 1 : 0, roughnessFactor: isPane ? 0.05 : roughness,
    },
    ...(isPane && { alphaMode: "BLEND", doubleSided: true }),
    extensions: {
      ...(kind !== METAL && { KHR_materials_ior: { ior: index } }),
      ...(kind === PLASTIC && coat && { KHR_materials_clearcoat: { clearcoatFactor: coat, clearcoatRoughnessFactor: coatRoughness } }),
      ...(isClear && { KHR_materials_transmission: { transmissionFactor: 1 } }),
    },
  };
}

// Returns the file as a Blob. The model stands on the ground, turned as `turn`
// says.
export function makeGlb(scene, turn) {
  const { primitives, nSpheres, count, meshes, looks } = scene;
  const [, rounds, sides] = DETAILS.find(([most]) => nSpheres <= most);
  const ball = makeSphere(rounds);
  const shapes = new Map();
  const shapeOf = (look) => {
    if (!shapes.has(look)) shapes.set(look, new Shape());
    return shapes.get(look);
  };
  for (let i = 0; i < count; i += 1) {
    const [ax, ay, az, radius, bx, by, bz, look] = primitives.subarray(12 * i, 12 * i + 8);
    if (radius <= HIDDEN) continue;
    const [a, b] = [[ax, ay, az], [bx, by, bz]];
    if (i < nSpheres) {
      shapeOf(look).sphere(a, radius, ball);
      continue;
    }
    const [first, second] = [look % 1024, Math.floor(look / 1024)];
    const middle = scale(add(a, b), 0.5);
    if (first === second) shapeOf(first).tube(a, b, radius, sides);
    else {
      shapeOf(first).tube(a, middle, radius, sides);
      shapeOf(second).tube(middle, b, radius, sides);
    }
  }
  for (const { points, normals, triangles, look } of meshes) {
    const corner = (list, i) => [list[3 * i], list[3 * i + 1], list[3 * i + 2]];
    for (let i = 0; i < triangles.length; i += 3) {
      const three = [triangles[i], triangles[i + 1], triangles[i + 2]];
      shapeOf(look).face(three.map((k) => corner(points, k)), three.map((k) => corner(normals, k)));
    }
  }
  return pack([...shapes].map(([look, shape]) => ({ shape, material: describeMaterial(looks[look]) })), turn);
}

function pack(parts, turn) {
  const low = [Infinity, Infinity, Infinity];
  const high = [-Infinity, -Infinity, -Infinity];
  const turned = parts.map(({ shape }) => shape.points.map((p) => rotate(turn, p)));
  for (const points of turned) {
    for (const p of points) {
      for (let k = 0; k < 3; k += 1) {
        low[k] = Math.min(low[k], p[k]);
        high[k] = Math.max(high[k], p[k]);
      }
    }
  }
  const foot = [(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2];
  const [buffers, bufferViews, accessors, primitives] = [[], [], [], []];
  let length = 0;
  const store = (data, target, about) => {
    bufferViews.push({ buffer: 0, byteOffset: length, byteLength: data.byteLength, target });
    buffers.push(data);
    length += data.byteLength;
    return accessors.push({ bufferView: bufferViews.length - 1, byteOffset: 0, ...about }) - 1;
  };
  const vectors = (list) => {
    const data = new Float32Array(3 * list.length);
    list.forEach((v, i) => data.set(v, 3 * i));
    return data;
  };
  parts.forEach(({ shape }, i) => {
    const points = vectors(turned[i].map((p) => scale(subtract(p, foot), METER)));
    const [min, max] = [Math.min, Math.max].map((best) => [0, 1, 2].map((k) => {
      let value = points[k];
      for (let at = k; at < points.length; at += 3) value = best(value, points[at]);
      return value;
    }));
    const about = { componentType: 5126, count: shape.points.length, type: "VEC3" };
    primitives.push({
      attributes: {
        POSITION: store(points, 34962, { ...about, min, max }),
        NORMAL: store(vectors(shape.normals.map((n) => unit(rotate(turn, n)))), 34962, about),
      },
      indices: store(Uint32Array.from(shape.triangles), 34963, { componentType: 5125, count: shape.triangles.length, type: "SCALAR" }),
      material: i,
    });
  });
  const json = {
    asset: { version: "2.0", generator: "PORMAKE" },
    extensionsUsed: [...new Set(parts.flatMap(({ material }) => Object.keys(material.extensions)))],
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, name: "PORMAKE" }], meshes: [{ primitives }],
    materials: parts.map(({ material }) => material), buffers: [{ byteLength: length }], bufferViews, accessors,
  };
  const text = new TextEncoder().encode(JSON.stringify(json));
  const padding = new Uint8Array((4 - (text.length % 4)) % 4).fill(32);
  const size = text.length + padding.length;
  const head = Uint32Array.of(0x46546c67, 2, 28 + size + length, size, 0x4e4f534a);
  return new Blob([head, text, padding, Uint32Array.of(length, 0x004e4942), ...buffers], { type: "model/gltf-binary" });
}
