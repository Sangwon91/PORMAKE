// A scene that another page describes by plain data, and whose parts can move.
// viewer.js says what the data look like.

import { HIDDEN, GLASS, METAL, PLASTIC, Scene, THIN, bridge, packFaces, paint } from "./scene.js";
import { demand, readChoice, readList, readNumber, readObject, readPoint, readTurn } from "./check.js";
import { add, distance, hexToRgb, rotate, subtract, toLinear } from "./math.js";

const KINDS = { plastic: PLASTIC, metal: METAL, glass: GLASS, pane: THIN };
const KNOWN = {
  part: ["name", "spheres", "cylinders", "meshes", "turn", "shift", "about", "slot", "center"],
  sphere: ["center", "radius", "look", "source"],
  cylinder: ["between", "start", "end", "radius", "look", "seams", "source"],
  mesh: ["points", "normals", "triangles", "look"],
  look: ["color", "kind", "roughness", "coat", "coatRoughness", "index"],
  move: ["part", "turn", "shift", "about", "spheres", "cylinders"],
  movedSphere: ["index", "center", "radius", "look"],
  movedCylinder: ["index", "start", "end", "radius", "look"],
};
const MOST_LOOKS = 1024; // that fit into a number of `Scene`
const nameOf = (part) => `part ${JSON.stringify(part)}`;

// ------------------------------------------------------------------- reading

// A look as the numbers that `Parts.look` stores. What is read has its name as a
// function here and below, see check.js.
function readLook(look, what, kinds) {
  readObject(look, KNOWN.look, what);
  const kind = readChoice(look.kind ?? "plastic", kinds, () => `The kind of ${what()}`);
  const { color } = look;
  const isHex = typeof color === "string" && /^#[0-9a-f]{6}$/i.test(color);
  demand(isHex || Array.isArray(color), () => `The color of ${what()} must be "#rrggbb" or three shares of light.`);
  const light = isHex ? toLinear(hexToRgb(color)) : readPoint(color, () => `The color of ${what()}`);
  demand(light.every((v) => v >= 0 && v <= 1), () => `The color of ${what()} must have shares from 0 to 1.`);
  const share = (key, usual, low = 0, high = 1) => readNumber(look[key] ?? usual, () => `"${key}" of ${what()}`, { low, high });
  return [
    ...(isHex && kind === "plastic" ? paint(light) : light), KINDS[kind],
    share("roughness", 0.4), share("coat", 0), share("coatRoughness", 0.1), share("index", 1.5, 1, 3),
  ];
}
const ofSolid = (look, what) => readLook(look, what, ["plastic", "metal", "glass"]);
const ofBoth = (look, what) => (Array.isArray(look) ? look : [look, look]).map((one) => ofSolid(one, what));

// What a click reports: what the page says about a thing, and where it is.
function sourceOf(own, kind, { name, slot }, index) {
  if (own === null) return null;
  demand(own === undefined || typeof own === "object", () => `The source of ${kind} ${index} of ${nameOf(name)} must be an object or null.`);
  return { kind, part: name, index, ...(slot === undefined ? {} : { slot }), ...own };
}

// All numbers of a sphere are those of the whole scene. `home` holds places
// before the part moved.
function readParts(list) {
  const parts = new Map();
  const spheres = [];
  const cylinders = [];
  const meshes = [];
  readList(list, "The parts").forEach((one, i) => {
    const name = one?.name ?? i;
    const what = () => nameOf(name);
    readObject(one, KNOWN.part, what);
    demand(["string", "number"].includes(typeof name), () => `The name of a part must be a string or a number, not ${typeof name}.`);
    demand(!parts.has(name), () => `${what()} is there twice.`);
    const part = { name, slot: one.slot, turn: [0, 0, 0, 1], shift: [0, 0, 0], about: [0, 0, 0], ...readPose(one, what) };
    Object.assign(part, { spheres: [], cylinders: [], meshes: [], touching: new Set() });
    parts.set(name, part);
    readList(one.spheres ?? [], () => `The spheres of ${what()}`).forEach((sphere, k) => {
      const which = () => `sphere ${k} of ${what()}`;
      readObject(sphere, KNOWN.sphere, which);
      part.spheres.push(spheres.length);
      spheres.push({
        part,
        home: readPoint(sphere.center, () => `The center of ${which()}`),
        radius: readNumber(sphere.radius, () => `The radius of ${which()}`, { low: 0 }),
        finish: ofSolid(sphere.look, () => `the look of ${which()}`),
        source: sourceOf(sphere.source, "sphere", part, k),
      });
    });
    readList(one.meshes ?? [], () => `The meshes of ${what()}`).forEach((mesh, k) => {
      meshes.push(readMesh(mesh, () => `mesh ${k} of ${what()}`, part));
      part.meshes.push(meshes.length - 1);
    });
  });
  // Cylinders may join spheres of parts that come later in the list.
  list.forEach((one, i) => {
    const part = parts.get(one.name ?? i);
    const what = () => nameOf(part.name);
    readList(one.cylinders ?? [], () => `The cylinders of ${what()}`).forEach((cylinder, k) => {
      const which = () => `cylinder ${k} of ${what()}`;
      readObject(cylinder, KNOWN.cylinder, which);
      const { between, look, seams } = cylinder;
      const isBetween = between !== undefined;
      demand(isBetween !== (cylinder.start !== undefined || cylinder.end !== undefined), () => `${which()} needs either "between" or "start" and "end".`);
      demand(isBetween || look, () => `${which()} needs a look, as it follows no spheres.`);
      const ends = isBetween ? readEnds(between, parts, part, which) : null;
      const at = cylinders.length;
      part.cylinders.push(at);
      for (const { touching } of [part, ...(ends ?? []).map((id) => spheres[id].part)]) touching.add(at);
      cylinders.push({
        part,
        ends,
        home: isBetween ? null : ["start", "end"].map((key) => readPoint(cylinder[key], () => `The ${key} of ${which()}`)),
        thickness: readNumber(cylinder.radius, () => `The radius of ${which()}`, { low: 0 }),
        finishes: look ? ofBoth(look, () => `the look of ${which()}`) : null,
        probes: ends ?? [-1, -1],
        seams: readNumber(seams ?? (isBetween ? 3 : 0), () => `"seams" of ${which()}`, { low: 0, high: 7 }),
        source: sourceOf(cylinder.source, "cylinder", part, k),
      });
    });
  });
  return { parts, spheres, cylinders, meshes };
}

function readPose(one, what) {
  const pose = {};
  if (one.turn !== undefined) pose.turn = readTurn(one.turn, () => `The turn of ${what()}`);
  for (const key of ["shift", "about"]) {
    if (one[key] !== undefined) pose[key] = readPoint(one[key], () => `"${key}" of ${what()}`);
  }
  return pose;
}

function readEnds(between, parts, part, which) {
  const what = () => `"between" of ${which()}`;
  demand(readList(between, what).length === 2, () => `${what()} must name two spheres.`);
  return between.map((end) => {
    const [name, index] = Array.isArray(end) ? end : [part.name, end];
    demand(parts.has(name), () => `${which()} ends at part ${JSON.stringify(name)}, which is not there.`);
    return findOne(parts.get(name), "spheres", index, what);
  });
}

function findOne(part, key, index, which) {
  const { length } = part[key];
  demand(Number.isInteger(index) && index >= 0 && index < length, () => `${which()} names ${index} of the ${key} of ${nameOf(part.name)}, but there are ${length}.`);
  return part[key][index];
}

// What a change says about a sphere or cylinder, under the names of `readParts`.
function readMovedSphere({ center, radius, look }, _, which) {
  const news = {};
  if (center !== undefined) news.home = readPoint(center, () => `The center of ${which()}`);
  if (radius !== undefined) news.radius = Math.max(HIDDEN, readNumber(radius, () => `The radius of ${which()}`, { low: 0 }));
  if (look !== undefined) news.finish = ofSolid(look, () => `the look of ${which()}`);
  return news;
}

function readMovedCylinder({ start, end, radius, look }, { home }, which) {
  const news = {};
  if (start !== undefined || end !== undefined) {
    demand(home, () => `${which()} follows two spheres, so it has no "start" and "end".`);
    news.home = [readPoint(start ?? home[0], () => `The start of ${which()}`), readPoint(end ?? home[1], () => `The end of ${which()}`)];
  }
  if (radius !== undefined) news.thickness = readNumber(radius, () => `The radius of ${which()}`, { low: 0 });
  if (look !== undefined) news.finishes = ofBoth(look, () => `the look of ${which()}`);
  return news;
}

function readMesh(mesh, which, part) {
  readObject(mesh, KNOWN.mesh, which);
  const [points, normals, triangles] = ["points", "normals", "triangles"].map((key) => readList(mesh[key], () => `"${key}" of ${which()}`));
  demand(points.length % 3 === 0 && normals.length === points.length, () => `${which()} needs three numbers for each point, and as many for the normals.`);
  demand(triangles.length % 3 === 0 && triangles.every((i) => i >= 0 && i < points.length / 3), () => `${which()} has triangles without three known points.`);
  demand(points.every(Number.isFinite) && normals.every(Number.isFinite), () => `${which()} has points or normals that are no numbers.`);
  return { part, home: { points, normals }, triangles, finish: readLook({ kind: "pane", index: 1.28, ...mesh.look }, () => `the look of ${which()}`, ["pane"]) };
}

// ------------------------------------------------------------------- placing

const posed = ({ turn, shift, about }, point) => add(add(about, rotate(turn, subtract(point, about))), shift);

function placeSphere(sphere) {
  sphere.center = posed(sphere.part, sphere.home);
}

// A cylinder without length or without one of its spheres shrinks to a point.
function placeCylinder(cylinder, spheres) {
  const { ends, thickness } = cylinder;
  const [start, end] = ends ? ends.map((id) => spheres[id].center) : cylinder.home.map((point) => posed(cylinder.part, point));
  let shown = distance(start, end) > 1e-6 && thickness > HIDDEN ? [start, end] : null;
  if (shown && ends) {
    const [p, q] = ends.map((id) => spheres[id]);
    shown = p.radius > HIDDEN && q.radius > HIDDEN ? bridge(p, q, thickness) : null;
  }
  Object.assign(cylinder, shown
    ? { start: shown[0], end: shown[1], radius: thickness }
    : { start, end: add(start, [0, 0, HIDDEN]), radius: HIDDEN });
}

function placeMesh(mesh) {
  const { part, home } = mesh;
  const each = (values, act) => {
    const placed = new Float32Array(values.length);
    for (let i = 0; i < values.length; i += 3) placed.set(act([values[i], values[i + 1], values[i + 2]]), i);
    return placed;
  };
  mesh.points = each(home.points, (point) => posed(part, point));
  mesh.normals = each(home.normals, (normal) => rotate(part.turn, normal));
}

// Gives every look a number, and the numbers to what has it. Equal looks become one
// object, so that they are compared number by number only once.
function numberLooks({ spheres, cylinders, meshes }) {
  const numbers = new Map(); // of these objects, and of what they hold as text
  const looks = [];
  const numberOf = (finish) => {
    const known = numbers.get(finish);
    if (known !== undefined) return known;
    const text = finish.join();
    const number = numbers.get(text) ?? looks.push(finish) - 1;
    numbers.set(text, number).set(finish, number);
    return number;
  };
  for (const thing of [...spheres, ...meshes]) {
    thing.look = numberOf(thing.finish);
    thing.finish = looks[thing.look];
  }
  for (const cylinder of cylinders) {
    cylinder.looks = (cylinder.finishes ?? cylinder.ends.map((id) => spheres[id].finish)).map(numberOf);
    if (cylinder.finishes) cylinder.finishes = cylinder.looks.map((number) => looks[number]);
  }
  demand(looks.length <= MOST_LOOKS, () => `A scene can have ${MOST_LOOKS} different looks, not ${looks.length}.`);
  return looks;
}

const cornersOf = (meshes) => {
  const corners = new Float32Array(meshes.reduce((sum, { points }) => sum + points.length, 0));
  let at = 0;
  for (const { points } of meshes) {
    corners.set(points, at);
    at += points.length;
  }
  return corners;
};

export class OwnScene extends Scene {
  constructor(list, { description = null } = {}) {
    const model = readParts(list);
    const { spheres, cylinders, meshes } = model;
    spheres.forEach(placeSphere);
    cylinders.forEach((cylinder) => placeCylinder(cylinder, spheres));
    meshes.forEach(placeMesh);
    for (const sphere of spheres) sphere.radius = Math.max(sphere.radius, HIDDEN);
    super({ spheres, cylinders, meshes, looks: numberLooks(model) }, {
      kind: "parts", unitLength: 1, corners: cornersOf(meshes), description, isRough: false,
    });
    this.model = model;
  }

  describe() {
    const { size } = this.model.parts;
    return this.description ?? `Model of ${size} ${size === 1 ? "part" : "parts"}.`;
  }

  // Moves and changes parts, see `Viewer.move`. Nothing happens if anything is
  // wrong. Returns whether there is something new to see. Until `settle`, the
  // ball around the scene is large enough but not as small as it could be.
  move(changes) {
    const plans = readList(changes, "The changes").map((change) => this.#readMove(change));
    const { spheres, cylinders, meshes } = this.model;
    const [touched, turned] = [new Set(), new Set()];
    let isPainted = false;
    for (const { part, pose, news } of plans) {
      touched.add(part);
      if (Object.keys(pose).length) turned.add(part);
      Object.assign(part, pose);
      for (const [thing, values] of news) {
        isPainted ||= "finish" in values || "finishes" in values;
        Object.assign(thing, values);
      }
    }
    let isMoved = false;
    const rods = new Set();
    for (const part of touched) {
      for (const id of part.spheres) {
        const sphere = spheres[id];
        placeSphere(sphere);
        isMoved = this.#write(id, sphere.center, sphere.center, sphere.radius) || isMoved;
      }
      for (const id of part.touching) rods.add(id);
    }
    for (const id of rods) {
      const cylinder = cylinders[id];
      placeCylinder(cylinder, spheres);
      isMoved = this.#write(spheres.length + id, cylinder.start, cylinder.end, cylinder.radius) || isMoved;
    }
    const own = [...turned].flatMap((part) => part.meshes.map((id) => meshes[id]));
    own.forEach(placeMesh);
    if (isPainted) this.#paint();
    if (own.length) {
      this.corners = cornersOf(meshes);
      for (let at = 0; at < this.corners.length; at += 3) this.#reach(this.corners.subarray(at, at + 3), 0);
    }
    if (own.length || (isPainted && meshes.length)) this.faces = packFaces(meshes);
    if (!isMoved && !isPainted && !own.length) return false;
    this.isRough = true;
    this.revision += 1;
    return true;
  }

  // To be called when nothing moves any more: the scene is as if it had been
  // made where its parts are now.
  settle() {
    const { spheres, cylinders } = this.model;
    this.color = this.meanColor([...spheres, ...cylinders]);
    this.measure();
    this.isRough = false;
  }

  #readMove(change) {
    readObject(change, KNOWN.move, "A change");
    const { parts } = this.model;
    const part = parts.get(change.part);
    demand(part, () => {
      const names = [...parts.keys()].slice(0, 9).map((name) => JSON.stringify(name));
      return `There is no part ${JSON.stringify(change.part)}. There are ${names.join(", ")}${parts.size > 9 ? ", …" : ""}.`;
    });
    const what = () => nameOf(part.name);
    const news = [];
    const read = (key, known, act) => {
      for (const one of readList(change[key] ?? [], () => `The ${key} of a change of ${what()}`)) {
        readObject(one, known, () => `A change of the ${key} of ${what()}`);
        const thing = this.model[key][findOne(part, key, one.index, () => "A change")];
        news.push([thing, act(one, thing, () => `${key.slice(0, -1)} ${one.index} of ${what()}`)]);
      }
    };
    read("spheres", KNOWN.movedSphere, readMovedSphere);
    read("cylinders", KNOWN.movedCylinder, readMovedCylinder);
    return { part, pose: readPose(change, what), news };
  }

  // Returns whether anything is different.
  #write(id, a, b, radius) {
    const { primitives } = this;
    const at = 12 * id;
    let isNew = false;
    const put = (i, value) => {
      const before = primitives[i];
      primitives[i] = value;
      isNew ||= primitives[i] !== before;
    };
    for (let k = 0; k < 3; k += 1) {
      put(at + k, a[k]);
      put(at + 4 + k, b[k]);
    }
    put(at + 3, radius);
    if (isNew && radius > HIDDEN) {
      this.#reach(a, radius);
      this.#reach(b, radius);
    }
    return isNew;
  }

  #reach(point, radius) {
    this.radius = Math.max(this.radius, distance(point, this.center) + radius);
  }

  #paint() {
    const { spheres, cylinders } = this.model;
    this.looks = numberLooks(this.model);
    this.palette = new Float32Array(this.looks.flat());
    this.hasGlass = this.looks.some((look) => look[3] === GLASS);
    [...spheres, ...cylinders].forEach(({ look, looks }, i) => {
      this.primitives[12 * i + 7] = look ?? looks[0] + 1024 * looks[1];
    });
  }
}
