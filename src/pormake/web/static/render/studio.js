// The studio: where the light comes from, and on what the model stands. The
// light is set like for the photograph of a small product: a key light on the
// left above, a wide weak one on the right to open the shadows, and a strip
// behind that draws bright edges.

import { demand, readChoice, readList, readNumber, readObject, readPoint } from "./check.js";
import { cross, dot, mix, scale, smoothstep, unit } from "./math.js";

// Directions are x to the right, y up, z to the camera. Sizes are the half
// width and height that a soft box would have at distance 1.
export const STUDIOS = {
  bright: {
    boxes: [
      { from: [-0.62, 0.95, 0.55], size: [0.24, 0.24], color: [1, 0.965, 0.92], power: 23 },
      { from: [0.95, 0.42, 0.62], size: [0.42, 0.6], color: [0.93, 0.965, 1], power: 1.0 },
      { from: [0.35, 0.55, -0.95], size: [0.75, 0.13], color: [1, 1, 1], power: 4.5 },
    ],
    room: { back: [0.42, 0.425, 0.435], front: [0.03, 0.032, 0.037], top: [0.2, 0.203, 0.21] },
    floor: { radiance: 0.72, roughness: 1, index: 1 },
    backdrop: { high: 0.86, glow: 0 },
    exposure: 1,
    lamp: 2,
  },
  dark: {
    boxes: [
      { from: [-0.62, 0.95, 0.55], size: [0.24, 0.24], color: [1, 0.965, 0.92], power: 14 },
      { from: [0.95, 0.42, 0.62], size: [0.42, 0.6], color: [0.86, 0.93, 1], power: 1.1 },
      { from: [0.35, 0.55, -0.95], size: [0.75, 0.13], color: [0.95, 0.98, 1], power: 7 },
    ],
    room: { back: [0.05, 0.052, 0.056], front: [0.02, 0.021, 0.024], top: [0.3, 0.305, 0.315] },
    floor: { radiance: 0.018, roughness: 0.22, index: 1.5 },
    backdrop: { low: [0.014, 0.015, 0.018], high: 0.7, glow: 0.035 },
    exposure: 1,
    lamp: 2.2,
  },
};
for (const studio of Object.values(STUDIOS)) freeze(studio);

// Pages take a studio as the pattern for their own, which must not change it.
function freeze(value) {
  if (typeof value === "object") Object.values(value).forEach(freeze);
  Object.freeze(value);
}

// Where a page wants the shadows, in the coordinates of the model.
export function readLight(sphere) {
  if (sphere === null) return null;
  readObject(sphere, ["center", "radius"], "The sphere for the light");
  const center = readPoint(sphere.center, "The center of the sphere for the light");
  const radius = readNumber(sphere.radius, "The radius of the sphere for the light");
  demand(radius > 0, "The radius of the sphere for the light must be positive.");
  return { center, radius };
}

// A studio of another page: the name of one, or an object like those above.
export function readStudio(studio, names) {
  if (typeof studio === "string") return readChoice(studio, names, "The studio");
  const what = "The studio";
  const { boxes, room, floor, backdrop } = readObject(studio, Object.keys(STUDIOS.bright), what);
  const above = { low: 0 };
  const color = (value, of) => demand(readPoint(value, of).every((v) => v >= 0), `${of} must not be negative.`);
  demand(readList(boxes, "The boxes of the studio").length === 3, "The studio must have three boxes.");
  boxes.forEach((box, i) => {
    const which = `box ${i} of the studio`;
    readObject(box, ["from", "size", "color", "power"], which);
    readPoint(box.from, `"from" of ${which}`);
    demand(readList(box.size, `The size of ${which}`).length === 2, `The size of ${which} must be [width, height].`);
    for (const v of box.size) readNumber(v, `The size of ${which}`, above);
    color(box.color, `The color of ${which}`);
    readNumber(box.power, `The power of ${which}`, above);
  });
  readObject(room, ["back", "front", "top"], "The room of the studio");
  for (const side of ["front", "top"]) color(room[side], `"${side}" of the room of the studio`);
  if (room.back) color(room.back, `"back" of the room of the studio`);
  readObject(floor, ["radiance", "roughness", "index"], "The floor of the studio");
  readNumber(floor.radiance, "The radiance of the floor", above);
  readNumber(floor.roughness, "The roughness of the floor", { low: 0, high: 1 });
  readNumber(floor.index, "The index of the floor", { low: 1, high: 3 });
  readObject(backdrop, ["low", "high", "glow"], "The backdrop of the studio");
  if (backdrop.low) color(backdrop.low, "The low part of the backdrop");
  readNumber(backdrop.high, "The high part of the backdrop", above);
  readNumber(backdrop.glow, "The glow of the backdrop", above);
  readNumber(studio.exposure, "The exposure of the studio", above);
  readNumber(studio.lamp, "The lamp of the studio", above);
  return studio;
}

// Without a table, some light still comes from below.
const GROUND = 0.42;

const boxShape = (x, y) => {
  const [p, q] = [x * x, y * y];
  return (1 - smoothstep(0.82, 1, (p * p + q * q) ** 0.25)) * (1 - 0.175 * (p + q));
};

function makeBox({ from, size, color, power }) {
  const direction = unit(from);
  // Upright, as if it hung from a stand.
  const right = unit(cross([0, 1, 0], direction));
  return { direction, right, up: cross(direction, right), size, color: scale(color, power) };
}

// The light that arrives from the boxes on a surface with the given normal.
function boxIrradiance(box, normal, steps = 24) {
  const sum = [0, 0, 0];
  const area = (4 * box.size[0] * box.size[1]) / (steps * steps);
  for (let i = 0; i < steps * steps; i += 1) {
    const x = (2 * ((i % steps) + 0.5)) / steps - 1;
    const y = (2 * (Math.floor(i / steps) + 0.5)) / steps - 1;
    const w = box.direction.map((v, k) => v + x * box.size[0] * box.right[k] + y * box.size[1] * box.up[k]);
    const d2 = dot(w, w);
    const share = (area * boxShape(x, y) * Math.max(0, dot(w, normal))) / (d2 * d2);
    for (let k = 0; k < 3; k += 1) sum[k] += share * box.color[k];
  }
  return sum;
}

// The light of the room in a direction, the same as `room` in glsl-common.js
// for the upper half.
function roomAt({ back, front, top }, [, y, z]) {
  return mix(mix(back, front, smoothstep(-0.75, 0.35, z)), top, smoothstep(0.15, 0.95, y));
}

// Of the upper half: what arrives on a table, and the mean.
function measureRoom(room, steps = 48) {
  const onTable = [0, 0, 0];
  const mean = [0, 0, 0];
  for (let i = 0; i < steps * steps; i += 1) {
    const y = ((i % steps) + 0.5) / steps;
    const angle = (2 * Math.PI * (Math.floor(i / steps) + 0.5)) / steps;
    const s = Math.sqrt(1 - y * y);
    const color = roomAt(room, [s * Math.cos(angle), y, s * Math.sin(angle)]);
    for (let k = 0; k < 3; k += 1) {
      onTable[k] += (2 * Math.PI * y * color[k]) / steps ** 2;
      mean[k] += color[k] / steps ** 2;
    }
  }
  return { onTable, mean };
}

// Everything that the shaders need to know about a studio: the name of one, or
// "transparent" for no table, or an object like those in STUDIOS. `view` is how
// far one sees inside of a structure; there is no table then, but a lamp beside
// the camera and some haze, in which the end of the structure disappears.
export function makeStudio(studio, { view = Infinity } = {}) {
  const name = typeof studio === "string" ? studio : "own";
  const isTransparent = name === "transparent";
  const { boxes, room: walls, floor, backdrop, exposure, lamp } = name === "own" ? studio : STUDIOS[isTransparent ? "bright" : name];
  const lights = boxes.map(makeBox);
  const isInside = view < Infinity;
  const table = !isInside && !isTransparent;
  const room = { back: [1, 1, 1].map(() => floor.radiance), ...walls };
  const { onTable, mean } = measureRoom(room);
  const irradiance = lights.map((box) => boxIrradiance(box, [0, 1, 0])).concat([onTable])
    .reduce((sum, one) => sum.map((v, k) => v + one[k]));
  // The table gets the paint that gives it the brightness asked for, so that
  // it passes into the backdrop without an edge.
  const paint = irradiance.map((v) => Math.min(0.95, (Math.PI * floor.radiance) / v));
  const radiance = irradiance.map((v, k) => (v * paint[k]) / Math.PI);
  const low = backdrop.low ?? radiance;
  room.ground = table ? radiance : mean.map((v) => v * GROUND);
  room.mean = mean.map((v, k) => 0.5 * (v + room.ground[k]));
  const powers = lights.map(({ size, color }) => size[0] * size[1] * color[1]);
  const chances = powers.map((power) => power / powers.reduce((a, b) => a + b));
  return {
    name,
    hasTable: table,
    isTransparent,
    isInside,
    lights,
    exposure,
    paint,
    floor,
    room,
    irradiance,
    backdrop: { low, high: low.map((v) => v * backdrop.high), glow: [1, 1.04, 1.12].map((v) => v * backdrop.glow) },
    uniforms() {
      return {
        uBoxDirection: lights.map((box) => box.direction),
        uBoxRight: lights.map((box) => box.right),
        uBoxUp: lights.map((box) => box.up),
        uBoxSize: lights.map((box) => box.size),
        uBoxColor: lights.map((box) => box.color),
        uBoxChance: chances,
        uRoomBack: this.room.back,
        uRoomFront: this.room.front,
        uRoomTop: this.room.top,
        uGround: this.room.ground,
        uBackdropLow: this.backdrop.low,
        uBackdropHigh: this.backdrop.high,
        uGlow: this.backdrop.glow,
        uPaint: paint,
        uTableRoughness: floor.roughness,
        uTableIndex: floor.index,
        uHasTable: table,
        uIsTransparent: isTransparent,
        uHaze: isInside ? 1.6 / view : 0,
        uLamp: lamp,
      };
    },
  };
}

// An even light from everywhere, for the test of the materials: whatever
// absorbs nothing cannot be seen in it.
export function makeFurnace() {
  const studio = makeStudio("transparent");
  const one = [1, 1, 1];
  Object.assign(studio, { name: "furnace", isTransparent: false, room: { back: one, front: one, top: one, ground: one, mean: one } });
  studio.backdrop = { low: one, high: one, glow: [0, 0, 0] };
  for (const light of studio.lights) light.color = [0, 0, 0];
  const uniforms = studio.uniforms.bind(studio);
  studio.uniforms = () => ({ ...uniforms(), uIsTransparent: false });
  return studio;
}

