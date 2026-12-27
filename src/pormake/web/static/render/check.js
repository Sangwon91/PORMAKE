// Checks what other pages hand over, with errors that say what is wrong.
//
// Every message, and every name of a thing in one, is a string or a function that
// returns it. Thousands of values are read for one frame of a moving scene, and
// writing a sentence for each takes longer than reading it.

const say = (text) => (typeof text === "function" ? text() : text);
const show = (value) => {
  if (typeof value === "string") return `"${value}"`;
  if (Array.isArray(value)) return `[${value.map(show).join(", ")}]`;
  return typeof value === "object" && value ? "an object" : String(value);
};

export function demand(isRight, message) {
  if (isRight) return;
  const text = say(message);
  throw new Error(text[0].toUpperCase() + text.slice(1));
}

const isList = (value) => Array.isArray(value) || (ArrayBuffer.isView(value) && !(value instanceof DataView));

// An object with no other keys than the known ones: a name with a mistake would
// be left out without a word.
export function readObject(value, known, what) {
  demand(typeof value === "object" && value !== null && !isList(value), () => `${say(what)} must be an object, not ${show(value)}.`);
  for (const key of Object.keys(value)) {
    demand(known.includes(key), () => `${say(what)} has "${key}", which nobody knows. Known are ${known.join(", ")}.`);
  }
  return value;
}

export function readList(value, what) {
  demand(isList(value), () => `${say(what)} must be a list, not ${show(value)}.`);
  return value;
}

export function readNumber(value, what, { low = -Infinity, high = Infinity } = {}) {
  demand(Number.isFinite(value) && value >= low && value <= high, () => {
    const range = Number.isFinite(high) ? ` from ${low} to ${high}` : Number.isFinite(low) ? ` of at least ${low}` : "";
    return `${say(what)} must be a number${range}, not ${show(value)}.`;
  });
  return value;
}

// So many numbers, as an array of its own.
function readNumbers(value, axes, what) {
  const isRight = isList(value) && value.length === axes.length && axes.every((_, i) => Number.isFinite(value[i]));
  demand(isRight, () => `${say(what)} must be [${axes.join(", ")}], not ${show(value)}.`);
  return Array.from(value);
}

const IN_PICTURE = ["x", "y"];
const IN_SPACE = ["x", "y", "z"];
export const readSpot = (value, what) => readNumbers(value, IN_PICTURE, what);
export const readPoint = (value, what) => readNumbers(value, IN_SPACE, what);

// A turn as a quaternion of length 1.
export function readTurn(value, what) {
  const length = isList(value) && value.length === 4 ? Math.hypot(...value) : 0;
  demand(length > 1e-6 && Number.isFinite(length), () => `${say(what)} must be a quaternion [x, y, z, w], not ${show(value)}.`);
  return Array.from(value, (v) => v / length);
}

export function readChoice(value, known, what) {
  demand(known.includes(value), () => `${say(what)} must be ${known.map(show).join(" or ")}, not ${show(value)}.`);
  return value;
}
