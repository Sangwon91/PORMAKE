// Checks what other pages hand over, with errors that say what is wrong.

const show = (value) => {
  if (typeof value === "string") return `"${value}"`;
  if (Array.isArray(value)) return `[${value.map(show).join(", ")}]`;
  return typeof value === "object" && value ? "an object" : String(value);
};

export function demand(isRight, message) {
  if (!isRight) throw new Error(message[0].toUpperCase() + message.slice(1));
}

const isList = (value) => Array.isArray(value) || (ArrayBuffer.isView(value) && !(value instanceof DataView));

// An object with no other keys than the known ones: a name with a mistake would
// be left out without a word.
export function readObject(value, known, what) {
  demand(typeof value === "object" && value !== null && !isList(value), `${what} must be an object, not ${show(value)}.`);
  const other = Object.keys(value).find((key) => !known.includes(key));
  demand(other === undefined, `${what} has "${other}", which nobody knows. Known are ${known.join(", ")}.`);
  return value;
}

export function readList(value, what) {
  demand(isList(value), `${what} must be a list, not ${show(value)}.`);
  return value;
}

export function readNumber(value, what, { low = -Infinity, high = Infinity } = {}) {
  const range = Number.isFinite(high) ? ` from ${low} to ${high}` : Number.isFinite(low) ? ` of at least ${low}` : "";
  demand(Number.isFinite(value) && value >= low && value <= high, `${what} must be a number${range}, not ${show(value)}.`);
  return value;
}

// Three numbers, as an array of its own.
export function readPoint(value, what) {
  demand(isList(value) && value.length === 3 && [...value].every(Number.isFinite), `${what} must be [x, y, z], not ${show(value)}.`);
  return [...value];
}

// A turn as a quaternion of length 1.
export function readTurn(value, what) {
  const length = isList(value) && value.length === 4 ? Math.hypot(...value) : 0;
  demand(length > 1e-6 && Number.isFinite(length), `${what} must be a quaternion [x, y, z, w], not ${show(value)}.`);
  return Array.from(value, (v) => v / length);
}

export function readChoice(value, known, what) {
  demand(known.includes(value), `${what} must be ${known.map(show).join(" or ")}, not ${show(value)}.`);
  return value;
}
