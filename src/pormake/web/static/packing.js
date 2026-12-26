// How the finished structure is packed: its layers on top of each other, or
// several nets of it in each other.
//
// Whether nets have room is known only once one of them is built, so the
// server is asked for that.

import {
  MAX_NETS, PACKING, SLIPPED, buildOrder, fingerprint, packable, state, withoutPacking,
} from "./choices.js";
import { $, make, makeSvg, plural, readLines, reportTo, request } from "./common.js";

// The nodes of the drawings are 20 apart, and `steps` says how far to the right
// the second and the third layer are.
const STACKINGS = [
  { name: "", title: "Eclipsed", text: "right above each other", steps: [0, 0] },
  { name: "inclined", title: "Inclined", text: "each a little further", steps: [4, 8] },
  { name: "serrated", title: "Serrated", text: "a little back and forth", steps: [4, 0] },
  { name: "staggered", title: "Staggered", text: "nodes above pores, back and forth", steps: [10, 0] },
  { name: "abc", title: "ABC", text: "nodes above pores, always further", steps: [20 / 3, 40 / 3] },
];
const NUMBERS = { slip: [0, 100], direction: [-360, 360], spacing: [0.1, 1000] };

let page = {}; // what the page does for this module, see connectPacking()
let counting = { key: "", request: new AbortController() }; // what room was asked for

// Three layers seen from the side, with their nodes as dots.
function drawStacking(steps) {
  const layers = [0, ...steps].flatMap((shift, i) => {
    const y = 28 - 11 * i;
    const nodes = [-10, 10, 30, 50, 70].map((x) => makeSvg("circle", { cx: x + shift, cy: y, r: 2.6 }));
    return [makeSvg("line", { x1: 0, x2: 64, y1: y, y2: y }), ...nodes];
  });
  return makeSvg("svg", { viewBox: "0 0 64 34", width: 64, height: 34, "aria-hidden": "true" }, ...layers);
}

function makeStackings() {
  return STACKINGS.map(({ name, title, text, steps }) => {
    const radio = make("input", { type: "radio", name: "stacking", value: name });
    radio.addEventListener("change", () => choose({ stacking: name }));
    return make("label", {}, radio, drawStacking(steps),
      make("span", {}, make("strong", { textContent: title }), make("span", { className: "detail", textContent: text })));
  });
}

export function drawPacking() {
  const kind = packable();
  const { packing } = state;
  const isPacked = packing.nets > 1 || packing.stacking !== "" || packing.spacing !== null;
  $("packing").hidden = !kind;
  $("packing-title").textContent = kind === "layers" ? "Stack the layers" : "Put nets into each other";
  $("packing").open ||= Boolean(kind) && isPacked;
  $("pack-layers").hidden = kind !== "layers";
  $("pack-nets").hidden = kind !== "nets";
  for (const radio of document.querySelectorAll("#stackings input")) radio.checked = radio.value === packing.stacking;
  $("slip-choice").hidden = !SLIPPED.includes(packing.stacking);
  for (const name of [...Object.keys(NUMBERS), "nets"]) {
    if ($(name) !== document.activeElement) $(name).value = packing[name] ?? "";
  }
  $("inverted").checked = packing.inverted;
  $("inverted").disabled = packing.nets < 2;
  // Each of many structures has an answer of its own.
  $("room").hidden = state.area === "many";
  forgetRoom();
}

const choose = (changes) => page.change(() => Object.assign(state.packing, changes));

function chooseNumber(name) {
  const [low, high] = NUMBERS[name];
  const text = $(name).value.trim();
  const value = text === "" ? PACKING[name] : Math.min(high, Math.max(low, Number(text)));
  choose({ [name]: value });
  $(name).value = value ?? "";
}

export function chooseNets(nets, more = {}) {
  const value = Math.min(MAX_NETS, Math.max(1, Math.round(nets) || 1));
  choose({ nets: value, ...(value === 1 && { inverted: false }), ...more });
  $("nets").value = value;
}

const roomKey = () => fingerprint([withoutPacking(buildOrder()), state.arrangement]);

// The answer holds for the structure that it was asked for.
function forgetRoom() {
  if (!counting.key || counting.key === roomKey()) return;
  counting.request.abort();
  counting.key = "";
  $("room-answer").textContent = "";
  $("room").disabled = false;
}

async function countRoom() {
  if (!page.isComplete()) return;
  counting = { key: roomKey(), request: new AbortController() };
  const { signal } = counting.request;
  $("room").disabled = true;
  $("room-answer").textContent = "Looking for room…";
  await reportTo("packing-message", async () => {
    const { arrangement } = state;
    const response = await request("/api/builds/room", { body: { ...buildOrder(), arrangement }, signal });
    let answer;
    for await (const line of readLines(response)) answer = line;
    signal.throwIfAborted();
    $("room-answer").textContent = answer?.room_for ? describeRoom(answer) : "";
    if (!answer?.room_for) throw new Error(answer?.error ?? "The search stopped without a result.");
  });
  if (signal.aborted) return;
  if ($("packing-message").textContent) $("room-answer").textContent = "";
  $("room").disabled = false;
}

// The nets of real crystals are rarely closer than this part of the van der Waals distance.
const USUAL_ROOM = 0.95;

function describeRoom({ room_for: n, inverted, room }) {
  if (n === 1) return "There is no room for a second net, inverted or not.";
  if (room < USUAL_ROOM) {
    const which = inverted ? "A second net has room if it is inverted" : `${plural(n, "net")} have room`;
    return `${which}, but only just: their atoms come as close as ${Math.round(100 * room)}% of the van der Waals distance.`;
  }
  if (inverted) return "A second net has room if it is inverted. Real materials often have one only.";
  const most = n < MAX_NETS ? `Up to ${plural(n, "net")}` : `${n} nets or more`;
  return `${most} have room. Real materials often have fewer.`;
}

let offered = {}; // the nets that have room after a build without

// Offers the number of nets that has room after a build without.
export function offerNets({ nets, inverted = false } = {}) {
  offered = { nets, inverted };
  $("fewer-nets").hidden = !nets;
  if (nets) $("fewer-nets").textContent = `Use ${plural(nets, "net")}${inverted ? ", one inverted" : ""}`;
}

export function connectPacking(callbacks) {
  page = callbacks;
  $("stackings").replaceChildren(...makeStackings());
  for (const name of Object.keys(NUMBERS)) $(name).addEventListener("change", () => chooseNumber(name));
  $("nets").addEventListener("change", () => chooseNets(Number($("nets").value)));
  $("inverted").addEventListener("change", () => choose({ inverted: $("inverted").checked }));
  $("room").addEventListener("click", countRoom);
  $("fewer-nets").addEventListener("click", () => {
    chooseNets(offered.nets, { inverted: offered.inverted });
  });
}
