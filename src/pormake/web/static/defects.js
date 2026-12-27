// Linkers and clusters that are taken out: one by one, or as many of a type as
// somebody asks for, which chance chooses.
//
// What chance chooses is known to the server alone. It is asked whenever the
// Python code is, and says it in `state.missing`.

import {
  drawableTypes, factsOf, isAmount, isCap, isNodeType, placeOfSlot, slotsOf, state, takeOut,
} from "./choices.js";
import { $, capitalize, make, plural, reportTo } from "./common.js";

// What often closes an open end. All other elements are below.
const USUAL = { H: "Hydrogen (H)", F: "Fluorine (F)", Cl: "Chlorine (Cl)", Br: "Bromine (Br)" };
const MAX_SEED = 999999;

let chosenType; // what somebody chose to draw from; else the first type
let page = {}; // what the page does for this module, see connectDefects()

// Slots without their block, with those that chance or a node took along.
export const missingSlots = () => new Set([...(state.missing?.slots ?? []), ...state.removed]);

export const countMissing = (place, missing) => slotsOf(place).filter((slot) => missing.has(slot)).length;

const choiceOf = (value, textContent) => make("option", { value, textContent });
const nameOfType = (type) => (isNodeType(type) ? `node ${type}` : type.startsWith("-") ? `edge class ${type}` : `edge ${type}`);
const drawnThing = (type) => (isNodeType(type) ? "node" : "linker");

// A class that is drawn from for itself no longer counts for its type.
const isShared = (type) => state.net.edge_types.some((each) => each.type === type
  && each.classes.some((one) => one.type in state.drawn));

export function drawDefects() {
  $("defects").open ||= state.removed.size > 0 || Object.keys(state.drawn).length > 0;
  drawTypes();
  drawOut();
  drawCaps();
  drawProblem();
  drawButton();
}

function drawTypes() {
  const types = drawableTypes();
  $("draw-type").replaceChildren(...types.map((type) => choiceOf(type, nameOfType(type))));
  if (types.includes(chosenType)) $("draw-type").value = chosenType;
  $("draw-type-choice").hidden = types.length < 2;
  $("draw-row").hidden = !types.length;
  $("draw-hint").hidden = types.some((type) => !isNodeType(type));
  drawUnits();
}

function drawUnits() {
  const things = `${drawnThing($("draw-type").value)}s`;
  for (const option of $("draw-unit").options) option.textContent = option.value ? `% of ${things}` : things;
}

// Lists what is out, so that it can be put back.
function drawOut() {
  const makeRow = (text, putBack) => {
    const button = make("button", { type: "button", className: "link", textContent: "Put back" });
    button.addEventListener("click", () => change(putBack));
    return make("li", {}, make("span", { textContent: text }), button);
  };
  const drawn = Object.entries(state.drawn).map(([type, amount]) => {
    const [n, all] = state.missing?.drawn[type] ?? [];
    const share = amount.endsWith("%") ? `, ${amount}` : "";
    const thing = drawnThing(type);
    const name = isNodeType(type) ? `type ${type}` : nameOfType(type) + (isShared(type) ? " (its other classes)" : "");
    const text = n === undefined ? `${capitalize(thing)}s of ${name}: ${amount}`
      : `${n} of ${plural(all, thing)} of ${name}${share}`;
    return makeRow(text, () => { delete state.drawn[type]; });
  });
  const single = [...state.removed].sort((a, b) => a - b).map((slot) => {
    const { kind, type } = placeOfSlot(slot);
    return makeRow(`${capitalize(kind)} ${type} at slot ${slot}${kind === "node" ? ", with its linkers" : ""}`,
      () => state.removed.delete(slot));
  });
  $("taken-out").replaceChildren(...drawn, ...single);
  $("seed-choice").hidden = !drawn.length;
  if (document.activeElement !== $("seed")) $("seed").value = state.seed;
  $("cap-choice").hidden = $("metal-cap-choice").hidden = !(drawn.length || single.length);
}

const drawCaps = () => fillCaps($("cap"), $("metal-cap"), state);

// Fills two lists with everything that can close an open end.
export function fillCaps(forAll, forMetals, { cap, metalCap }) {
  const blocks = [...state.uploads.keys(), ...state.blocks.keys()].filter(isCap);
  const others = state.elements.filter((element) => !(element in USUAL));
  const makeGroup = (label, options) => make("optgroup", { label }, ...options);
  const makeChoices = () => [
    ...Object.entries(USUAL).map(([value, text]) => choiceOf(value, text)),
    ...(blocks.length ? [makeGroup("Blocks with one connection point", blocks.map((name) => choiceOf(name, name)))] : []),
    makeGroup("Other elements", others.map((element) => choiceOf(element, element))),
  ];
  forAll.replaceChildren(...makeChoices());
  forAll.value = cap;
  forMetals.replaceChildren(choiceOf("", "Same as cap"), ...makeChoices());
  forMetals.value = metalCap;
}

// Says at once what a build would refuse, and what was asked for in vain.
function drawProblem() {
  const { problem = "", choices = {}, notes = [] } = state.missing ?? {};
  $("defects-problem").textContent = [problem, ...notes].filter(Boolean).join(" ");
  const cells = choices.cells?.every((n) => n <= 9) ? choices.cells : null;
  $("defects-cells").hidden = !cells;
  if (cells) $("defects-cells").textContent = `Use ${cells.join(" × ")} cells`;
}

// The button for the slot that is chosen alone.
function drawButton() {
  const { index, kind } = state.place;
  const isOut = state.removed.has(index);
  const isGone = !isOut && missingSlots().has(index);
  const isEmpty = kind === "edge" && index !== undefined && !(state.slots[index] ?? state.edges[state.place.type]);
  $("take-out").hidden = index === undefined || isEmpty;
  $("take-out").disabled = isGone;
  $("take-out").textContent = isOut ? "Put it back" : isGone ? "Is out" : "Take it out";
  $("take-out").title = isGone ? "Taken out at random or together with a node" : "";
}

function change(act) {
  act();
  page.changed();
}

// Puts a file into the list of own blocks if it can close an open end.
export async function addCapFile(file, addBlock) {
  await addBlock(file);
  if (!isCap(file.name)) {
    const { connection_points: n, open_ends: open } = factsOf(file.name);
    throw new Error(open ? `No atom of ${file.name} is bonded to its connection point, so it cannot be a cap.`
      : `${file.name} has ${plural(n, "connection point")}, but a cap needs exactly 1 (an atom called X).`);
  }
}

const addCap = (file) => reportTo("cap-message", async () => {
  await addCapFile(file, page.addBlock);
  change(() => { state.cap = file.name; });
});

function draw() {
  const amount = $("draw-amount").value.trim() + $("draw-unit").value;
  const type = $("draw-type").value;
  if (!isAmount(amount)) {
    $("cap-message").textContent = $("draw-unit").value ? `Take out more than 0 and at most 100% of the ${drawnThing(type)}s.`
      : `Take out a whole number of ${drawnThing(type)}s, at least 1.`;
    return;
  }
  $("cap-message").textContent = "";
  change(() => { state.drawn[type] = amount; });
  page.show();
}

function setSeed(seed) {
  change(() => { state.seed = Math.min(MAX_SEED, Math.max(0, Math.round(seed) || 0)); });
  $("seed").value = state.seed;
}

export function connectDefects(callbacks) {
  page = callbacks;
  $("take-out").addEventListener("click", () => {
    const { index } = state.place;
    const isOut = state.removed.has(index);
    change(() => (isOut ? state.removed.delete(index) : takeOut(index)));
    if (!isOut) page.show();
  });
  $("draw").addEventListener("click", draw);
  $("draw-type").addEventListener("change", () => {
    chosenType = $("draw-type").value;
    drawUnits();
  });
  $("draw-amount").addEventListener("keydown", (event) => { if (event.key === "Enter") draw(); });
  $("seed").addEventListener("change", () => setSeed(Number($("seed").value)));
  $("seed-next").addEventListener("click", () => setSeed((state.seed + 1) % (MAX_SEED + 1)));
  $("cap").addEventListener("change", () => change(() => { state.cap = $("cap").value; }));
  $("metal-cap").addEventListener("change", () => change(() => { state.metalCap = $("metal-cap").value; }));
  $("cap-add").addEventListener("click", () => $("cap-file").click());
  $("cap-file").addEventListener("change", (event) => {
    const [file] = event.target.files;
    event.target.value = "";
    if (file) addCap(file);
  });
  $("defects-cells").addEventListener("click", () => page.useCells(state.missing.choices.cells));
}
