// What happens to a crystal that is built from its parts: a larger cell, and units
// that are left out of it.
//
// The server draws at random, so what is out is known only once it is built.

import { isAmount } from "./choices.js";
import { $, capitalize, make, reportTo } from "./common.js";
import { addCapFile, fillCaps } from "./defects.js";

const MAX_SEED = 999999;

let page = {}; // what the page does for this module, see connectChanges()
const drawn = new Map(); // name of a unit -> how many to leave out, "3" or "10%"
const removed = new Map(); // slot -> name of the unit on it
let picked = null; // the slot that was clicked in the last structure
let caps = { cap: "H", metalCap: "" };

const cellInputs = () => [...document.querySelectorAll("#more-cells input")];
export const chosenCells = () => cellInputs().map(({ value }) => Math.min(9, Math.max(1, Math.round(value) || 1)));
const hasDefects = () => drawn.size > 0 || removed.size > 0;

export const hasChanges = () => hasDefects() || chosenCells().some((n) => n > 1);

// The part of an order that the server reads as changes.
export function changesOrder() {
  if (!hasChanges()) return {};
  const { cap, metalCap } = caps;
  return {
    supercell: chosenCells().join("x"),
    ...(hasDefects() && {
      removed: [...removed.keys()].sort((a, b) => a - b), drawn: Object.fromEntries(drawn), seed: Number($("lack-seed").value),
      cap, ...(metalCap && { metal_cap: metalCap }),
    }),
  };
}

// The blocks whose files an order needs.
export const changesBlocks = () => (hasDefects() ? [caps.cap, caps.metalCap].filter(Boolean) : []);

export function describeChanges() {
  const cells = chosenCells();
  return [
    ...(cells.some((n) => n > 1) ? [`${cells.join(" × ")} cells`] : []),
    ...[...drawn].map(([name, amount]) => `without ${amount} ${amount.endsWith("%") ? "of " : ""}${name}`),
    ...(removed.size ? [`without ${[...removed].map(([slot, name]) => `${name} at slot ${slot}`).join(", ")}`] : []),
  ];
}

// Slots have other numbers in another cell or framework.
export function forgetSlots() {
  removed.clear();
  picked = null;
}

export function forgetChanges() {
  forgetSlots();
  drawn.clear();
  for (const input of cellInputs()) input.value = 1;
  $("lack-seed").value = 1;
  $("lack-message").textContent = "";
  caps = { cap: "H", metalCap: "" };
  $("changes").open = false;
}

// Shows what can be left out, and what is.
export function drawChanges(units) {
  const { value } = $("lack-unit");
  $("lack-unit").replaceChildren(...units.map(({ name }) => make("option", { value: name, textContent: name })));
  if (units.some(({ name }) => name === value)) $("lack-unit").value = value;
  const makeRow = (textContent, putBack) => {
    const button = make("button", { type: "button", className: "link", textContent: "Put back" });
    button.addEventListener("click", () => change(putBack));
    return make("li", {}, make("span", { textContent }), button);
  };
  $("lacking").replaceChildren(
    ...[...drawn].map(([name, amount]) => makeRow(`${amount}${amount.endsWith("%") ? " of" : ""} ${name}`, () => drawn.delete(name))),
    ...[...removed].map(([slot, name]) => makeRow(`${capitalize(name)} at slot ${slot}`, () => removed.delete(slot))),
  );
  $("lack-seed-choice").hidden = !drawn.size;
  $("lack-cap-choice").hidden = $("lack-metal-cap-choice").hidden = !hasDefects();
  fillCaps($("lack-cap"), $("lack-metal-cap"), caps);
  $("picked").hidden = !picked;
  if (!picked) return;
  $("picked-name").textContent = `${capitalize(picked.name)} at slot ${picked.slot}`;
  $("lack-one").textContent = removed.has(picked.slot) ? "Put it back" : "Take it out";
}

// A click on a block of the last structure, which may have been built from other cells.
export function pickSlot(slot, name, isCurrent) {
  $("lack-message").textContent = name && !isCurrent ? "The blocks have other numbers now. Build it again first." : "";
  picked = name && isCurrent ? { slot, name } : null;
  if (name) $("changes").open = true;
  page.drawn();
}

function change(act) {
  act();
  page.changed();
}

function draw() {
  const amount = $("lack-amount").value.trim() + $("lack-share").value;
  $("lack-message").textContent = isAmount(amount) ? "" : $("lack-share").value
    ? "Take out more than 0 and at most 100%." : "Take out a whole number, at least 1.";
  if (isAmount(amount)) change(() => drawn.set($("lack-unit").value, amount));
}

function setSeed(seed) {
  change(() => { $("lack-seed").value = Math.min(MAX_SEED, Math.max(0, Math.round(seed) || 0)); });
}

export function connectChanges(callbacks) {
  page = callbacks;
  for (const input of cellInputs()) {
    input.addEventListener("change", () => change(() => {
      cellInputs().forEach((each, i) => { each.value = chosenCells()[i]; });
      forgetSlots();
    }));
  }
  $("lack").addEventListener("click", draw);
  $("lack-amount").addEventListener("keydown", (event) => { if (event.key === "Enter") draw(); });
  $("lack-one").addEventListener("click", () => change(() => {
    if (!removed.delete(picked.slot)) removed.set(picked.slot, picked.name);
  }));
  $("lack-seed").addEventListener("change", () => setSeed(Number($("lack-seed").value)));
  $("lack-seed-next").addEventListener("click", () => setSeed((Number($("lack-seed").value) + 1) % (MAX_SEED + 1)));
  $("lack-cap").addEventListener("change", () => change(() => { caps.cap = $("lack-cap").value; }));
  $("lack-metal-cap").addEventListener("change", () => change(() => { caps.metalCap = $("lack-metal-cap").value; }));
  $("lack-cap-add").addEventListener("click", () => $("lack-cap-file").click());
  $("lack-cap-file").addEventListener("change", (event) => {
    const [file] = event.target.files;
    event.target.value = "";
    if (file) {
      reportTo("lack-message", async () => {
        await addCapFile(file, page.addBlock);
        change(() => { caps.cap = file.name; });
      });
    }
  });
}
