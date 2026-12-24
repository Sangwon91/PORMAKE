// Takes a crystal apart: opens a CIF file, lets the user choose the bonds to
// cut, and offers the blocks that come out.
//
// Where the cuts come from does not matter below cutsChanged(), so that a
// program that finds them by itself can take the place of the clicks.

import { $, capitalize, make, plural, reportTo, requestJson, revealIfNarrow, saveFile } from "./common.js";

const MAX_BYTES = 1024 * 1024;
const STORED = "crystal";

let page = {}; // what the page does for this module, see connectCrystal()
// The file, its description, the bonds to cut ("0-12") and what came out.
let crystal = null;
let reading = null; // the latest file, which counts even while it is read
let cutting = new AbortController();

const keyOf = (pair) => [...pair].sort((a, b) => a - b).join("-");
const cutPairs = () => [...crystal.cuts].map((key) => key.split("-").map(Number));
const fileOf = () => ({ filename: crystal.filename, text: crystal.text });

// What openCrystal() needs to get here again. A crystal of an earlier load of
// the page may not have been opened yet.
export const crystalToSave = () => (crystal ? {
  ...fileOf(), cuts: cutPairs(), names: [...crystal.names], isCut: Boolean(crystal.units),
} : storedCrystal());
export const cifOfCrystal = () => crystal?.cif;
export const markedBonds = () => (crystal ? cutPairs() : []);

function store() {
  try {
    sessionStorage.setItem(STORED, JSON.stringify(crystalToSave()));
  } catch {
    // Without storage it lasts until the page is loaded again.
  }
}

function storedCrystal() {
  try {
    const stored = JSON.parse(sessionStorage.getItem(STORED));
    return isCrystal(stored) ? stored : null;
  } catch {
    return null;
  }
}

// Tells whether a value from a file is what crystalToSave() returns.
export function isCrystal(value) {
  const arePairs = (pairs, isPart) => Array.isArray(pairs)
    && pairs.every((pair) => Array.isArray(pair) && pair.length === 2 && pair.every(isPart));
  return typeof value?.filename === "string" && typeof value.text === "string"
    && arePairs(value.cuts, Number.isInteger) && arePairs(value.names, (each) => typeof each === "string");
}

export async function openCrystal({ filename, text, cuts = [], names = [], isCut = false }) {
  cutting.abort();
  reading?.abort();
  reading = new AbortController();
  const { signal } = reading;
  $("crystal-status").textContent = `Reading ${filename}…`;
  await reportTo("crystal-message", async () => {
    const answer = await requestJson("/api/crystals", { body: { filename, text }, signal });
    const known = new Set(answer.kinds.flatMap(({ pairs }) => pairs.map(keyOf)));
    crystal = {
      ...answer, filename, text, cuts: new Set(cuts.map(keyOf).filter((key) => known.has(key))),
      names: new Map(names), units: null, shown: null,
    };
    store();
    drawCrystal();
    page.showCrystal();
    if (isCut && crystal.cuts.size) cut();
  });
  if (!signal.aborted) $("crystal-status").textContent = "";
}

// Opens what was there before the page was loaded again.
export function restoreCrystal() {
  if (reading) return;
  const stored = storedCrystal();
  if (stored) openCrystal(stored);
}

function drawCrystal() {
  $("crystal-details").hidden = false;
  $("cut-row").hidden = false;
  $("crystal-facts").textContent = `${crystal.name}: ${crystal.formula}, ${plural(crystal.n_atoms, "atom")} per cell`;
  $("crystal-warnings").replaceChildren(...crystal.warnings.map((textContent) => make("li", { textContent })));
  // Nobody cuts off hydrogen atoms, so their bonds come last.
  const holdsHydrogen = ({ ends }) => ends.some((end) => /^H\(/.test(end));
  const kinds = [...crystal.kinds].sort((a, b) => holdsHydrogen(a) - holdsHydrogen(b));
  crystal.rows = kinds.map(makeKind);
  $("bond-kinds").replaceChildren(...crystal.rows.map(({ element }) => element));
  cutsChanged();
}

// Lets the numbers in a formula stand below the line.
const formula = (text) => text.split(/(\d+)/).map((part) => (/^\d/.test(part) ? make("sub", { textContent: part }) : part));

function makeKind(kind) {
  const box = make("input", { type: "checkbox" });
  box.addEventListener("change", () => setCuts(kind.pairs, box.checked));
  const detail = make("span", { className: "detail" });
  const element = make("li", {}, make("label", {}, box,
    make("span", {}, make("strong", {}, ...formula(kind.ends[0]), " – ", ...formula(kind.ends[1])), detail)));
  return { kind, box, detail, element };
}

function setCuts(pairs, cut) {
  // What comes out of other cuts is no longer wanted.
  cutting.abort();
  for (const key of pairs.map(keyOf)) {
    if (cut) crystal.cuts.add(key);
    else crystal.cuts.delete(key);
  }
  cutsChanged();
  page.markBonds();
}

function cutsChanged() {
  for (const { kind, box, detail } of crystal.rows) {
    const keys = new Set(kind.pairs.map(keyOf));
    const n = [...keys].filter((key) => crystal.cuts.has(key)).length;
    box.checked = n === keys.size;
    box.indeterminate = n > 0 && n < keys.size;
    detail.textContent = `${plural(kind.n, "bond")}, ${kind.length.toFixed(2)} Å${box.indeterminate ? `, ${n} to cut` : ""}`;
  }
  $("cut").textContent = `Cut ${plural(crystal.cuts.size, "bond")}`;
  $("cut").disabled = !crystal.cuts.size;
  $("crystal-status").textContent = "";
  $("crystal-message").textContent = "";
  $("units-done").textContent = "";
  crystal.units = null;
  store();
  drawUnits();
}

// A click on a bond cuts it, or joins it again, with all that are like it.
export function pickBond(atoms) {
  const key = keyOf(atoms);
  const kind = crystal?.kinds.find(({ pairs }) => pairs.some((pair) => keyOf(pair) === key));
  if (kind) setCuts($("cut-single").checked ? [atoms] : kind.pairs, !crystal.cuts.has(key));
}

async function cut() {
  cutting = new AbortController();
  const { signal } = cutting;
  $("cut").disabled = true;
  $("crystal-status").textContent = "Cutting…";
  await reportTo("crystal-message", async () => {
    const answer = await requestJson("/api/crystals/blocks", { body: { ...fileOf(), cuts: cutPairs() }, signal });
    crystal.units = answer.units;
    nameUnits();
    store();
    drawUnits(answer.warnings);
    const [first] = crystal.units;
    if (first) showUnit(first);
  });
  if (!signal.aborted) {
    $("crystal-status").textContent = "";
    $("cut").disabled = false;
  }
}

// The names stay when other bonds are cut, as long as a unit is the same.
function nameUnits() {
  const taken = new Set();
  for (const unit of crystal.units) {
    const usual = `${crystal.name}-${unit.formula}`;
    let name = crystal.names.get(unit.formula + unit.number) ?? usual;
    for (let n = 2; taken.has(name); n += 1) name = `${usual}-${n}`;
    taken.add(name);
    crystal.names.set(unit.formula + unit.number, name);
  }
}

const nameOf = (unit) => crystal.names.get(unit.formula + unit.number);
const kindOf = (unit) => unit.kind ?? "block";

function drawUnits(warnings = []) {
  const { units } = crystal;
  $("units-hint").textContent = units
    ? "Units that are bonded in the same way are listed once. Name them, then save them or use them in a structure."
    : "Choose bonds on the left or by a click in the 3D view, then cut them.";
  $("units-warnings").replaceChildren(...warnings.map((textContent) => make("li", { textContent })));
  $("units-message").textContent = "";
  $("unit-list").replaceChildren(...(units ?? []).map(makeUnit));
  page.codeChanged();
}

function makeUnit(unit) {
  const points = unit.connection_points;
  const radio = make("input", { type: "radio", name: "unit", ariaLabel: `Show ${unit.formula}` });
  radio.addEventListener("change", () => showUnit(unit));
  const name = make("input", { value: nameOf(unit), ariaLabel: `Name of ${unit.formula}`, autocomplete: "off", spellcheck: false });
  name.addEventListener("change", () => {
    // It becomes the name of a file.
    name.value = name.value.replace(/[/\\\p{C}]/gu, "_").trim().slice(0, 90) || nameOf(unit);
    crystal.names.set(unit.formula + unit.number, name.value);
    store();
    page.codeChanged();
  });
  const save = make("button", { type: "button", textContent: "Download .xyz" });
  save.addEventListener("click", () => saveFile(`${nameOf(unit)}.xyz`, unit.text, "chemical/x-xyz"));
  const use = make("button", { type: "button", textContent: "Use" });
  use.addEventListener("click", () => reportTo("units-message", async () => {
    await page.use(`${nameOf(unit)}.xyz`, unit.text);
    $("units-done").textContent = `${nameOf(unit)}.xyz is now in the list of building blocks. `
      + `It goes on ${unit.kind ? `nodes, as a ${unit.kind}` : points === 2 ? "edges, or on nodes with 2 neighbors" : `nodes with ${points} neighbors`}.`;
  }));
  // Such as a guest molecule in the pores.
  use.disabled = points < 2;
  const element = make("li", {},
    make("label", {}, radio, make("span", {}, make("strong", {}, ...formula(unit.formula)),
      make("span", {
        className: "detail",
        textContent: `${capitalize(kindOf(unit))} with ${plural(points, "connection point")}`
          + `${unit.kind ? " per period" : ""}, ${unit.count} per cell`,
      }))),
    make("div", { className: "row" }, name, save, use));
  unit.radio = radio;
  return element;
}

function showUnit(unit) {
  unit.radio.checked = true;
  page.showUnit(unit, `${unit.formula}. Pink: the ${unit.connection_points} connection points, in the middle of the bonds that were cut.`);
}

export async function crystalCode() {
  if (!crystal?.units) return "";
  const names = Object.fromEntries(crystal.units.map((unit) => [unit.number, `${nameOf(unit)}.xyz`]));
  const { code } = await requestJson("/api/crystals/code", {
    body: { filename: crystal.filename, cuts: cutPairs(), names },
  });
  return code;
}

export function connectCrystal(callbacks) {
  page = callbacks;
  $("crystal-open").addEventListener("click", () => $("crystal-file").click());
  $("crystal-file").addEventListener("change", (event) => {
    const [file] = event.target.files;
    event.target.value = "";
    if (!file) return;
    reportTo("crystal-message", async () => {
      if (file.size > MAX_BYTES) {
        throw new Error(`${file.name} is larger than 1 MB. Remove what is not needed, such as reflection data.`);
      }
      await openCrystal({ filename: file.name, text: await file.text() });
    });
  });
  $("cut").addEventListener("click", async () => {
    await cut();
    revealIfNarrow("units");
  });
  $("cut-none").addEventListener("click", () => setCuts([...cutPairs()], false));
}
