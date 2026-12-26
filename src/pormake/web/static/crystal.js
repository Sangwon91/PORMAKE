// The crystal that is open, and the two ways to take it apart: automatically,
// see apart.js, or by the bonds that the user chooses to cut.
//
// Where the cuts come from does not matter below cutsChanged().

import {
  chosenWays, codeOfParts, connectApart, forgetDecisions, pickBuilt, pickUnit, refreshExchanges, setWays, shownParts, takeApart,
} from "./apart.js";
import {
  $, capitalize, formula, make, plural, readLines, reportTo, request, requestJson, revealIfNarrow, saveFile,
} from "./common.js";

const MAX_BYTES = 1024 * 1024;
const STORED = "crystal";
// Structures to try the page with. The server builds them, so that no
// published crystals have to come with it.
const EXAMPLES = {
  "MOF-5": { topology: "pcu", nodes: { 0: "N16" }, edges: { "0-0": "E14" } },
  "HKUST-1": { topology: "tbo", nodes: { 0: "N10", 1: "N409" } },
  "UiO-66": { topology: "fcu", nodes: { 0: "N419" }, edges: { "0-0": "E14" } },
  "MOF-74": { topology: "hcb", nodes: { 0: "Zn-MOF-74" }, edges: { "0-0": "dobdc-ring" } },
};

let page = {}; // what the page does for this module, see connectCrystal()
let file = null; // the name and the text of the crystal
let way = "auto"; // or "hand"
let wanted = {}; // cuts and names of an earlier time, until the bonds are known
// The bonds, those to cut ("0-12"), and what came out. Only once somebody cuts.
let crystal = null;
let apartOf = null; // the file that was taken apart automatically
let reading = new AbortController();
let cutting = new AbortController();

const keyOf = (pair) => [...pair].sort((a, b) => a - b).join("-");
const cutPairs = () => [...crystal.cuts].map((key) => key.split("-").map(Number));

// What openCrystal() needs to get here again. A crystal of an earlier load of
// the page may not have been opened yet.
export function crystalToSave() {
  if (!file) return storedCrystal();
  const cuts = crystal ? { cuts: cutPairs(), names: [...crystal.names], isCut: Boolean(crystal.units) } : wanted;
  return { ...file, way, ways: chosenWays(), ...cuts };
}

// What the 3D view shows of the crystal, null if there is nothing yet.
export function shownCrystal() {
  if (way === "auto") return shownParts();
  return crystal && { cif: crystal.cif, marks: cutPairs(), caption: "Click a bond to cut it. Pink: the bonds to cut." };
}

// A click in the 3D view.
export function pickInCrystal(hit) {
  if (way === "auto") pickUnit(hit?.slot);
  else if (hit?.kind === "bond") pickBond(hit.atoms);
}

// A click on a structure that was built from the parts.
export const pickInRebuilt = (slot, slots) => pickBuilt(slot, slots);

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

// Without a `way`, it was saved when there was only the one by hand.
function openCrystal({ filename, text, cuts = [], names = [], isCut = false, way: last = "hand", ways }) {
  reading.abort();
  cutting.abort();
  file = { filename, text };
  wanted = { cuts, names, isCut };
  crystal = null;
  apartOf = null;
  page.forget();
  if (ways) setWays(ways);
  $("crystal-details").hidden = true;
  $("cut-row").hidden = true;
  $("unit-list").replaceChildren();
  $("crystal-message").textContent = "";
  goBy(last === "auto" ? "auto" : "hand");
}

// Changes the way, and does what it needs for the crystal that is open.
function goBy(next) {
  way = next;
  for (const button of document.querySelectorAll("#ways button")) button.ariaPressed = String(button.dataset.way === way);
  for (const id of ["apart", "found"]) $(id).hidden = way !== "auto";
  for (const id of ["by-hand", "cut-units"]) $(id).hidden = way !== "hand";
  if (file) store();
  page.showCrystal();
  page.codeChanged();
  if (way === "auto" && file && apartOf !== file) {
    apartOf = file;
    takeApart(file);
  }
  if (way === "hand" && file && !crystal) readBonds();
}

async function readBonds() {
  reading.abort();
  reading = new AbortController();
  const { signal } = reading;
  $("crystal-status").textContent = `Reading ${file.filename}…`;
  await reportTo("crystal-message", async () => {
    const answer = await requestJson("/api/crystals", { body: file, signal });
    const known = new Set(answer.kinds.flatMap(({ pairs }) => pairs.map(keyOf)));
    const { cuts, names, isCut } = wanted;
    crystal = {
      ...answer, cuts: new Set(cuts.map(keyOf).filter((key) => known.has(key))), names: new Map(names), units: null,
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
  if (file) {
    refreshExchanges();
    return;
  }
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
function pickBond(atoms) {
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
    const answer = await requestJson("/api/crystals/blocks", { body: { ...file, cuts: cutPairs() }, signal });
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
  if (way === "auto") return codeOfParts();
  if (!crystal?.units) return "";
  const names = Object.fromEntries(crystal.units.map((unit) => [unit.number, `${nameOf(unit)}.xyz`]));
  const { code } = await requestJson("/api/crystals/code", { body: { filename: file.filename, cuts: cutPairs(), names } });
  return code;
}

// A new crystal is taken apart in the way that is chosen.
function openNew(filename, text) {
  forgetDecisions();
  openCrystal({ filename, text, way });
}

const openFile = (chosen) => reportTo("crystal-message", async () => {
  if (!/\.cif$/i.test(chosen.name)) throw new Error(`${chosen.name} is no CIF file.`);
  if (chosen.size > MAX_BYTES) {
    throw new Error(`${chosen.name} is larger than 1 MB. Remove what is not needed, such as reflection data.`);
  }
  openNew(chosen.name, await chosen.text());
});

const openExample = (name) => reportTo("crystal-message", async () => {
  let built;
  for await (const line of readLines(await request("/api/builds", { body: EXAMPLES[name] }))) built = line;
  if (!built || built.error) throw new Error(built?.error ?? "The structure was not built. The terminal may say why.");
  openNew(`${name}.cif`, built.cif ?? built.arrangements[0].cif);
});

// The page may be started with other blocks than those of the package.
export function drawExamples(hasBlock) {
  const names = Object.keys(EXAMPLES).filter((name) => {
    const { nodes, edges = {} } = EXAMPLES[name];
    return [...Object.values(nodes), ...Object.values(edges)].every(hasBlock);
  });
  $("crystal-examples").hidden = !names.length;
  const links = names.flatMap((name) => {
    const link = make("button", { type: "button", className: "link", textContent: name });
    link.addEventListener("click", () => openExample(name));
    return [link, ", "];
  });
  $("crystal-examples").append(...links.slice(0, -1), ".");
}

// A file may be dropped anywhere on this part of the page.
function acceptDrops() {
  const holdsFile = (event) => page.isOpen() && event.dataTransfer?.types.includes("Files");
  const mark = (isOver) => $("drop").classList.toggle("over", isOver);
  document.addEventListener("dragover", (event) => {
    if (!holdsFile(event)) return;
    event.preventDefault();
    mark(true);
  });
  document.addEventListener("dragleave", (event) => { if (!event.relatedTarget) mark(false); });
  document.addEventListener("drop", (event) => {
    mark(false);
    if (!holdsFile(event)) return;
    event.preventDefault();
    const [dropped] = event.dataTransfer.files;
    if (dropped) openFile(dropped);
  });
}

export function connectCrystal(callbacks) {
  page = callbacks;
  connectApart({
    ...callbacks,
    // What arrives late does not take the view from somebody who cuts by hand.
    showCrystal: () => { if (way === "auto") page.showCrystal(); },
    showUnit: (...unit) => { if (way === "auto") page.showUnit(...unit); },
    changed: () => { if (way === "auto") page.codeChanged(); },
    stored: () => { if (file) store(); },
    cutByHand: () => {
      goBy("hand");
      document.querySelector("#ways [data-way=hand]").focus();
    },
  });
  goBy(way);
  for (const button of document.querySelectorAll("#ways button")) {
    button.addEventListener("click", () => goBy(button.dataset.way));
  }
  $("crystal-open").addEventListener("click", () => $("crystal-file").click());
  $("crystal-file").addEventListener("change", (event) => {
    const [chosen] = event.target.files;
    event.target.value = "";
    if (chosen) openFile(chosen);
  });
  acceptDrops();
  $("cut").addEventListener("click", async () => {
    await cut();
    revealIfNarrow("units");
  });
  $("cut-none").addEventListener("click", () => setCuts([...cutPairs()], false));
}
