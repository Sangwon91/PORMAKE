// Takes a crystal apart automatically: shows units, net and proof as they
// arrive, and leads on to a structure with other blocks.
//
// The server knows the answer in three steps, see _take_apart() there. The
// first one is enough to go on, so nothing waits for the others.

import {
  changesBlocks, changesOrder, chosenCells, connectChanges, describeChanges, drawChanges, forgetChanges, forgetSlots, hasChanges,
  pickSlot,
} from "./changes.js";
import {
  $, capitalize, formula, make, plural, readLines, reportTo, request, requestJson, saveFile,
} from "./common.js";
import { addExchange, fillExchange, forgetFits } from "./exchanges.js";
import { sketchBlock } from "./sketch.js";
import { typeColor } from "./viewer.js";

// Controls with the option each one sets, and its values if it is on and off.
const TICKS = {
  solvent: ["solvent", "remove", "keep"],
  hydrogen: ["hydrogen", "add", "report"],
  "hydrogen-bonds": ["hydrogen_bonds", true, false],
  ambiguous: ["ambiguous", "accept", "raise"],
};
// Wishes that are about one crystal and must not go on to the next one.
const DECISIONS = ["hydrogen-bonds", "ambiguous"];
const WAYS_OUT = {
  ambiguous: "Take the most likely arrangement",
  "hydrogen-bonds": "Join the molecules through hydrogen bonds",
};
const CONTENTS = {
  framework: "Framework", ligand: "Ligand on a metal atom", guest: "In the pores", ion: "Ion", "left out": "Left out",
};
const CONVENTIONS = {
  blocks: "Around clusters", "single-node": "Inorganic and organic units", "all-node": "Every branch point",
  ligand: "At the metal atoms", "points-of-extension": "Points of extension",
};
const REPEATING = { 1: "rod", 2: "sheet" };
// What a check of rods or sheets took from the crystal besides the bonds. The
// text of the check says what that means.
const STARTS = { net: "(started from the net in the crystal)", places: "(started from the places in the crystal)" };

let page = {}; // what the page does for this module, see connectApart()
let file = null; // the crystal, also while it is taken apart
let parts = null; // what it consists of, once that is known
let proof = null;
let archive = null; // all parts as a ZIP file
let running = new AbortController();
let building = new AbortController();
const exchanged = new Map(); // name of a unit -> the block to take instead
let builtFrom = ""; // what decides on the numbers of the slots in the last structure
let wantsAll = true; // whether to build all frameworks, wherever that is possible

// ---------------------------------------------------------------- options

export function chosenWays() {
  const ticked = Object.entries(TICKS).map(([id, [name, on, off]]) => [name, $(id).checked ? on : off]);
  return { convention: $("convention").value, ...Object.fromEntries(ticked) };
}

export function setWays(ways = {}) {
  $("convention").value = ways.convention;
  if (!$("convention").value) $("convention").value = "blocks";
  for (const [id, [name, on]] of Object.entries(TICKS)) $(id).checked = ways[name] === on;
}

export function forgetDecisions() {
  for (const id of DECISIONS) $(id).checked = false;
}

// ------------------------------------------------------------ taking apart

export async function takeApart(crystal) {
  file = crystal;
  building.abort();
  forgetFound();
  page.forget();
  parts = null;
  exchanged.clear();
  forgetChanges();
  wantsAll = true;
  await run();
}

// Asks for all that is known of the crystal. If its parts are known already,
// only the comparison is wanted, for which `seconds` may be longer than usual.
async function run(seconds) {
  running.abort();
  running = new AbortController();
  const { signal } = running;
  const isAgain = Boolean(parts);
  proof = null;
  archive = null;
  clear();
  if (isAgain) $("apart-details").hidden = false;
  showStatus(isAgain ? "Building it again to compare every atom…" : `Taking ${file.filename} apart…`);
  $("apart-cancel").hidden = false;
  const started = performance.now();
  const clock = setInterval(() => {
    $("apart-status").lastElementChild.textContent = ` ${Math.round((performance.now() - started) / 1000)} s`;
  }, 1000);
  await reportTo("apart-message", async () => {
    const response = await request("/api/decompositions", {
      body: { ...file, ...chosenWays(), ...(seconds ? { seconds } : {}) }, signal,
    });
    let isDone = false;
    for await (const line of readLines(response)) {
      if (line.error) {
        if (!parts) offerWaysOut(line.choices);
        throw new Error(line.error);
      }
      if (line.units && !isAgain) takeParts(line);
      if (line.proof) takeProof(line.proof);
      if (line.nets && line.files) takeRest(line);
      isDone ||= Boolean(line.files);
    }
    if (!isDone) throw new Error("PORMAKE stopped without a result. The terminal may say why.");
  });
  clearInterval(clock);
  if (running.signal !== signal) return; // another crystal has taken over
  const hadFocus = document.activeElement === $("apart-cancel");
  $("apart-cancel").hidden = true;
  $("apart-status").textContent = "";
  if (signal.aborted && !proof) {
    if (parts) offerTime("Stopped before the crystal was compared.", "Compare it");
    else offerTime("Canceled.", "Take it apart");
  }
  // Whoever uses the keyboard goes on from the place of the button. Without
  // scrolling, because doubts stand above.
  if (hadFocus) [$("ways-out").firstElementChild, $("more-time"), $("conclusion")]
    .find((each) => each?.offsetParent)?.focus({ preventScroll: true });
}

// The seconds are silent for screen readers, which would read out all of them.
function showStatus(text) {
  $("apart-status").replaceChildren(text, make("span", { ariaHidden: "true" }));
}

function clear() {
  for (const id of ["doubts", "proof", "apart-details", "more-time-choice", "other-nets"]) $(id).hidden = true;
  $("save-parts").disabled = true;
  $("ways-out").replaceChildren();
  if (parts) return;
  $("apart-hint").hidden = false;
  $("apart-facts").textContent = "";
  $("found-status").textContent = "";
  $("found-message").textContent = "";
  $("go-on").hidden = true;
  $("found-units").replaceChildren();
  $("found-hint").textContent = "Wait for the crystal to be taken apart.";
  page.changed();
}

function offerWaysOut(choices = {}) {
  const buttons = DECISIONS.filter((id) => TICKS[id][0] in choices).map((id) => {
    const button = make("button", { type: "button", textContent: WAYS_OUT[id] });
    button.addEventListener("click", () => {
      $(id).checked = true;
      page.stored();
      run();
      $("apart-cancel").focus();
    });
    return button;
  });
  const byHand = make("button", { type: "button", textContent: "Cut it by hand" });
  byHand.addEventListener("click", page.cutByHand);
  $("ways-out").replaceChildren(...buttons, byHand);
  $("found-hint").textContent = "Nothing was found. The reason is shown with the crystal.";
}

function offerTime(hint, label, seconds) {
  $("more-time-choice").hidden = false;
  $("more-time-hint").textContent = hint;
  $("more-time").hidden = !label;
  $("more-time").textContent = label;
  $("more-time").onclick = () => {
    run(seconds);
    $("apart-cancel").focus();
  };
}

// ------------------------------------------------------------- the results

const makeItems = (texts) => texts.map((textContent) => make("li", { textContent }));

function takeParts(line) {
  parts = line;
  showStatus("Building it again to compare every atom…");
  $("apart-hint").hidden = true;
  $("doubts").hidden = !parts.doubts.length;
  $("doubts").querySelector("ul").replaceChildren(...makeItems(parts.doubts));
  $("apart-facts").textContent = `${parts.name}: ${parts.formula}, ${plural(parts.n_atoms, "atom")} per cell`;
  $("apart-details").hidden = false;
  $("apart-nets").replaceChildren(...describeNets());
  $("contents").replaceChildren(...describeContents());
  $("apart-warnings").replaceChildren(...makeItems(parts.warnings));
  $("assumptions").hidden = !parts.notes.length;
  $("assumptions").querySelector("ul").replaceChildren(...makeItems(parts.notes));
  drawUnits();
  drawGoingOn();
  page.changed();
  page.showCrystal();
}

// Frameworks with the same net are told once.
function describeNets() {
  const byText = Map.groupBy(parts.nets, ({ text }) => text);
  const items = [...byText.values()].map((nets) => {
    const [{ names: [name, ...others], certainty, text, vertices, edges, notes }] = nets;
    const n = nets.reduce((sum, { copies }) => sum + copies, 0);
    const title = name ? [make("strong", { textContent: name }), ` (${certainty})`] : [capitalize(text)];
    const details = [
      ...(n > 1 ? [`${n} separate frameworks`] : []),
      `${plural(vertices, "node")} and ${plural(edges, "edge")} per cell${n > 1 ? " each" : ""}`,
      ...(others.length ? [`also called ${others.join(", ")}`] : []),
    ];
    return make("li", {}, ...title, make("span", { className: "detail", textContent: `${capitalize(details.join("; "))}.` }),
      ...notes.map((textContent) => make("span", { className: "detail", textContent })));
  });
  return items;
}

// Things that are told in the same words are told once.
function describeContents() {
  const alike = Map.groupBy(parts.contents, (content) => JSON.stringify({ ...content, count: 0 }));
  return [...alike.values()].map((group) => describeContent({
    ...group[0], count: group.reduce((sum, { count }) => sum + count, 0),
  }));
}

function describeContent({ kind, formula: atoms, name, count, charge, note }) {
  const details = [
    name, charge ? `charge ${charge > 0 ? "+" : "−"}${Math.abs(charge)}` : "", note,
  ].filter(Boolean).join(", ");
  return make("li", {}, `${CONTENTS[kind] ?? capitalize(kind)}: ${count > 1 ? `${count} ` : ""}`, ...formula(atoms),
    ...(details ? [make("span", { className: "detail", textContent: capitalize(details) })] : []));
}

function takeProof(line) {
  proof = line;
  $("proof").hidden = false;
  $("conclusion").textContent = proof.conclusion;
  $("conclusion").classList.toggle("poor", !proof.is_complete);
  $("checks").replaceChildren(...proof.checks.map((text, i) => {
    const at = text.indexOf(": ");
    const [title, detail] = at < 0 ? [text, ""] : [text.slice(0, at), capitalize(text.slice(at + 2))];
    const start = STARTS[proof.starts[i]];
    return make("li", {}, make("strong", { textContent: title }), ...(start ? [` ${start}`] : []),
      make("span", { className: "detail", textContent: detail }));
  }));
  if (proof.is_cut) {
    const { seconds, more_seconds: more } = proof;
    offerTime(`The search ran out of time after ${seconds} s, so there may be a better match.`
      + (more ? "" : " The Python code has no such limit."), more && `Search for up to ${more} s`, more);
  }
  showStatus("Looking at other conventions…");
}

function takeRest({ nets, files }) {
  archive = files;
  $("save-parts").disabled = false;
  $("other-nets").hidden = false;
  $("other-nets").querySelector("dl").replaceChildren(...nets
    .filter(({ convention }) => convention !== parts.convention)
    .flatMap(({ convention, text }) => [
      make("dt", { textContent: CONVENTIONS[convention] ?? convention }), make("dd", { textContent: capitalize(text) }),
    ]));
}

// ----------------------------------------------------------------- units

const isRepeating = ({ periodicity }) => periodicity > 0;
const titleOf = ({ name, known_as: known }) => (known ? `${name} = ${known}` : name);

function drawUnits() {
  const { units, n_units: n } = parts;
  $("found-hint").textContent = "What the crystal is made of, in the colors of the 3D view. Click a unit there to see it alone."
    + (n > units.length ? ` Only the first ${units.length} of ${n} are listed.` : "");
  $("found-units").replaceChildren(...units.map(makeUnit));
}

function makeUnit(unit, number) {
  const radio = make("input", { type: "radio", name: "found-unit" });
  radio.addEventListener("change", () => showUnit(number));
  const swatch = make("span", { className: "swatch", ariaHidden: "true" });
  swatch.style.background = typeColor(number);
  const points = plural(unit.connection_points, "connection point");
  const label = make("label", {}, radio, swatch, sketchBlock(unit), make("span", {},
    make("strong", { textContent: titleOf(unit) }),
    make("span", { className: "detail" }, ...formula(unit.formula),
      isRepeating(unit) ? `, a ${REPEATING[unit.periodicity]} with ${points} per period` : `, ${points}`, `, ${unit.count} per cell`),
    ...(unit.remark ? [make("span", { className: "detail", textContent: capitalize(unit.remark) })] : [])));
  const save = make("button", { type: "button", textContent: "Download .xyz", ariaLabel: `Download ${unit.name}.xyz` });
  save.addEventListener("click", () => saveFile(filenameOf(unit), unit.text, "chemical/x-xyz"));
  const exchange = addExchange(unit, titleOf(unit), {
    blocks: () => fittingBlocks(unit),
    order: (names) => ({ ...file, ...chosenWays(), ...exchangeOrder(), uploads: page.filesOf([...exchanged.values(), ...names]) }),
    chosen: (name) => {
      if (name) exchanged.set(unit.name, name);
      else exchanged.delete(unit.name);
      forgetFound(unit);
      forgetSlots();
      drawGoingOn();
      page.changed();
    },
  });
  Object.assign(unit, { radio, exchange });
  return make("li", {}, label, make("div", { className: "row" }, exchange.list, exchange.search, save), exchange.note);
}

// The blocks that are connected like a unit.
function fittingBlocks(unit) {
  const hasRods = parts.units.some(isRepeating);
  const kind = REPEATING[unit.periodicity];
  return page.blocks().filter((block) => block.connection_points === unit.connection_points
    && (kind ? block.kind === kind : !block.kind || (block.kind === "linker" && hasRods)));
}

// Forgets which blocks suit the units, all but the given one.
function forgetFound(except) {
  for (const unit of parts?.units ?? []) if (unit !== except) forgetFits(unit.exchange);
}

// Own files may have been added since the units were listed.
export function refreshExchanges() {
  for (const unit of parts?.units ?? []) fillExchange(unit.exchange);
}

const filenameOf = ({ name }) => `${parts.name.slice(0, 80)}-${name}.xyz`;

function showUnit(number) {
  const unit = parts.units[number];
  unit.radio.checked = true;
  const each = isRepeating(unit) ? " of each period" : "";
  page.showUnit(unit, `${titleOf(unit)}, ${unit.formula}. Pink: the ${unit.connection_points} connection points${each}.`);
}

// A click on an atom of the crystal shows the unit that it belongs to.
export function pickUnit(owner) {
  const number = parts?.structure.kinds[owner];
  if (!parts?.units[number]) return;
  showUnit(number);
  parts.units[number].radio.scrollIntoView({ block: "nearest" });
}

// A click on an atom of what was built from the crystal.
export function pickBuilt(slot, slots) {
  if (!parts) return;
  const { unit, block } = slots.find((each) => each.slot === slot) ?? {};
  pickSlot(slot, unit ?? block, builtFrom === slotOrder());
}

export function shownParts() {
  if (!parts) return null;
  const { cif, owners, kinds, is_whole: isWhole } = parts.structure;
  return {
    cif,
    owners,
    colors: owners.map((owner) => kinds[owner]),
    caption: "Every unit has a color of its own. Click one to see it alone."
      + (kinds.includes(null) ? " What is not bonded to them has the usual colors." : "")
      + (isWhole ? "" : " This is the smallest cell of the framework, without what is in its pores."),
  };
}

// ---------------------------------------------------------------- going on

// Without a number, all frameworks are built.
const chosenFramework = () => ($("rebuild-framework").value ? Number($("rebuild-framework").value) : null);
const needsNet = () => parts.nets[chosenFramework() ?? 0];

function drawGoingOn() {
  const { selection, nets, n_frameworks: n } = parts;
  $("go-on").hidden = false;
  $("to-one").disabled = Boolean(selection.problem);
  $("to-one-hint").textContent = selection.problem ? `Not possible for this crystal. ${selection.problem}`
    : [selection.note, n > 1 ? `The crystal has ${n} separate frameworks, and this opens one of them.` : ""].filter(Boolean).join(" ");
  $("rebuild-framework-choice").hidden = n < 2;
  if ($("rebuild-framework").childElementCount !== nets.length + 1) {
    $("rebuild-framework").replaceChildren(
      make("option", { value: "", textContent: "all, where they are in the crystal" }),
      ...nets.map((_, i) => make("option", { value: i, textContent: nets.length > 1 ? `only number ${i + 1}` : "only one" })),
    );
  }
  if (wantsAll) $("rebuild-framework").value = "";
  // Rods take only the connections from a net, and chains are built as they are.
  const [, regular] = $("rebuild-net").options;
  regular.disabled = needsNet().periodicity < 2 || parts.units.some(isRepeating);
  if (regular.disabled) $("rebuild-net").value = "crystal";
  // How they lie in each other does not follow from a regular net.
  const isRegular = $("rebuild-net").value === "ideal";
  $("rebuild-framework").options[0].disabled = isRegular;
  if (isRegular && n > 1 && chosenFramework() === null) $("rebuild-framework").value = "0";
  drawChanges(parts.units);
  $("rebuild").hidden = !exchanged.size && !hasChanges();
  $("found-status").textContent = "";
  const plan = [...[...exchanged].map(([name, block]) => `${name} becomes ${block}`), ...describeChanges()];
  $("rebuild-hint").textContent = plan.length ? `${capitalize(plan.join(", "))}.` : "";
}

const exchangeOrder = () => ({
  blocks: Object.fromEntries(exchanged), net: $("rebuild-net").value, framework: chosenFramework(), ...changesOrder(),
});

// Slots have the same numbers as long as this does not change.
const slotOrder = () => JSON.stringify([[...exchanged], $("rebuild-net").value, chosenFramework(), chosenCells()]);

async function rebuild() {
  building = new AbortController();
  const { signal } = building;
  const hadFocus = document.activeElement === $("rebuild-start");
  $("rebuild-start").disabled = true;
  $("rebuild-cancel").hidden = false;
  if (hadFocus) $("rebuild-cancel").focus();
  $("found-status").textContent = "Building…";
  let status = "";
  const slots = slotOrder();
  await reportTo("found-message", async () => {
    const body = { ...file, ...chosenWays(), ...exchangeOrder(), uploads: page.filesOf([...exchanged.values(), ...changesBlocks()]) };
    let result;
    for await (const line of readLines(await request("/api/decompositions/builds", { body, signal }))) result = line;
    if (!result) throw new Error("The build stopped without a result. The terminal may say why.");
    if (result.error) {
      throw new Error(result.error + (result.choices?.net ? " Take the shape of the net as in the crystal." : ""));
    }
    page.showResult({ ...result, kind: REPEATING[Math.max(...parts.units.map(({ periodicity }) => periodicity))] });
    builtFrom = slots;
    status = `${result.title} is ready.`;
  });
  if (building.signal !== signal) return;
  $("rebuild-start").disabled = false;
  if (document.activeElement === $("rebuild-cancel")) $("rebuild-start").focus();
  $("rebuild-cancel").hidden = true;
  $("found-status").textContent = signal.aborted ? "Canceled." : status;
}

// Chooses net and blocks as somebody would do it by hand.
function openInOne() {
  const { selection, units } = parts;
  const known = new Set(page.blocks().map(({ name }) => name));
  const files = {};
  const blockOf = (number) => {
    if (number === null) return ""; // no linker
    const unit = units[number];
    // On the crystal's own net keep each shape, even for a known block.
    // A bundled namesake may also have a separate X for each bond.
    const keep = selection.net_text || unit.has_several_bonds;
    const block = exchanged.get(unit.name) ?? (keep ? null : unit.known_as);
    if (known.has(block)) return block;
    files[filenameOf(unit)] = unit.text;
    return filenameOf(unit);
  };
  const [nodes, edges, slots] = [selection.nodes, selection.edges, selection.slots ?? {}]
    .map((group) => Object.fromEntries(Object.entries(group).map(([type, number]) => [type, blockOf(number)])));
  if (selection.net_text) files[selection.topology] = selection.net_text;
  page.openInOne(selection.topology, selection.sheets ?? 1, { nodes, edges, slots }, files);
}

export async function codeOfParts() {
  if (!parts) return "";
  const body = { filename: file.filename, ...chosenWays(), ...exchangeOrder() };
  return (await requestJson("/api/decompositions/code", { body })).code;
}

export function connectApart(callbacks) {
  page = callbacks;
  for (const id of ["convention", ...Object.keys(TICKS)]) {
    $(id).addEventListener("change", () => {
      page.stored();
      if (file) takeApart(file);
    });
  }
  $("apart-cancel").addEventListener("click", () => running.abort());
  $("save-parts").addEventListener("click", () => {
    saveFile(`${parts.name}-parts.zip`, Uint8Array.from(atob(archive), (letter) => letter.charCodeAt(0)), "application/zip");
  });
  $("to-one").addEventListener("click", openInOne);
  $("rebuild-start").addEventListener("click", rebuild);
  $("rebuild-cancel").addEventListener("click", () => building.abort());
  connectChanges({
    addBlock: page.addBlock,
    drawn: drawGoingOn,
    changed: () => {
      drawGoingOn();
      page.changed();
    },
  });
  for (const id of ["rebuild-net", "rebuild-framework"]) {
    $(id).addEventListener("change", () => {
      if (id === "rebuild-framework") wantsAll = chosenFramework() === null;
      forgetFound();
      forgetSlots();
      drawGoingOn();
      page.changed();
    });
  }
}
