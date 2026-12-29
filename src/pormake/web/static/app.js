// The page: draws what is chosen and asks the server for everything that
// needs chemistry.

import {
  connectCrystal, crystalCode, drawExamples as drawCrystals, pickInCrystal, pickInRebuilt, restoreCrystal, shownCrystal,
} from "./crystal.js";
import { connectDefects, countMissing, drawDefects, missingSlots } from "./defects.js";
import { connectPacking, drawPacking, offerNets } from "./packing.js";
import { connectBatch, isRunning, progress, resumeBatch, startBatch } from "./many.js";
import {
  MIRRORED, allChosen, canBeEmpty, chooseStrand, describeStrand, endlessFiles, isUneven, kindIn, strandKey, strandOf, strandsAt, takeBlocks, wantedStrand, atomsInUse, batchOrder, blockOfType, chooseAll, countCombinations, buildOrder, carryOver, chosen, divide, exceptions, factsOf, filesOf, fingerprint,
  fitOf, hasDefects, isCap, isFile, isMirrored, isNetFile, isOffered, isPartOfStrand, isSamePlace, join, kindOf, mayMirror, misfit, nameOf, netOrder,
  othersThan, pruneDefects, pruneExtra, readOrder,
  newSpec, placeName, placeOfSlot, places, put, readAddress, removeMisfits, repeatingKind, repeats, selection, setDefects, setNet, setPacking, withoutPacking,
  shapesFor, slotsOf, state, storeFiles, storedFiles, suits, takenTitles, typeOfSlot, writeAddress,
  OPTIONS,
} from "./choices.js";
import {
  $, capitalize, make, plural, readLines, reportTo, request, requestJson, revealIfNarrow, saveFile,
} from "./common.js";
import { Viewer, typeColor } from "./viewer.js";
import { openWork, saveWork } from "./work.js";

const GOOD_FIT = 0.3;
const MAX_UPLOAD_BYTES = 256 * 1024;
// A change of a turn is built at once if the last build was quicker (s).
const QUICK_BUILD = 5;

let viewer = null;
let netRequest = new AbortController();
let fitRequest = new AbortController(); // ends with the place it is for
let blockRequest = new AbortController();
let buildRequest = null;
let isBuilding = false; // one structure; many are up to many.js
let building = null; // settles when the last build is over
let repacking = { last: 0, running: 0 }; // builds that only pack in another way

const periodsOf = ({ periods }) => `${periods.map((length) => length.toFixed(2)).join(" × ")} Å`;
const range = (n) => Array.from({ length: n }, (_, i) => i);
const makeOption = (value, textContent, selected = false) => make("option", { value, textContent, selected });
const makeRowOf = (cells) => make("tr", {}, ...cells.map((cell) => make("td", {}, cell ?? "")));

// -------------------------------------------------------------------- net

let opened = null; // how the net was asked for that is open or being opened
let isOpening = false;
let opening = Promise.resolve(); // settles when the last net is open or refused

function openNet(...args) {
  opening = replaceNet(...args);
}

// Opens a net. `wanted` holds what to put on it, or makes that from the net.
async function replaceNet(spec, wanted = {}, { push = true } = {}) {
  opened = spec;
  isOpening = true;
  netRequest.abort();
  netRequest = new AbortController();
  const { signal } = netRequest;
  $("net").value = spec.name;
  showNetCount();
  await reportTo("net-message", async () => {
    try {
      const net = await requestJson("/api/topologies", { body: netOrder(spec), signal });
      noteWarnings(net);
      const files = new Map([...storedFiles("uploads"), ...[...state.uploads].map(([n, f]) => [n, f.text])]);
      const uploads = await Promise.all([...files].map(([name, text]) => checkFile(name, text, spec, signal)));
      signal.throwIfAborted();
      const choices = typeof wanted === "function" ? wanted(net) : wanted;
      state.uploads = new Map(uploads.filter(Boolean).map((file) => [file.filename, file]));
      const removed = applyNet(spec, net, choices);
      drawChoices(spec, { entries: net.entries, copies: spec.copies ? [spec.copies] : [] });
      showTextForm(false);
      writeAddress({ push });
      refresh();
      if (removed.length) {
        throw new Error(`Not used, because this net or this tab has no place for it: ${removed.join(", ")}.`);
      }
    } catch (error) {
      if (!signal.aborted) {
        if (Object.keys(error.choices ?? {}).length) drawChoices(spec, error.choices);
        else opened = state.spec;
      }
      throw error;
    } finally {
      if (!signal.aborted) {
        isOpening = false;
        showNetCount();
      }
    }
  });
}

// Opens the same net with other cells or less symmetry; the blocks stay.
function changeNet(change) {
  state.actions += 1;
  // Several numbers may be changed before the first answer is there.
  const spec = { ...(opened.name === state.spec.name ? opened : state.spec), ...change };
  const [a, b, c] = state.spec.cells;
  const at = slotsOf(state.place)[0] % (state.slotInfo.size / (a * b * c));
  openNet(spec, (net) => ({ ...carryOver(net, spec.cells), ...keptOptions(), at }));
}

const keptOptions = () => ({ options: state.options, packing: state.packing, mirror: state.mirror });

const checkFile = (filename, text, spec, signal) => requestJson("/api/building-blocks", {
  body: { ...netOrder(spec), filename, text }, signal,
}).then((facts) => ({ ...facts, filename, text }), (error) => {
  if (error.name === "AbortError") throw error;
  return null;
});

// Takes over a net and the blocks that fit it. Returns what does not.
function applyNet(spec, net, wanted) {
  blockRequest.abort();
  setNet(net);
  Object.assign(state, {
    spec, nodes: {}, edges: {}, slots: {}, turns: {}, divided: new Set(), along: {}, fits: wanted.fits ?? new Map(),
    options: { ...OPTIONS, ...wanted.options }, block: null, place: null, extra: new Map(wanted.extra), missing: null,
  });
  for (const { type, classes } of net.edge_types) {
    if (classes.some((each) => each.type in (wanted.edges ?? {}))) state.divided.add(type);
  }
  const removed = takeBlocks(wanted);
  for (const [slot, turn] of Object.entries(wanted.turns ?? {})) {
    const place = typeOfSlot(Number(slot));
    const isOrder = turn.length === place?.connections && [...turn].sort((a, b) => a - b).every((n, i) => n === i);
    if (isOrder && !repeatingKind()) state.turns[slot] = turn;
  }
  pruneExtra();
  removed.push(...setDefects(wanted));
  setPacking(wanted.packing);
  const kind = repeatingKind();
  state.mirror = (mayMirror() && wanted.mirror) || "auto";
  state.arrangement = (kind && wanted.arrangement) || 1;
  if (kind) state.options = optionsOfRods();
  clearStatus();
  $("slots-note").textContent = "";
  drawNet();
  selectPlace(typeOfSlot(wanted.at) ?? places()[0]);
  show("net");
  return removed;
}

let netNames = new Set();
let netNote = "";

function noteWarnings({ warnings }) {
  if (warnings.length) netNote = warnings.join(" ");
}

function showNetCount() {
  let text = `${plural(netNames.size, "net")} to choose from. ${netNote}`;
  if (isOpening) {
    text = netNames.has(opened.name) || isNetFile(opened.name) ? "Opening the net…"
      : "Opening the net… It does not come with PORMAKE, so data may have to be downloaded from RCSR first.";
  }
  $("net-count").textContent = text;
}

function addNetNames(names) {
  netNames = new Set([...netNames, ...names]);
  const sorted = [...netNames].sort((a, b) => a.localeCompare(b, "en"));
  $("net-names").replaceChildren(...sorted.map((value) => make("option", {
    value, label: value === "stack" ? "stack: sheets on top of each other, such as pillared layers" : "",
  })));
  showNetCount();
}

// Downloads what changed since the nets of RCSR were first needed.
async function updateNets() {
  const known = netNames.size;
  $("update").disabled = true;
  $("update").textContent = "Updating…";
  await reportTo("net-message", async () => {
    const answer = await requestJson("/api/rcsr-topologies", { body: {} });
    netNote = "";
    addNetNames(answer.names);
    netNote = [`Up to date, ${plural(netNames.size - known, "new net")}.`, ...answer.warnings].join(" ");
    showNetCount();
  });
  $("update").textContent = "Update list";
  $("update").disabled = false;
}

const MOST_NETS_SHOWN = 60;

const NOT_ALL_NETS = "Not all nets could be searched, such as the layers of RCSR. The reason is in the terminal in which PORMAKE runs.";

let search = new AbortController();

// Lists the nets for what is in the fields: all of them for numbers of
// connection points, and the best ones for building blocks.
async function findNets() {
  search.abort();
  search = new AbortController();
  const { signal } = search;
  const blocks = namesIn($("blocks-wanted").value);
  $("found-nets").replaceChildren();
  try {
    const find = blocks.every((name) => /^\d+$/.test(name)) ? listNets : rankNets;
    await find(blocks, $("linker-wanted").value.trim(), Number($("wanted-periodicity").value) || null, signal);
  } catch (error) {
    if (!signal.aborted) $("found-note").textContent = error.message;
  }
}

// Takes files into the fields of the search. No net has to be open for that.
async function addWanted(files) {
  $("found-note").textContent = "";
  try {
    for (const file of files) {
      checkSize(file);
      await useBlock(file.name, await file.text());
      const { connection_points: points } = state.uploads.get(file.name);
      const names = namesIn($("blocks-wanted").value).filter((name) => name !== file.name && !/^\d+$/.test(name));
      // A sheet may have just two points. A linker between rods may have four.
      const linker = points === 2 || (points % 2 === 0 && names.some(repeats));
      if (!repeats(file.name) && linker) $("linker-wanted").value = file.name;
      else $("blocks-wanted").value = [...names, file.name].join(", ");
    }
    if (state.place) redrawPicker();
  } catch (error) {
    $("found-note").textContent = error.message;
  }
}

// Names of files may have spaces, so commas separate them if there are any.
function namesIn(text) {
  if (state.uploads.has(text.trim())) return [text.trim()];
  return text.split(/[,;]/.test(text) ? /[,;]/ : /\s/).map((name) => name.trim()).filter(Boolean);
}

async function listNets(numbers, linker, periodicity, signal) {
  if (linker) throw new Error("With a linker, give the names of the blocks, because their shapes decide which nets suit it.");
  $("found-note").textContent = "Searching…";
  const { nets, is_complete: isComplete } = await requestJson("/api/topologies/search", {
    body: { coordination_numbers: numbers.map(Number), periodicity }, signal,
  });
  signal.throwIfAborted();
  const shown = nets.slice(0, MOST_NETS_SHOWN);
  $("found-note").textContent = [
    nets.length ? `${plural(nets.length, "net")}, those with the fewest node types and symmetry edge classes first.` : "There is no such net.",
    nets.length > shown.length ? `The first ${shown.length}:` : "",
    isComplete ? "" : NOT_ALL_NETS,
  ].filter(Boolean).join(" ");
  $("found-nets").replaceChildren(...shown.map((net) => makeNetLink(net.name, {
    title: `${plural(net.coordination_numbers.length, "type")} of nodes with ${net.coordination_numbers.join(", ")} neighbors, `
      + `${net.n_edge_types === null ? "" : `${plural(net.n_edge_types, "symmetry edge class", "es")}, `}repeats in ${plural(net.periodicity, "direction")}`,
  })));
}

// The server tells which file is missing.
const isKnownFile = (name) => state.uploads.has(nameOf(name));

async function rankNets(blocks, linker, periodicity, signal) {
  $("found-note").textContent = "Trying many nets, which takes a few minutes…";
  const body = { blocks, linker, periodicity, uploads: filesOf([...blocks, linker].filter(isKnownFile)) };
  let answer;
  for await (const line of readLines(await request("/api/topologies/ranking", { body, signal }))) answer = line;
  signal.throwIfAborted();
  const { nets, is_complete: isComplete, error = "The server did not answer." } = answer ?? {};
  if (!nets) throw new Error(error);
  $("found-note").textContent = [
    nets.length ? "The best net comes first. The number is the strain of the structure, the average distortion of a bond "
      + "between two blocks. A net opens with the blocks on it." : "No net suits these blocks.",
    isComplete ? "" : NOT_ALL_NETS,
  ].filter(Boolean).join(" ");
  $("found-nets").replaceChildren(...nets.map(({ name, strain, contact, overlaps, rmsd, nodes, edges }) => {
    const textContent = `${name} ${strain.toFixed(2)}${overlaps ? ", atoms overlap" : ""}`;
    const link = make("button", { type: "button", className: "link", textContent });
    link.title = `RMSD ${rmsd.toFixed(2)}, closest atoms at ${Math.round(100 * contact)} % of the sum of their van der Waals radii`;
    link.addEventListener("click", () => {
      state.actions += 1;
      openNet(newSpec(name), { nodes, edges: linker ? Object.fromEntries(edges.map((type) => [type, linker])) : {} });
    });
    return link;
  }));
}

function makeNetLink(name, attributes) {
  const link = make("button", { type: "button", className: "link", textContent: name, ...attributes });
  link.addEventListener("click", () => openByName(name));
  return link;
}

function openByName(name) {
  $("net").value = name;
  $("net-form").requestSubmit();
}

let offered = { net: "", copies: [] }; // numbers of copies that a net allows

// Asks what the source of a net leaves open.
function drawChoices(spec, { entries = [], copies = [] }) {
  const net = `${spec.name}/${spec.entry ?? 0}`;
  // An open net names only the number in use; the others stay on offer.
  if (offered.net === net && spec.copies) copies = offered.copies;
  offered = { net, copies };
  $("entry-choice").hidden = entries.length < 2;
  $("entry").replaceChildren(...entries.map((name, i) => makeOption(i, name, i === (spec.entry ?? 0))));
  $("copies-choice").hidden = !copies.length;
  $("copies").replaceChildren(
    ...(spec.copies ? [] : [makeOption("", "Choose", true)]),
    ...copies.map((n) => makeOption(n, n, n === spec.copies)),
  );
}

function showTextForm(visible) {
  $("net-text-form").hidden = !visible;
  $("net-paste").ariaExpanded = String(visible);
}

function openText(name, text) {
  state.actions += 1;
  offered = { net: "", copies: [] };
  state.netFiles.set(name, text);
  storeFiles();
  openNet(newSpec(name));
}

async function addNetFile(file) {
  await reportTo("net-message", async () => {
    checkSize(file);
    openText(file.name, await file.text());
  });
}

function checkSize(file) {
  if (file.size > MAX_UPLOAD_BYTES) throw new Error(`${file.name} is larger than ${MAX_UPLOAD_BYTES / 1024} KB.`);
}

// Known structures, to see what a complete choice looks like.
const EXAMPLES = [
  ["HKUST-1", "copper paddlewheels and benzene rings", "net=tbo&node.0=N10&node.1=N409"],
  ["MOF-5", "Zn4O clusters and benzene linkers", "net=pcu&cells=2x2x2&node.0=N16&edge.0-0=E14"],
  ["UiO-66", "zirconium clusters with 12 neighbors", "net=fcu&node.0=N419&edge.0-0=E14"],
  ["MOF-74", "infinite zinc rods", "net=hcb&node.0=Zn-MOF-74&edge.0-0=dobdc-ring"],
];

function drawExamples() {
  const examples = EXAMPLES.map(([name, what, address]) => ({ name, what, ...readAddress(`?${address}`) }))
    // The page may be started with other blocks than those of the package.
    .filter(({ wanted }) => [wanted.nodes, wanted.edges].flatMap(Object.values).every(factsOf));
  $("examples").hidden = !examples.length || Boolean(state.net);
  $("examples").querySelector("ul").replaceChildren(...examples.map(({ name, what, spec, wanted }) => {
    const button = make("button", { type: "button" }, make("span", {},
      make("strong", { textContent: name }), make("span", { className: "detail", textContent: what })));
    button.addEventListener("click", () => {
      state.actions += 1;
      openNet(spec, wanted);
    });
    return make("li", {}, button);
  }));
}

// ---------------------------------------------------------------- symmetry

let symmetryRequest = new AbortController();

function drawSymmetry() {
  const { steps } = state.net;
  symmetryRequest.abort();
  $("symmetry").open = $("symmetry").open || steps.length > 0;
  $("steps").replaceChildren(...steps.map((textContent) => make("li", { textContent })));
  $("undo-step").hidden = !steps.length;
  $("subgroups").replaceChildren();
  $("subgroups-status").textContent = "";
  if ($("symmetry").open) listSubgroups();
}

async function listSubgroups() {
  symmetryRequest.abort();
  symmetryRequest = new AbortController();
  const { signal } = symmetryRequest;
  $("subgroups-status").textContent = "Looking for subgroups…";
  await reportTo("subgroups-status", async () => {
    const { subgroups } = await requestJson("/api/topologies/subgroups", { body: netOrder(), signal });
    signal.throwIfAborted();
    // Those that change no type only matter as a way to further ones.
    const makeStep = ({ step, label, splits }) => {
      const button = make("button", { type: "button", textContent: splits ? label : `${label}, no new types` });
      button.addEventListener("click", () => changeNet({ symmetry: [...state.spec.symmetry, step] }));
      return make("li", {}, button);
    };
    $("subgroups").replaceChildren(...subgroups.map(makeStep));
    if (!subgroups.length) $("subgroups-status").textContent = "Every node and edge has a type of its own.";
    revealSection($("symmetry"));
  });
}

// ------------------------------------------------------- node, edge types

const PERIODICITY = { 1: "chain", 2: "layer", 3: "net" };

function drawNet() {
  const { net, spec } = state;
  $("net-details").hidden = false;
  $("examples").hidden = true;
  $("net-facts").textContent = `${net.name}: ${PERIODICITY[net.periodicity]} in ${net.spacegroup}, `
    + `${plural(net.n_nodes, "node")} and ${plural(net.n_edges, "edge")} per cell`;
  $("sheets-choice").hidden = spec.name !== "stack";
  $("sheets").value = spec.sheets;
  $("gap-choice").hidden = net.periodicity === 3;
  $("net-slots").open = false;
  $("defects").open = false;
  $("packing").open = false;
  drawPlaces();
  drawSymmetry();
  identifyNet();
}

const identities = new Map(); // how to open a net of the user -> what it is
let identityRequest = new AbortController();

// Says which known net a net from a file is. That takes a few seconds, for
// which nothing else waits.
async function identifyNet() {
  identityRequest.abort();
  identityRequest = new AbortController();
  const { signal } = identityRequest;
  const { spec } = state;
  $("net-identity").hidden = !isNetFile(spec.name);
  if (!isNetFile(spec.name)) return;
  // Neither more cells nor less symmetry make another net of it.
  const body = netOrder({ ...spec, cells: [1, 1, 1], symmetry: [] });
  const key = fingerprint(body);
  let answer = identities.get(key);
  if (!answer) {
    $("net-identity").textContent = "Comparing it with the known nets…";
    try {
      for await (const line of readLines(await request("/api/topologies/identity", { body, signal }))) answer = line;
    } catch (error) {
      answer = { error: error.message };
    }
    if (signal.aborted) return;
    if (answer?.pieces) identities.set(key, answer);
  }
  $("net-identity").replaceChildren(...describeIdentity(answer));
}

function describeIdentity({ pieces, rcsr, error = "The server did not answer." } = {}) {
  if (!pieces) return [`It is not known which net this is. ${error}`];
  const total = pieces.reduce((sum, { count }) => sum + count, 0);
  const parts = total > 1 ? [`It consists of ${total} separate nets. `] : [];
  for (const { count, names, undecided } of pieces) {
    const several = count > 1 && count < total;
    const verb = several ? "are" : "is";
    let subject = "This";
    if (total > 1) subject = count === total ? "Each" : `${count} of them`;
    if (names.length) {
      parts.push(`${subject} ${verb} the net `, linkToNet(names[0], names.slice(1)), ". ");
    } else if (undecided.length) {
      parts.push(`${subject} may be the net `, ...undecided.flatMap((name) => [linkToNet(name), " or "]).slice(0, -1),
        ", but that could not be decided. ");
    } else {
      parts.push(total > 1 ? `${subject} ${verb} none of the known nets. ` : "None of the known nets is the same. ");
    }
  }
  if (!rcsr && pieces.some(({ names }) => !names.length)) {
    parts.push("The nets of RCSR are not available, so they were not compared.");
  }
  return parts;
}

// The blocks and their fits are known for a known net.
function linkToNet(name, others = []) {
  const title = others.length ? `Also called ${others.join(", ")}` : "Open the known net";
  const link = make("button", { type: "button", className: "link", textContent: name, title });
  link.addEventListener("click", () => {
    state.actions += 1;
    openNet(newSpec(name));
  });
  return link;
}

const buttonOf = (place) => $(`slot-${place.kind}-${place.type}`);

function drawPlaces() {
  for (const kind of ["node", "edge"]) {
    $(`${kind}-types`).replaceChildren(...places().filter((p) => p.kind === kind).map(makePlace));
  }
}

function makePlace(place) {
  const swatch = make("span", { className: "swatch", ariaHidden: "true" });
  if (place.kind === "node") swatch.style.background = typeColor(Number(place.type));
  else swatch.style.visibility = "hidden";
  const isClass = place.kind === "edge" && place.type !== place.pair;
  const name = isClass ? `Edge ${place.pair}, class ${place.type}` : `${capitalize(place.kind)} ${place.type}`;
  const button = make(
    "button",
    { type: "button", id: `slot-${place.kind}-${place.type}` },
    swatch,
    make("span", { textContent: name }),
    make("span", { className: "choice" }),
    make("span", { className: "detail" }),
    make("span", { className: "fit measure" }),
  );
  button.addEventListener("click", () => {
    state.actions += 1;
    selectPlace(place);
    const block = chosen(place);
    if (block) showBlock(block);
    revealIfNarrow("picker");
  });
  const item = make("li", {}, button);
  // Classes on the strand of a rod have to stay apart from the others.
  const isDivisible = place.kind === "edge" && place.classes > 1 && !places().some((p) => p.pair === place.pair && strandOf(p));
  if (isDivisible && (!isClass || isFirstClass(place))) {
    const link = make("button", {
      type: "button", className: "link",
      textContent: isClass ? `Join the classes of ${place.pair} again` : `Choose for each of ${place.classes} classes`,
      title: "Edges of one class are equal by symmetry",
    });
    link.addEventListener("click", () => {
      (isClass ? join : divide)(place.pair);
      drawPlaces();
      selectPlace(places().find((p) => p.pair === place.pair));
      selectionChanged();
    });
    if (isClass) item.prepend(link);
    else item.append(link);
  }
  return item;
}

const isFirstClass = (place) => places().find((p) => p.pair === place.pair).type === place.type;

function setFit(element, rmsd, unit = "") {
  const known = rmsd !== undefined;
  const poor = known && (rmsd === null || rmsd > GOOD_FIT);
  element.classList.toggle("poor", poor);
  element.textContent = known ? `${poor ? "poor " : ""}${unit}${rmsd === null ? "?" : rmsd.toFixed(3)}` : "";
}

// Forgets the outcome of a build that no longer matches the selection.
function clearStatus() {
  if (!isBuilding) $("build-status").textContent = "";
  $("build-message").textContent = "";
  offerNets();
}

function drawChosen() {
  const allMissing = missingSlots();
  for (const place of places()) {
    const button = buttonOf(place);
    const block = chosen(place);
    const choice = button.querySelector(".choice");
    const further = state.area === "many" ? allChosen(place).length - 1 : 0;
    choice.replaceChildren(...breakable(
      (block ?? (place.kind === "node" ? "choose" : "no linker")) + (further > 0 ? ` and ${further} more` : ""), /(?<=_)/,
    ));
    choice.classList.toggle("missing", !block && !further);
    button.ariaPressed = String(isSamePlace(place, { ...state.place, index: undefined }));
    const others = exceptions(place).length;
    const missing = countMissing(place, allMissing);
    button.querySelector(".detail").textContent = (place.kind === "node" ? `${plural(place.connections, "connection")}, ` : "")
      + `${place.count} per cell${others ? `, ${others} set apart` : ""}`
      + (place.kind === "edge" && strandOf(place) ? `, along the ${repeatingKind()}` : "")
      + (missing ? `, ${missing} taken out` : "");
    const fit = button.querySelector(".fit");
    if (further > 0) {
      setFit(fit); // each has one of its own in the list
    } else if (place.kind === "node" && !(block && (repeats(block) || factsOf(block).connection_points !== place.connections))) {
      setFit(fit, block && fitOf(place, block), "RMSD ");
    } else {
      fit.classList.remove("poor");
      fit.textContent = block ? measureOf(place, block) + (place.kind === "edge" && factsOf(block).length ? " Å" : "") : "";
    }
  }
}

// Updates everything that depends on the chosen blocks.
function refresh() {
  drawChosen();
  drawBuildButton();
  drawOptions();
  drawTurn();
  drawDefects();
  drawPacking();
  markSlots();
  markOutdated();
  updateCode();
}

function drawBuildButton() {
  const many = state.area === "many";
  $("build").textContent = many ? `Build ${plural(countCombinations(), "structure")}` : "Build";
  $("build").disabled = many ? isRunning() : isBuilding;
  $("cancel").hidden = many || !isBuilding;
  $("build-status").hidden = many;
}

// A slot and those that repeat it where the builder has enlarged the cell.
function copiesOf(slot) {
  if (state.view !== "framework" || !isCurrent()) return [slot];
  const n = state.slotInfo.size;
  return Array.from({ length: shownStructure().slots.length / n || 1 }, (_, cell) => slot + cell * n);
}

function markSlots() {
  const { place, view } = state;
  // Half of a structure with a line around it would be hard to look at.
  const all = view === "framework" ? [] : slotsOf(place);
  const selected = place.index === undefined ? all : copiesOf(place.index);
  const blocks = [...new Set(Object.values(state.slots))];
  // Colors that no type of nodes has, as far as there are enough.
  const first = state.net.node_types.length;
  const used = Object.entries(state.slots).map(([slot, block]) => [Number(slot), typeColor(first + blocks.indexOf(block))]);
  viewer?.markSlots({ selected, used: new Map(used), missing: missingSlots() });
}

function drawOptions() {
  const kind = repeatingKind();
  document.querySelectorAll("#cells input").forEach((input, axis) => {
    if (input !== document.activeElement) input.value = opened.cells[axis];
  });
  // The rods of a net in three directions go on where its strands do.
  $("cells-hint").textContent = state.net.periodicity === 3 ? "" : {
    rod: "Cells along c are periods of the same rods. With more of them, single linkers can be taken out.",
    sheet: "Cells along a and b are periods of the same sheets. With more of them, single linkers can be taken out.",
  }[kind] ?? "";
  $("mirror-choice").hidden = !mayMirror();
  $("mirror-label").textContent = `Mirror images of the ${kind ?? "block"}s`;
  $("mirror").value = state.mirror;
  $("fit-options").hidden = Boolean(kind);
  // On strands, rods share one cell with all that joins them.
  $("enlarge-choice").hidden = Boolean(kind) && state.net.periodicity === 3;
  $("optimize").checked = state.options.optimize_orientation;
  // Blocks that keep their orientation do not settle either.
  $("settle").checked = state.options.settle && state.options.optimize_orientation;
  $("settle").disabled = !state.options.optimize_orientation;
  $("symmetrize").checked = state.options.symmetrize;
  $("accuracy").value = state.options.accuracy;
  $("gap").value = state.options.gap;
  $("enlarge").value = state.options.max_enlarged_atoms;
}

// Rods and sheets have only one of the options.
const optionsOfRods = () => ({ ...OPTIONS, max_enlarged_atoms: state.options.max_enlarged_atoms });

// To be called after every change of what is to be built.
function selectionChanged() {
  if (repeatingKind()) Object.assign(state, { options: optionsOfRods(), turns: {} });
  if (!mayMirror()) state.mirror = "auto";
  pruneExtra();
  pruneDefects();
  if (!hasDefects()) state.missing = null;
  state.arrangement = 1;
  clearStatus();
  refresh();
  writeAddress();
}

function selectPlace(wanted) {
  const place = holderOf(wanted);
  // The answers belong to the list that is replaced here, as do its errors.
  fitRequest.abort();
  $("upload-message").textContent = "";
  if (!isSamePlace(place, state.place)) $("filter").value = "";
  state.place = place;
  drawPicker();
  refresh();
  if (place.kind === "node") compareBlocks(place);
}

// The edges of a strand have the rod of its nodes, which is chosen there.
function holderOf(place) {
  const strand = place.kind === "edge" && strandOf(place);
  if (!strand) return place;
  if (place.index === undefined) return places().find((p) => p.kind === "node" && p.type === String(strand.node_types[0]));
  return placeOfSlot(state.net.edges.find(({ slot }) => slot === place.index).ends[0].slot);
}

// -------------------------------------------------------- building blocks

const rowOf = new Map(); // block -> its row in the list
let headings = []; // of rods, sheets or their linkers, and of ordinary blocks

const groupOf = (reference) => (kindOf(reference) ? 0 : 1);

function drawPicker() {
  const { place } = state;
  const isNode = place.kind === "node";
  $("picker-body").hidden = false;
  $("tick").hidden = !takesSeveral(place);
  $("tick-good").hidden = !isNode;
  const type = place.index === undefined ? "" : ` (${placeName({ ...place, index: undefined })})`;
  $("picker-title").textContent = `Building blocks for ${placeName(place)}${type}`;
  drawScope();
  drawStrands();
  rowOf.clear();
  for (const name of [...state.uploads.keys(), ...atomsInUse(), ...state.blocks.keys()]) {
    if (isOffered(place, name)) rowOf.set(name, makeRow(name, factsOf(name), place));
  }
  drawAtoms();
  const hasNotes = [...rowOf.keys()].some((name) => factsOf(name).note);
  $("filter").placeholder = !hasNotes ? "Name or element, such as Zn"
    : isNode ? "Such as Zn, ZIF or silica" : "Such as ZIF, hydrogen bond";
  const measure = isNode ? "RMSD of fit" : "Length (Å)";
  const special = [...rowOf.keys()].map(kindOf).find(Boolean);
  headings = special ? [
    isNode ? makeHeading(`${capitalize(special)}s`, "points per period", describeTaking(place))
      : makeHeading("For rods and sheets", measure),
    makeHeading("Ordinary building blocks", measure),
  ] : [];
  $("measure").textContent = special ? "" : measure;
  const rows = [...headings, ...rowOf.values()];
  if (!isNode) rows.unshift(makePlainRow("No linker", "", place));
  const isOut = missingSlots().has(place.index);
  if (place.index !== undefined) {
    const others = blockOfType(place) ?? (isNode ? "not chosen yet" : "no linker");
    rows.unshift(makePlainRow(`As the rest of its type: ${others}`, undefined, place));
    if (isOut) rows.unshift(make("p", { className: "taken", textContent: describeTaken(place.index) }));
  }
  $("blocks").replaceChildren(...rows);
  sortRows();
  filterRows();
  describePicker(isNode ? describePart(place) : describeLinkers());
  if (isOut) $("blocks").scrollTop = 0; // where it says so, as nothing is chosen
  $("blocks").querySelector(":checked")?.closest("label").scrollIntoView({ block: "nearest" });
}

const atomButtons = new Map(); // shape of a single atom -> its item in the list of these

// Offers one atom in every shape with the right number of connection points.
function drawAtoms() {
  const { place } = state;
  const shapes = shapesFor(place);
  const focused = document.activeElement;
  $("atom").hidden = !shapes.length;
  $("shapes").replaceChildren(...shapes.map((shape) => {
    if (!atomButtons.has(shape)) atomButtons.set(shape, makeAtomButton(shape));
    const item = atomButtons.get(shape);
    setFit(item.querySelector(".measure"), fitOf(place, shape), "RMSD ");
    return item;
  }));
  if ($("shapes").contains(focused)) focused.focus();
}

function makeAtomButton(shape) {
  const name = shape.slice(2, -2).replaceAll("_", " ");
  const button = make("button", { type: "button" }, make("span", { textContent: name }), make("span", { className: "measure" }));
  button.addEventListener("click", () => addAtom(shape.replace("*", $("element").value)));
  return make("li", {}, button);
}

// Chooses a single atom, which is in the list as long as it is in use.
function addAtom(name) {
  const { place } = state;
  if (takesSeveral(place)) tick(place, [name], true);
  else chooseBlock(place, name);
  $("filter").value = "";
  selectPlace(place);
}

const describeTaken = (slot) => (state.removed.has(slot) ? "Taken out. A block that you choose here goes in its place."
  : "Taken out at random or together with a node.");

// Draws the list again after a change of what is out. The hint stays, as it
// may tell how far a comparison is.
function redrawPicker() {
  const { textContent } = $("picker-hint");
  drawPicker();
  $("picker-hint").textContent = textContent;
}

// Offers the slots of the type one by one. A click in the 3D view does the same.
function drawScope() {
  const { place } = state;
  const missing = missingSlots();
  const all = place.count === 1 ? `the only ${place.kind} of this type` : `all ${place.count} ${place.kind}s of this type`;
  $("scope").replaceChildren(
    makeOption("", all),
    ...slotsOf(place).map((slot) => {
      const own = state.slots[slot];
      const note = missing.has(slot) ? ": taken out" : own === undefined ? "" : `: ${own || "no linker"}`;
      return makeOption(slot, `only slot ${slot}${note}`, slot === place.index);
    }),
  );
}

function describeLinkers() {
  const kind = repeatingKind();
  if (!kind) return "A linker is optional. Without one, the nodes are joined directly.";
  const both = "A linker has half of its connection points on each side.";
  if (!canBeEmpty(state.place)) return `${both} The ${kind}s have too many of them to do without one.`;
  return `${both} Without one, the ${isAllRepeating() ? `${kind}s` : "nodes"} are joined directly.`;
}

const isAllRepeating = () => [...Object.values(state.nodes), ...Object.entries(state.slots)
  .filter(([slot]) => typeOfSlot(Number(slot)).kind === "node").map(([, block]) => block)].every(repeats);

function makeHeading(text, measure, hint = "") {
  return make("div", { className: "group" },
    make("h3", {}, text, make("span", { textContent: measure })), make("p", { className: "hint", textContent: hint }));
}

// Offers the strands that a rod can lie on if there are several.
function drawStrands() {
  const { place } = state;
  const strands = place.kind === "node" && place.index === undefined ? strandsAt(place) : [];
  $("strand-choice").hidden = strands.length < 2;
  const hasSheets = strands.some(({ kind }) => kind === "sheet");
  $("strand-label").textContent = hasSheets ? "Rods or sheets take" : "Rods take";
  $("strand").replaceChildren(...strands.map((strand) => makeOption(
    strandKey(strand), describeStrand(strand) + (hasSheets ? ` (${strand.kind})` : ""), strand === wantedStrand(place),
  )));
}

// Says before the choice of a rod what else it takes.
function describeTaking(place) {
  const strand = place.index === undefined && wantedStrand(place);
  if (!strand) return "";
  const others = strand.node_types.filter((type) => String(type) !== place.type);
  const nodes = others.length ? `node${others.length > 1 ? "s" : ""} ${others.join(", ")} and ` : "";
  return `A ${strand.kind} also takes ${nodes}${describeStrand(strand)}, so nothing else is chosen there.`;
}

// Why there is nothing to choose for a single node on a strand.
const describePart = (place) => (isPartOfStrand(place)
  ? `This node is a part of a ${repeatingKind()}, which has one block for all of its slots.` : "");

function describePicker(text) {
  $("picker-hint").textContent = text;
}

// Lets a long formula break between elements, not inside "O13", and a name
// where it is told to.
const breakable = (text, at = /(?=[A-Z])/) => text.split(at).flatMap((part) => [make("wbr"), part]);

// The block in the list that a choice stands for; undefined follows the type.
function choiceIn(place) {
  const block = place.index === undefined ? chosen(place) ?? (place.kind === "edge" ? "" : undefined) : state.slots[place.index];
  return block === undefined ? undefined : nameOf(block);
}

const takesSeveral = (place) => state.area === "many" && place.index === undefined;

function makeRadio(name, place) {
  if (takesSeveral(place)) {
    const box = make("input", { type: "checkbox", name: "block", value: name });
    box.checked = allChosen(place).map(nameOf).includes(name);
    box.addEventListener("change", () => tick(place, [name], box.checked));
    return box;
  }
  const radio = make("input", { type: "radio", name: "block", value: name ?? "" });
  radio.checked = !missingSlots().has(place.index) && choiceIn(place) === name && (name !== undefined || place.index !== undefined);
  radio.addEventListener("change", () => chooseBlock(place, name));
  return radio;
}

const makePlainRow = (textContent, name, place) => make(
  "label", {}, makeRadio(name, place), make("span", { className: "none", textContent }),
);

function makeRow(name, facts, place) {
  const measure = make("span", { className: "measure" });
  if (hasShape(place, name)) {
    setFit(measure, fitOf(place, name));
  } else {
    const uneven = isUneven(place, name);
    measure.textContent = (uneven ? "uneven, " : "") + measureOf(place, name);
    measure.classList.toggle("poor", uneven);
  }
  return make(
    "label",
    { className: isLong(name) ? "long" : "" },
    makeRadio(name, place),
    make("span", { className: "name", textContent: name }),
    make("span", { className: "formula" }, ...breakable(facts.formula || "no atoms"),
      ...(noteOf(facts) ? [make("span", { className: "note", textContent: noteOf(facts) })] : [])),
    measure,
  );
}

// Such a name does not fit into its column; the formula then goes below it.
const isLong = (name) => name.length > 10;

// What the formula does not tell.
const noteOf = ({ note, open_ends: open }) => [note, open && plural(open, "open end")].filter(Boolean).join(", ");

// Whether a block is compared with the shape of a node.
const hasShape = (place, reference) => place.kind === "node" && !repeats(reference)
  && factsOf(reference).connection_points === place.connections;

// What to go by when choosing, apart from the fit of an ordinary block.
function measureOf(place, reference) {
  const facts = factsOf(reference);
  if (repeats(reference)) return `${facts.connection_points} per ${periodsOf(facts)}`;
  return place.kind === "edge" && facts.length ? facts.length.toFixed(1) : `${facts.connection_points} points`;
}

function sortRows() {
  const { place } = state;
  const measure = (name) => {
    if (hasShape(place, name)) return fitOf(place, name) ?? Infinity;
    if (repeats(name)) {
      // Those that can be built on this net come first, then others of crystals with this
      // net, and then the order of find_periodic_blocks.
      const { nets = [], builds_on: good = [], order = 0 } = factsOf(name);
      const nearest = [good, nets].findIndex((list) => list.includes(state.net.name));
      return (isUneven(place, name) ? 3 : nearest < 0 ? 2 : nearest) * 10000 + order;
    }
    // Those that fit only over several periods come last.
    const { length, connection_points: n } = factsOf(name);
    return isUneven(place, name) ? 2000 + n : (place.kind === "edge" && length) || 1000 + n;
  };
  const order = [...rowOf.keys()].sort((a, b) => (groupOf(a) - groupOf(b))
    || (isFile(b) - isFile(a))
    // Differences below what is shown would look like no order at all.
    || (Math.round(measure(a) * 1000) - Math.round(measure(b) * 1000) || 0)
    || a.localeCompare(b, "en", { numeric: true }));
  const focused = document.activeElement;
  for (const group of [0, 1]) {
    if (headings.length) $("blocks").append(headings[group]);
    $("blocks").append(...order.filter((name) => groupOf(name) === group).map((name) => rowOf.get(name)));
  }
  if ($("blocks").contains(focused)) focused.focus();
}

function filterRows() {
  const text = $("filter").value.trim();
  const words = (each) => each.toLowerCase().replaceAll("-", " ");
  const shown = [0, 0];
  for (const [name, row] of rowOf) {
    // Case matters in formulas only: Co is not CO.
    const facts = factsOf(name);
    const visible = name.toLowerCase().includes(text.toLowerCase()) || facts.formula.includes(text)
      || words(noteOf(facts)).includes(words(text));
    row.hidden = !visible;
    shown[groupOf(name)] += visible;
  }
  headings.forEach((heading, group) => { heading.hidden = !shown[group]; });
  $("no-blocks").hidden = shown[0] + shown[1] > 0;
}

async function compareBlocks(place) {
  fitRequest = new AbortController();
  const { signal } = fitRequest;
  if (isPartOfStrand(place)) return;
  if (!state.fits.has(place.type)) state.fits.set(place.type, new Map());
  const fits = state.fits.get(place.type);
  const bundled = [...rowOf.keys()].filter((name) => state.blocks.has(name));
  const ordinary = bundled.filter((name) => hasShape(place, name));
  // The server compares every shape, also those that do not go with a rod.
  const wantedFits = [...ordinary, ...shapesFor(place)];
  const total = wantedFits.length;
  const countDone = () => wantedFits.filter((name) => fits.has(name)).length;
  const showFit = (name) => setFit(rowOf.get(name).querySelector(".measure"), fitOf(place, name));
  const finish = () => {
    sortRows();
    const special = bundled.filter(repeats);
    const others = bundled.length - ordinary.length - special.length;
    describePicker((special.length ? `${plural(special.length, kindOf(special[0]))}, and ` : "")
      + `${plural(ordinary.length, "block")} with ${plural(place.connections, "connection point")}, `
      + `best fit first. An RMSD below ${GOOD_FIT} is usually good.`
      + (others ? ` ${plural(others, "other")} can share the connection points of the ${repeatingKind()}s.` : ""));
  };
  if (countDone() === total) {
    finish();
    return;
  }
  await reportTo("upload-message", async () => {
    describePicker("Comparing the shapes…");
    try {
      const response = await request("/api/topologies/fits", {
        body: { ...netOrder(), node_type: place.type }, signal,
      });
      for await (const { name, rmsd } of readLines(response)) {
        signal.throwIfAborted();
        fits.set(name, rmsd);
        if (rowOf.has(name)) {
          showFit(name);
        } else { // the shape of single atoms
          drawAtoms();
          atomsInUse().filter((atom) => rowOf.has(atom)).forEach(showFit);
        }
        describePicker(`Comparing the shapes… ${countDone()} of ${total}`);
      }
      // An answer that is cut off ends like a complete one.
      if (countDone() < total) throw new Error("The comparison stopped early.");
    } catch (error) {
      if (!signal.aborted) {
        sortRows();
        describePicker(`Only ${countDone()} of ${total} blocks were compared. `
          + `Choose ${placeName(place)} again to go on.`);
      }
      throw error;
    }
    finish();
    refresh();
  });
}

function chooseBlock(place, name) {
  state.actions += 1;
  state.removed.delete(place.index); // what gets a block is there again
  put(place, name);
  nodeChanged(place);
  selectionChanged();
  if (place.index !== undefined) drawScope();
  if (chosen(place)) showBlock(chosen(place));
}

// Takes away what does not go with a new block on a node.
function nodeChanged(place) {
  $("slots-note").textContent = place.kind === "node" && chosen(place) ? removeMisfits(place) : "";
  // A rod may have divided a type of edges.
  if (state.net.strands?.length) drawPlaces();
}

// Adds blocks to those that a place is tried with, or takes them away.
function tick(place, names, checked) {
  state.actions += 1;
  const before = allChosen(place);
  const others = before.filter((block) => !names.includes(nameOf(block)));
  let blocks = checked ? [...before, ...names.filter((name) => !before.map(nameOf).includes(name))] : others;
  // Rods and ordinary blocks never mix, so the last one ticked counts.
  if (place.kind === "node") blocks = blocks.filter((block) => repeats(block) === repeats(names.at(-1)));
  chooseAll(place, blocks);
  nodeChanged(place);
  selectionChanged();
  const now = allChosen(place).map(nameOf);
  for (const box of $("blocks").querySelectorAll("input")) box.checked = now.includes(box.value);
  if (checked && names.length === 1 && names[0]) showBlock(names[0]);
}

function tickShown(isWanted) {
  const { place } = state;
  const shown = [...rowOf].filter(([, row]) => !row.hidden).map(([name]) => name).filter(isWanted);
  // Of blocks that do not mix, those of the first kind in the list.
  const names = place.kind === "node" ? shown.filter((name) => repeats(name) === repeats(shown[0])) : shown;
  if (names.length) tick(place, names, true);
}

let lastUpload = Promise.resolve();

// One file after the other, so that the last one chosen counts.
function addFile(file) {
  const { net, place } = state;
  lastUpload = lastUpload.then(() => reportTo("upload-message", () => checkAndAdd(file, net, place)));
}

async function checkAndAdd(file, net, place) {
  checkSize(file);
  const text = await file.text();
  let facts;
  let current;
  do { // again if another net was opened, as the block is compared with it
    current = opening;
    await current;
    facts = await requestJson("/api/building-blocks", {
      body: { ...netOrder(), filename: file.name, text },
    });
  } while (opening !== current);
  state.uploads.set(file.name, { ...facts, filename: file.name, text });
  storeFiles();

  if (net !== state.net || !isSamePlace(place, state.place)) {
    selectPlace(state.place);
    const points = plural(facts.connection_points, "connection point");
    throw new Error(`${file.name} has ${points} and is listed for the types it fits.`);
  }
  $("filter").value = "";
  if (isCap(file.name)) throw new Error(`${file.name} can be a cap where linkers or clusters are taken out.`);
  const problem = misfit(place, file.name);
  if (problem) showBlock(file.name);
  else chooseBlock(place, file.name);
  selectPlace(place);
  if (problem) throw new Error(`${problem}. It is listed for the types it fits.`);
  if (facts.warnings.length) throw new Error(facts.warnings.join(" "));
}

// ------------------------------------------------------ turn of one block

let turnChoices = { key: "", turns: [] };

const canTurn = ({ index }) => index !== undefined && chosen(state.place) && !repeatingKind()
  && !missingSlots().has(index);

async function drawTurn() {
  const { place } = state;
  $("turn-choice").hidden = !canTurn(place);
  if (!canTurn(place)) return;
  const block = chosen(place);
  const key = JSON.stringify([state.spec, place.index, block]);
  if (turnChoices.key !== key) {
    turnChoices = { key, turns: [] };
    $("turn").textContent = "Turn";
    for (const id of ["turn-back", "turn-on", "turn-free"]) $(id).disabled = true;
    const body = { ...netOrder(), slot: String(place.index), block };
    body.uploads = { ...body.uploads, ...filesOf([block]) };
    const answer = await requestJson("/api/turns", { body }).catch(() => ({ turns: [] }));
    if (turnChoices.key !== key) return;
    turnChoices.turns = answer.turns;
  }
  const { turns } = turnChoices;
  const at = currentTurn();
  const fixed = place.index in state.turns;
  $("turn").textContent = `Turn: ${fixed ? "" : "automatic"}${at >= 0 ? `${fixed ? "" : ", "}${at + 1} of ${turns.length}` : ""}`;
  $("turn-back").disabled = $("turn-on").disabled = turns.length < 2;
  $("turn-free").disabled = !fixed;
}

// The position of the fixed turn, or of the one that the builder chose.
function currentTurn() {
  const { index } = state.place;
  const turn = state.turns[index] ?? (isCurrent() ? shownStructure().slots[index]?.turn : undefined);
  return turnChoices.turns.findIndex((each) => String(each) === String(turn));
}

function setTurn(turn) {
  const { index } = state.place;
  const goOn = isCurrent() && state.result.seconds < QUICK_BUILD && !isBuilding;
  if (turn) state.turns[index] = turn;
  else delete state.turns[index];
  selectionChanged();
  if (goOn) startBuild();
}

function step(by) {
  const { turns } = turnChoices;
  const at = currentTurn();
  setTurn(turns[at < 0 ? 0 : (at + by + turns.length) % turns.length]);
}

// ---------------------------------------------------------------- 3D view

async function showBlock(reference) {
  const name = nameOf(reference);
  blockRequest.abort();
  blockRequest = new AbortController();
  const { signal } = blockRequest;
  const { actions } = state;
  let structure = state.uploads.get(name);
  if (!isFile(name)) {
    try {
      structure = await requestJson(`/api/building-blocks/${encodeURIComponent(name)}`, { signal });
    } catch (error) {
      if (!signal.aborted) $("caption").textContent = error.message;
      return;
    }
  }
  if (isMirrored(reference)) {
    const atoms = structure.atoms.map(([symbol, ...position]) => [symbol, ...position.map((x) => -x)]);
    structure = { ...structure, atoms };
  }
  // Together, so that no view shows the atoms of one under the name of another.
  Object.assign(state, { block: reference, structure });
  // Do not take the view away from someone who went on to something else.
  if (state.actions === actions || state.view === "block") show("block");
  else drawTabs();
}

function drawTabs() {
  const available = {
    net: state.net, block: state.block, framework: state.result, crystal: shownCrystal(), unit: state.unit,
  };
  const inArea = state.area === "crystal" ? ["crystal", "unit", ...(state.result ? ["framework"] : [])] : ["net", "block", "framework"];
  for (const button of document.querySelectorAll("#tabs button")) {
    button.hidden = !inArea.includes(button.dataset.view);
    button.disabled = !available[button.dataset.view];
    button.ariaPressed = String(button.dataset.view === state.view);
  }
  $("net-actions").hidden = state.view !== "net";
  $("block-actions").hidden = state.view !== "block";
  $("structure-actions").hidden = true; // see colorCopies()
}

function show(view) {
  state.view = view;
  drawTabs();
  $("view-message").textContent = "";
  if (view === "net") {
    viewer?.showNet(state.net);
    if (state.place) markSlots();
    colorNets();
  } else if (view === "block") {
    $("caption").textContent = describeShownBlock();
    drawBlockActions();
    viewer?.showBlock(state.structure);
  } else if (view === "crystal") {
    const crystal = shownCrystal();
    $("caption").textContent = crystal?.caption ?? "";
    if (crystal) viewer?.showStructure(crystal);
    else viewer?.clear();
    colorCopies();
    viewer?.markBonds(crystal?.marks ?? []);
  } else if (view === "unit") {
    $("caption").textContent = state.unit.caption;
    viewer?.showBlock(state.unit.structure);
  } else {
    const { title, cif, owners } = shownStructure();
    const { kind, isUpright } = state.result;
    // Rods on strands run in any direction, so they are shown like other nets.
    const cells = viewer?.showStructure({ cif, kind: isUpright ? kind : null, owners, repeats: repeatsOf(shownStructure()) }) ?? [1, 1, 1];
    colorCopies();
    const along = kind === "rod" && isUpright ? " Seen along the rods." : "";
    const several = cells.some((n) => n > 1) ? ` ${cells.join(" × ")} cells are drawn.` : "";
    $("caption").textContent = `${title}.${along}${several} `
      + (owners.length ? "Building blocks on the faces of the cell are drawn whole."
        : "Atoms outside the cell are bonded across its faces.");
    if (isCurrent()) markSlots();
  }
  if (viewer?.nHydrogenBonds) $("caption").textContent += " Fine dashed lines: hydrogen bonds.";
}

// Layers say how they are stacked only next to each other.
const repeatsOf = ({ packing }) => (packing?.kind === "layers" ? [2, 2, packing.copies > 1 ? 2 : 3] : undefined);

// The nodes have the colors of their types, or those of the nets if several go
// through each other.
function colorNets() {
  const { name, periodicity } = state.net;
  const one = periodicity === 3 ? "net" : "layer";
  const hasSeveral = viewer?.nParts > 1;
  const isByNet = hasSeveral && $("color-nets").checked;
  $("color-nets-choice").hidden = !hasSeveral;
  $("color-nets-label").textContent = `A color for each ${one}`;
  $("caption").textContent = `Net ${name}. ${isByNet ? `Each ${one} has its own color.` : "The colors are those of the node types."} `
    + "Click a node or an edge to choose a block for it alone, or to take it out.";
  viewer?.colorBy(isByNet ? "part" : null);
}

// Gives every unit of a crystal, or every layer or net of a structure, a color
// of its own.
function colorCopies() {
  let colors;
  let what = "unit";
  if (state.view === "crystal") {
    colors = shownCrystal()?.colors;
  } else {
    const { packing } = shownStructure();
    if (packing?.copies > 1) colors = packing.copy_of_atom;
    what = packing?.kind === "layers" ? "layer" : "net";
  }
  const canColor = Boolean(viewer && colors);
  $("structure-actions").hidden = !canColor;
  if (!canColor) return;
  $("color-copies-label").textContent = `A color for each ${what}`;
  viewer.colorBy($("color-copies").checked ? colors : null);
}

// A click on a node, an edge or a part of a block selects its slot alone.
function pick(hit) {
  if (state.area === "crystal") {
    if (state.view === "crystal") pickInCrystal(hit);
    if (state.view === "framework") pickInRebuilt(hit?.slot, shownStructure().slots);
    return;
  }
  const slot = state.view === "framework" ? hit?.slot % state.slotInfo.size : hit?.slot;
  if (!state.slotInfo.has(slot) || (state.view === "framework" && !isCurrent())) return;
  state.actions += 1;
  selectPlace(placeOfSlot(slot));
}

function describeShownBlock() {
  const facts = factsOf(state.block);
  const { formula, connection_points: n } = facts;
  const charge = facts.charge === undefined ? "" : ` Partial charges add up to ${facts.charge.toFixed(3)} e.`;
  const open = facts.open_ends ? ` Nothing is bonded at ${facts.open_ends} of them.` : "";
  if (!repeats(state.block)) {
    const note = facts.note ? `, ${facts.note}` : "";
    return `${state.block}, ${formula || "no atoms"}${note}. Pink: the ${n} connection points.${open}${charge}`;
  }
  const copies = Array(facts.periods.length).fill(state.structure.repeats).join(" × ");
  const from = facts.source ? ` From the crystal ${facts.source}.` : "";
  const hydrogen = facts.hydrogen ? ` It ${facts.hydrogen}.` : "";
  return `${state.block}, ${formula} per ${periodsOf(facts)}. A ${facts.kind} that continues along the dashed bonds; `
    + `${copies} periods are drawn. Pink: the ${n} connection points of each.${charge}${from}${hydrogen}`;
}

function drawBlockActions() {
  const { block, place } = state;
  $("block-cif").hidden = repeats(block);
  // Only where the block on the screen is the one that is chosen.
  $("mirror-image-choice").hidden = repeats(block) || nameOf(chosen(place) ?? "") !== nameOf(block);
  $("mirror-image").checked = isMirrored(block);
}

function drawNetSlots() {
  const { slotInfo, net } = state;
  if (!$("net-slots").open) return;
  const next = new Map([...slotInfo.keys()].map((slot) => [slot, []]));
  for (const { slot, ends } of net.edges) {
    for (const end of ends) {
      next.get(slot).push(end.slot);
      next.get(end.slot).push(slot);
    }
  }
  const rows = [...slotInfo].sort(([a], [b]) => a - b).map(([slot, { type, symmetryType }]) => makeRowOf(
    [slot, type, symmetryType ?? "", next.get(slot).sort((a, b) => a - b).join(", ")],
  ));
  $("net-slot-rows").replaceChildren(...rows);
}

const saveNet = () => reportTo("view-message", async () => {
  const body = { ...netOrder(), edge_atoms: $("net-edge-atoms").checked, scale: Number($("net-scale").value) };
  const { cif } = await requestJson("/api/topologies/file", { body });
  saveFile(`${state.net.name}.cif`, cif, "chemical/x-cif");
});

const saveNetAsCgd = () => reportTo("view-message", async () => {
  const { cgd } = await requestJson("/api/topologies/file", { body: { ...netOrder(), format: "cgd" } });
  saveFile(`${state.net.name}.cgd`, cgd);
});

const saveBlock = (format) => reportTo("view-message", async () => {
  const { block } = state;
  const files = await requestJson("/api/building-blocks/files", { body: { block, uploads: filesOf([block]) } });
  const stem = nameOf(block).replace(/\.xyz$/, "") + (isMirrored(block) ? "-mirrored" : "");
  saveFile(`${stem}.${format}`, files[format], format === "cif" ? "chemical/x-cif" : "chemical/x-xyz");
});

// ------------------------------------------------------------------ build

async function buildAll() {
  $("build").disabled = true;
  $("batch-message").textContent = "";
  await reportTo("build-message", () => startBatch({ ...batchOrder(), endless: endlessFiles() }));
  drawBuildButton();
  revealIfNarrow("batch");
}

// Tells whether everything is there that a build needs, or leads to what is not.
function isComplete() {
  const missing = places().find((place) => place.kind === "node" && !chosen(place));
  if (missing) {
    selectPlace(missing);
    $("build-message").textContent = `Choose a building block for ${placeName(missing)} first.`;
    return false;
  }
  if (state.missing?.problem) $("defects-cells").focus(); // the problem and its solution stand there
  return !state.missing?.problem;
}

const startBuild = () => { building = build(); };

// Changes the packing. The server still has the framework that was built last,
// so a structure on the screen follows at once.
async function changePacking(change) {
  state.actions += 1;
  change();
  clearStatus();
  refresh();
  writeAddress();
  const { result } = state;
  const isSame = result && result.unpacked === fingerprint(withoutPacking(buildOrder()));
  if (!isSame || state.area !== "one" || (isBuilding && !repacking.running)) return;
  const number = ++repacking.last;
  repacking.running += 1;
  buildRequest?.abort();
  await building;
  if (number === repacking.last && !isCurrent()) {
    startBuild();
    await building;
  }
  repacking.running -= 1;
}

async function build() {
  if (!isComplete()) return;
  if (state.area === "many") {
    await buildAll();
    return;
  }
  const order = buildOrder();
  const started = performance.now();
  const seconds = () => Math.round((performance.now() - started) / 1000);
  const { actions } = state;
  const kinds = kindsOf(order);

  buildRequest = new AbortController();
  isBuilding = true;
  $("larger").disabled = true;
  drawBuildButton();
  $("build-status").textContent = "Building… You can go on browsing.";
  // Silent for screen readers, which would read out every second.
  const clock = make("span", { ariaHidden: "true" });
  $("build-status").append(" ", clock);
  const timer = setInterval(() => { clock.textContent = `${seconds()} s`; }, 1000);
  let status = "";
  await reportTo("build-message", async () => {
    const response = await request("/api/builds", {
      body: { ...order, taken: takenTitles() }, signal: buildRequest.signal,
    });
    let result;
    for await (const line of readLines(response)) result = line;
    if (!result) throw new Error("The build stopped without a result. The terminal may say why.");
    if (result.error) {
      offerNets(result.choices);
      const earlier = fingerprint(order) === fingerprint(buildOrder()) ? ""
        : `Your earlier selection for the net ${order.topology}: `;
      throw new Error(earlier + result.error);
    }
    const built = { ...result, ...kinds, ...fingerprintsOf(order), shown: result.arrangements?.[0].number ?? 1, seconds: seconds() };
    state.titles.set(result.title, built.order);
    status = `${result.title} is ready.`;
    if (state.area !== "one") {
      kept.one = { ...kept.one, result: built };
      return;
    }
    state.result = built;
    // The address may ask for another than the best arrangement.
    const hasNumber = ({ number }) => number === state.arrangement;
    if (isCurrent() && result.arrangements?.some(hasNumber)) state.result.shown = state.arrangement;
    drawResult();
    markOutdated();
    writeAddress();
    updateCode();
    drawTurn();
    // Do not take the view away from someone who went on to something else.
    if (state.actions === actions) {
      show("framework");
      revealIfNarrow("view");
    } else {
      show(state.view);
    }
  });
  clearInterval(timer);
  $("build-status").textContent = buildRequest.signal.aborted ? "Canceled." : status;
  isBuilding = false;
  $("larger").disabled = false;
  drawBuildButton();
}

// The kind of what repeats by itself, and whether that has the direction in
// which the builder lays the rods of a layer, which is c.
function kindsOf(order) {
  return { kind: kindIn(order), isUpright: !Object.values(order.edges).some((block) => block && repeats(block)) };
}

// Rods and sheets come in several arrangements, everything else in one.
const shownStructure = () => state.result.arrangements?.find(({ number }) => number === state.result.shown) ?? state.result;
const fingerprintsOf = (order) => ({ order: fingerprint(order), unpacked: fingerprint(withoutPacking(order)) });
const percent = (fraction) => (fraction === null ? "none" : `${(100 * fraction).toFixed(0)}%`);

function drawResult() {
  const { result } = state;
  $("result").hidden = false;
  $("result-title").textContent = `Built: ${result.title}`;
  drawArrangements();
  drawShown();
}

function drawArrangements() {
  const { arrangements = [], n_arrangements: n, may_have_more: mayHaveMore, n_without_room: noRoom, shown } = state.result;
  $("arrangements").hidden = arrangements.length < 2 && !(n > 1);
  $("arrangements-hint").textContent = `The ${state.result.kind}s fit together in ${n} ways, best first.`
    + (mayHaveMore ? " There may be more." : "")
    + (noRoom ? ` ${noRoom} of them do not fit into this packing.` : "")
    + (n > arrangements.length + (noRoom ?? 0) ? ` Only the best ${arrangements.length} are shown, as the structures are large.` : "")
    + " Contact: the closest atoms that are not bonded, relative to their van der Waals distance.";
  $("arrangement-rows").replaceChildren(...arrangements.map((each) => {
    const { number } = each;
    const radio = make("input", { type: "radio", name: "arrangement", value: number, checked: number === shown });
    radio.addEventListener("change", () => chooseArrangement(number));
    const cell = each.cell.map((x, k) => x.toFixed(k < 3 ? 2 : 1));
    const contact = make("td", { textContent: percent(each.min_contact) + (each.overlaps ? ", overlap" : "") });
    contact.classList.toggle("poor", each.overlaps);
    const row = make(
      "tr",
      {},
      make("td", {}, make("label", {}, radio, String(number))),
      ...[cell.slice(0, 3).join(" "), cell.slice(3).join(" "), each.max_gap.toFixed(2), each.max_bend.toFixed(1)]
        .map((textContent) => make("td", { textContent })),
      contact,
      make("td", { textContent: each.mirrored.length ? "yes" : "no" }),
    );
    row.addEventListener("click", (event) => { if (!event.target.closest("label")) radio.click(); });
    return row;
  }));
}

function chooseArrangement(number) {
  state.actions += 1;
  state.result.shown = number;
  drawShown();
  show("framework");
  refresh();
  writeAddress();
}

// Shows the facts of the structure in the 3D view and offers its file.
function drawShown() {
  const { result } = state;
  const shown = shownStructure();
  const [a, b, c, alpha, beta, gamma] = shown.cell;
  const warnings = shown === result ? result.warnings : [...shown.warnings, ...result.warnings];
  $("warnings").replaceChildren(...warnings.map((textContent) => make("li", { textContent })));
  const facts = {
    Atoms: `${shown.n_atoms.toLocaleString("en")} (${shown.formula})`,
    Cell: `a ${a.toFixed(2)}, b ${b.toFixed(2)}, c ${c.toFixed(2)} Å; `
      + `α ${alpha.toFixed(1)}, β ${beta.toFixed(1)}, γ ${gamma.toFixed(1)}°`,
    ...(shown.is_enlarged ? {
      "Cells of the net": `${shown.cells.replaceAll("x", " × ")}, as the blocks arrange better there`,
    } : {}),
    ...(shown === result ? {
      "RMSD of nodes": `${result.mean_rmsd.toFixed(3)} mean, ${result.max_rmsd.toFixed(3)} worst`,
    } : {}),
    "Bonds between blocks": `at most ${shown.max_joint_length.toFixed(2)} Å`,
    ...(shown === result ? {
      "Strain per bond": describeStrain(result),
    } : {
      "Largest gap, bend": `${shown.max_gap.toFixed(2)} Å, ${shown.max_bend.toFixed(1)}°`,
    }),
  };
  if (shown.min_contact !== undefined) {
    facts["Closest contact"] = `${percent(shown.min_contact)} of the van der Waals distance`
      + (shown.overlaps ? ", so atoms overlap" : "");
  }
  if (shown.packing) Object.assign(facts, describePacking(shown.packing));
  if (shown.mirrored) facts["Mirror images"] = shown.mirrored.length ? `of ${shown.mirrored.join(", ")}` : "none";
  if (shown.charge !== null) facts["Partial charges"] = `add up to ${shown.charge.toFixed(3)} e per cell`;
  drawFacts("facts", facts);
  $("strain-hint").hidden = shown !== result || result.joint_strain === null;
  drawNumbers();
  URL.revokeObjectURL($("download").href);
  $("download").href = URL.createObjectURL(new Blob([shown.cif], { type: "chemical/x-cif" }));
  $("download").download = `${shown.title}.cif`;
}

function describeStrain({ settled, joint_strain: strain, joint_strain_before: before }) {
  if (settled) return `${strain.toFixed(2)}, and ${before.toFixed(2)} before the blocks settled`;
  return `${strain === null ? "not known with open ends" : strain.toFixed(2)}, the blocks stayed in their places`;
}

function describePacking({ kind, summary, room, overlaps, slip, direction }) {
  const between = kind === "layers" ? "Between layers" : "Between nets";
  const facts = { Packing: summary };
  if (slip) facts.Slip = `${slip.toFixed(2)} Å, ${direction.toFixed(0)}° from a`;
  if (room !== null) facts[between] = `${percent(room)} of the van der Waals distance${overlaps ? ", so atoms overlap" : ""}`;
  return facts;
}

function drawFacts(id, facts) {
  $(id).replaceChildren(...Object.entries(facts).flatMap(([name, value]) => [
    make("dt", { textContent: name }), make("dd", { textContent: value }),
  ]));
}

const inDegrees = (angle) => (angle === null ? "none" : `${angle.toFixed(1)}°`);

// Everything that the builder tells about the structure.
function drawNumbers() {
  if (!$("numbers").open) return;
  const { result } = state;
  const shown = shownStructure();
  drawFacts("more-facts", shown === result ? {
    "Misfit of the net": result.relax_obj.toFixed(3),
    ...(result.settled ? { "Symmetry kept while settling": result.settled_symmetry ?? "none" } : {}),
    ...(result.exact_blocks?.length ? {
      "Point groups of the blocks": result.exact_blocks
        .map(({ block, group, shift }) => `${block} ${group} (atoms moved by up to ${shift.toFixed(2)} Å)`).join(", "),
    } : {}),
    "Twist deviation": `${inDegrees(result.mean_twist)} mean, ${inDegrees(result.max_twist)} worst`,
  } : {
    "Misfit of all gaps and bends": shown.relax_obj.toFixed(4),
    "Gap of a linker": `${shown.mean_rmsd.toFixed(3)} Å mean, ${shown.max_rmsd.toFixed(3)} Å worst`,
    "Twist deviation": inDegrees(shown.max_twist),
    ...(result.kind ? { "Change of the periods": `at most ${(100 * shown.strain).toFixed(2)}%` } : {}),
  });
  $("slot-rows").replaceChildren(...shown.slots.map(({ slot, type, block, unit, turn, twists }) => makeRowOf([
    makeSlot(slot), type, (block ?? "none") + (unit && unit !== block ? ` for ${unit}` : ""), turn?.join(" ") ?? "", (twists ?? []).map((x) => (x === null ? "-" : x.toFixed(1))).join(", "),
  ])));
}

// Does what a click on the block in the 3D view does.
function makeSlot(slot) {
  if (state.area !== "crystal") return slot;
  const button = make("button", { type: "button", className: "link", textContent: slot, title: "Choose what is on this slot" });
  button.addEventListener("click", () => pickInRebuilt(slot, shownStructure().slots));
  return button;
}

const isCurrent = () => state.area !== "crystal" && state.result?.order === fingerprint(buildOrder());

// The result stays when the user goes on, but nobody should take it for the
// current selection, whose Python code is shown below it.
function markOutdated() {
  const current = isCurrent();
  $("outdated").hidden = !state.result || current || state.area !== "one";
  if (current) state.arrangement = state.result.shown;
  const larger = largerCell();
  $("advice").hidden = !(current && larger);
  if (larger) $("larger").textContent = `Build ${larger.join(" × ")} cells`;
}

// The recommended numbers of cells, if the page can ask for them.
function largerCell() {
  const cells = state.result?.larger_cell?.split("x").map(Number);
  return cells?.every((n) => n <= 9) ? cells : null;
}

// ------------------------------------------------------------------ areas

// What each area showed last, as all of them share one 3D view.
const kept = {};

function drawAreas() {
  const names = { one: "One structure", many: `Many structures${progress()}`, crystal: "Crystal to blocks" };
  for (const button of document.querySelectorAll("#areas button")) {
    button.ariaPressed = String(button.dataset.area === state.area);
    button.textContent = names[button.dataset.area];
  }
  document.body.dataset.area = state.area;
  for (const id of ["setup", "picker"]) $(id).hidden = state.area === "crystal";
  for (const id of ["crystal", "units"]) $(id).hidden = state.area !== "crystal";
  $("adopt").hidden = state.area !== "many";
}

function openArea(area) {
  if (area === state.area) return;
  state.actions += 1;
  kept[state.area] = { result: state.result, view: state.view };
  const { result = null, view = "net" } = kept[area] ?? {};
  Object.assign(state, { area, result });
  clearStatus();
  drawAreas();
  $("result").hidden = !result;
  if (area === "crystal" || !state.net) {
    if (result) {
      drawResult();
      markOutdated();
    }
    writeAddress();
    updateCode();
    drawTabs();
    $("caption").textContent = "";
    if (area === "crystal") {
      restoreCrystal();
      show(view === "net" ? "crystal" : view);
    } else {
      viewer?.clear();
    }
    return;
  }
  if (result) drawResult();
  selectPlace(area === "many" ? { ...state.place, index: undefined } : state.place);
  writeAddress();
  show(result || view === "net" ? view : "net");
}

// Shows one of many structures.
function viewOne(result, order) {
  state.actions += 1;
  state.result = { ...result, ...kindsOf(order), from: order, ...fingerprintsOf(order), shown: result.arrangements?.[0].number ?? 1, seconds: Infinity };
  drawResult();
  show("framework");
}

// Shows what was built from the parts of a crystal.
function showRebuilt(result) {
  kept.crystal = { result: { ...result, shown: result.arrangements?.[0].number }, view: "framework" };
  if (state.area !== "crystal") return;
  state.actions += 1;
  state.result = kept.crystal.result;
  drawResult();
  markOutdated();
  show("framework");
  revealIfNarrow("view");
}

async function addBlock(file) {
  checkSize(file);
  await useBlock(file.name, await file.text());
}

// What came out of one crystal is not to be taken for a part of the next one.
function forgetCrystal() {
  state.unit = null;
  delete kept.crystal;
  if (state.area !== "crystal") return;
  state.result = null;
  $("result").hidden = true;
}

// Opens a net with the units of a crystal on it.
async function openParts(topology, sheets, wanted, files) {
  openArea("one");
  for (const [name, text] of Object.entries(files)) {
    if (isNetFile(name)) state.netFiles.set(name, text);
    else state.uploads.set(name, { ...state.uploads.get(name), text });
  }
  storeFiles();
  openNet({ ...newSpec(topology), sheets }, wanted);
  await opening;
  $("net-form").scrollIntoView({ block: "nearest" });
}

// Goes on with one of many structures alone.
async function adopt() {
  const { result } = state;
  const { spec, wanted, uploads } = readOrder(result.from);
  for (const [name, text] of Object.entries(uploads)) {
    if (isNetFile(name)) state.netFiles.set(name, text);
    else state.uploads.set(name, { ...state.uploads.get(name), text });
  }
  storeFiles();
  // Whoever comes back to the many finds the same blocks ticked.
  const isSameNet = fingerprint(netOrder(spec)) === fingerprint(netOrder());
  if (isSameNet) wanted.extra = othersThan(wanted);
  openArea("one");
  openNet(spec, wanted);
  await opening;
  if (fingerprint(result.from) !== fingerprint(buildOrder())) return;
  state.result = result;
  state.titles.set(result.title, result.order);
  drawResult();
  markOutdated();
  updateCode();
  show("framework");
}

// ------------------------------------------------------------ Python code

let codeRequest = 0;

async function updateCode() {
  const number = ++codeRequest;
  if (state.area === "crystal" || !state.net) {
    const code = state.area === "crystal" ? await crystalCode().catch(() => "") : "";
    if (number !== codeRequest) return;
    $("code-panel").hidden = !code;
    $("code").textContent = code;
    return;
  }
  const endless = endlessFiles();
  const many = state.area === "many";
  const body = many ? { ...batchOrder(), endless }
    : { ...selection(), arrangement: state.arrangement, endless, taken: takenTitles() };
  const answer = await requestJson(many ? "/api/batches/code" : "/api/code", { body }).catch(() => null);
  if (number !== codeRequest) return;
  $("code-panel").hidden = !answer;
  $("code").textContent = answer?.code ?? "";
  if (!answer) return;
  const before = JSON.stringify(state.missing);
  state.missing = answer.missing ?? null;
  if (JSON.stringify(state.missing) === before) return;
  showMissing();
  if (state.missing?.problem) revealIfNarrow("build-bar");
}

// Shows what the server says of the slots that are out.
function showMissing() {
  drawChosen();
  drawDefects();
  drawTurn();
  markSlots();
  if (state.place.index !== undefined) redrawPicker();
}

async function copyCode() {
  try {
    await navigator.clipboard.writeText($("code").textContent);
    $("copy").textContent = "Copied";
  } catch {
    // Browsers allow this only on this computer or over HTTPS.
    getSelection().selectAllChildren($("code"));
    $("copy").textContent = "Selected: press Ctrl+C";
  }
  setTimeout(() => { $("copy").textContent = "Copy"; }, 2500);
}

// ------------------------------------------------------------------ start

// Shows as much of a section as there is room for, if the user opened it.
function revealSection(details) {
  if (details.open && details.contains(document.activeElement)) details.scrollIntoView({ block: "start" });
}

const within = (low, high, value) => Math.min(high, Math.max(low, value));

function setOption(name, value) {
  state.actions += 1;
  state.options[name] = value;
  selectionChanged();
}

function connectNetControls() {
  $("net-file").addEventListener("click", () => $("net-file-input").click());
  $("net-file-input").addEventListener("change", (event) => {
    const [file] = event.target.files;
    event.target.value = "";
    if (file) addNetFile(file);
  });
  $("update").addEventListener("click", updateNets);
  $("net-paste").addEventListener("click", () => {
    showTextForm($("net-text-form").hidden);
    if (!$("net-text-form").hidden) $("net-text").focus();
  });
  $("net-text-form").addEventListener("submit", (event) => {
    event.preventDefault();
    openText("pasted.cgd", $("net-text").value);
  });
  $("entry").addEventListener("change", () => openNet({ ...newSpec(opened.name), entry: Number($("entry").value) }));
  $("copies").addEventListener("change", () => openNet({ ...opened, copies: Number($("copies").value) }));
  $("sheets").addEventListener("change", () => {
    const sheets = within(1, 9, Math.round(Number($("sheets").value)) || 1);
    state.actions += 1;
    openNet({ ...newSpec("stack"), sheets }, (net) => ({ ...spreadSheets(net), ...keptOptions() }));
  });
  $("symmetry").addEventListener("toggle", () => {
    if ($("symmetry").open && state.net && !$("subgroups").childElementCount) listSubgroups();
  });
  for (const id of ["symmetry", "packing", "options"]) {
    $(id).addEventListener("toggle", () => revealSection($(id)));
  }
  $("undo-step").addEventListener("click", () => changeNet({ symmetry: state.spec.symmetry.slice(0, -1) }));
  $("net-slots").addEventListener("toggle", drawNetSlots);
  $("net-cif").addEventListener("click", saveNet);
  $("net-cgd").addEventListener("click", saveNetAsCgd);
}

// New sheets are like the first one until they are changed.
function spreadSheets(net) {
  const linker = Object.values(state.edges)[0];
  return {
    nodes: Object.fromEntries(net.node_types.map(({ type }) => [type, state.nodes[type] ?? state.nodes[0]])
      .filter(([, block]) => block)),
    edges: linker ? Object.fromEntries(net.edge_types.map(({ type }) => [type, linker])) : {},
  };
}

function connectBlockControls() {
  $("scope").addEventListener("change", () => {
    state.actions += 1;
    const slot = $("scope").value;
    selectPlace({ ...state.place, index: slot === "" ? undefined : Number(slot) });
  });
  $("turn-back").addEventListener("click", () => step(-1));
  $("turn-on").addEventListener("click", () => step(1));
  $("strand").addEventListener("change", () => {
    state.actions += 1;
    const { place } = state;
    chooseStrand(place, $("strand").value);
    nodeChanged(place);
    selectionChanged();
    selectPlace(place);
  });
  $("turn-free").addEventListener("click", () => setTurn(null));
  $("block-xyz").addEventListener("click", () => saveBlock("xyz"));
  $("block-cif").addEventListener("click", () => saveBlock("cif"));
  $("mirror-image").addEventListener("change", () => {
    chooseBlock(state.place, nameOf(state.block) + ($("mirror-image").checked ? MIRRORED : ""));
  });
}

function connectManyControls() {
  for (const button of document.querySelectorAll("#areas button")) {
    button.addEventListener("click", () => openArea(button.dataset.area));
  }
  $("tick-shown").addEventListener("click", () => tickShown(() => true));
  $("tick-good").addEventListener("click", () => tickShown(
    (name) => repeats(name) ? !isUneven(state.place, name) : fitOf(state.place, name) <= GOOD_FIT,
  ));
  $("tick-none").addEventListener("click", () => tick(state.place, allChosen(state.place).map(nameOf), false));
  $("adopt").addEventListener("click", adopt);
  connectBatch({
    changed: () => {
      drawAreas();
      if (state.net) drawBuildButton();
    },
    view: viewOne,
  });
}

// Takes a block from elsewhere into the list of own files.
async function useBlock(filename, text) {
  const facts = await requestJson("/api/building-blocks", {
    body: { ...(state.spec ? netOrder() : {}), filename, text },
  });
  state.uploads.set(filename, { ...facts, filename, text });
  storeFiles();
}

function connectWork() {
  $("work-save").addEventListener("click", saveWork);
  $("work-open").addEventListener("click", () => $("work-file").click());
  $("work-file").addEventListener("change", (event) => {
    const [file] = event.target.files;
    event.target.value = "";
    if (file) reportTo("work-message", () => openWork(file));
  });
}

function connectControls() {
  connectWork();
  connectManyControls();
  connectDefects({
    changed: () => {
      state.actions += 1;
      selectionChanged();
      if (state.place.index !== undefined) redrawPicker();
    },
    show: () => { if (state.view !== "net") show("net"); },
    addBlock,
    useCells: (cells) => changeNet({ cells, symmetry: [] }),
  });
  connectPacking({ change: changePacking, isComplete });
  $("color-copies").addEventListener("change", colorCopies);
  $("color-nets").addEventListener("change", colorNets);
  connectCrystal({
    isOpen: () => state.area === "crystal",
    showCrystal: () => { if (state.area === "crystal") show("crystal"); },
    markBonds: () => {
      if (state.view === "crystal") viewer?.markBonds(shownCrystal().marks);
      else show("crystal");
    },
    showUnit: (structure, caption) => {
      state.unit = { structure, caption };
      if (state.area === "crystal") show("unit");
    },
    codeChanged: () => { if (state.area === "crystal") updateCode(); },
    use: useBlock,
    blocks: () => [...[...state.uploads].map(([name, facts]) => ({ ...facts, name })), ...state.blocks.values()],
    filesOf,
    addBlock,
    showResult: showRebuilt,
    forget: forgetCrystal,
    openInOne: openParts,
  });
  $("net-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const name = $("net").value.trim();
    // Opening the same net again would discard the chosen blocks.
    if (name === opened?.name) return;
    state.actions += 1;
    openNet(newSpec(name));
  });
  // While Safari shows suggestions, the first Enter only closes them.
  $("net").addEventListener("keydown", ({ key, isComposing }) => {
    if (key !== "Enter" || isComposing) return;
    const wait = setTimeout(() => $("net-form").requestSubmit(), 150);
    $("net-form").addEventListener("submit", () => clearTimeout(wait), { once: true });
  });
  // Choosing a suggestion opens it without a further click.
  $("net").addEventListener("input", (event) => {
    if (event.inputType === "insertReplacementText" || !event.inputType) $("net-form").requestSubmit();
  });
  $("blocks-form").addEventListener("submit", (event) => {
    event.preventDefault();
    findNets();
  });
  $("wanted-files").addEventListener("click", () => $("wanted-files-input").click());
  $("wanted-files-input").addEventListener("change", (event) => {
    const files = [...event.target.files];
    event.target.value = "";
    addWanted(files);
  });
  $("filter").addEventListener("input", filterRows);
  $("upload").addEventListener("click", () => $("upload-file").click());
  $("upload-file").addEventListener("change", (event) => {
    const [file] = event.target.files;
    event.target.value = "";
    if (file) addFile(file);
  });
  $("cells").addEventListener("change", () => {
    const inputs = [...document.querySelectorAll("#cells input")];
    const cells = inputs.map((input) => within(1, 9, Math.round(Number(input.value)) || 1));
    changeNet({ cells, symmetry: [] });
  });
  $("mirror").addEventListener("change", () => {
    state.mirror = $("mirror").value;
    selectionChanged();
  });
  $("larger").addEventListener("click", async () => {
    changeNet({ cells: largerCell() });
    await opening;
    startBuild();
  });
  connectNetControls();
  connectBlockControls();
  $("optimize").addEventListener("change", () => setOption("optimize_orientation", $("optimize").checked));
  $("settle").addEventListener("change", () => setOption("settle", $("settle").checked));
  $("symmetrize").addEventListener("change", () => setOption("symmetrize", $("symmetrize").checked));
  $("accuracy").addEventListener("change", () => {
    setOption("accuracy", within(1, 12, Math.round(Number($("accuracy").value)) || OPTIONS.accuracy));
  });
  $("gap").addEventListener("change", () => setOption("gap", within(0.1, 100, Number($("gap").value) || OPTIONS.gap)));
  $("enlarge").addEventListener("change", () => {
    const text = $("enlarge").value;
    setOption("max_enlarged_atoms", text === "" ? OPTIONS.max_enlarged_atoms : within(0, 99999, Math.round(Number(text))));
  });
  $("numbers").addEventListener("toggle", () => { if (state.result) drawNumbers(); });
  for (const link of document.querySelectorAll("[data-net]")) {
    link.addEventListener("click", () => openByName(link.dataset.net));
  }
  $("build").addEventListener("click", startBuild);
  $("cancel").addEventListener("click", () => buildRequest.abort());
  $("copy").addEventListener("click", copyCode);
  for (const button of document.querySelectorAll("#tabs button")) {
    button.addEventListener("click", () => {
      state.actions += 1;
      show(button.dataset.view);
    });
  }
  window.addEventListener("popstate", () => {
    if (readAddress().spec) openFromAddress();
    else location.reload(); // back to the empty page
  });
}

function openFromAddress() {
  const { spec, wanted, area } = readAddress();
  openArea(area);
  if (spec) openNet(spec, wanted, { push: false });
}

async function start() {
  try {
    viewer = new Viewer($("viewer"), { tools: $("view-tools") });
    viewer.onPick = pick;
  } catch (error) {
    // Not where the captions of what is shown appear.
    const note = Object.assign(document.createElement("p"), { className: "view-note view-bad", textContent: error.message });
    $("view-tools").replaceChildren(note);
  }
  connectControls();
  drawAreas();
  state.netFiles = new Map(storedFiles("nets"));
  await reportTo("net-message", async () => {
    const [{ names }, { blocks, mirrors, elements = [], geometries = {}, warnings = [] }] = await Promise.all([
      requestJson("/api/topologies"), requestJson("/api/building-blocks"),
    ]);
    state.blocks = new Map(blocks.map((block) => [block.name, block]));
    state.canMirror = Boolean(mirrors);
    state.elements = elements;
    state.geometries = new Map(Object.entries(geometries));
    $("element").replaceChildren(...elements.map((element) => makeOption(element, element, element === "Fe")));
    // Such as files in a directory of the user that hold no block.
    $("blocks-note").textContent = warnings.slice(0, 5).join(" ") + (warnings.length > 5 ? ` And ${warnings.length - 5} more.` : "");
    if (!readAddress().spec) drawExamples();
    drawCrystals(factsOf);
    addNetNames(names);
    openFromAddress();
    resumeBatch();
    // May download data, so nothing waits for it.
    try {
      const answer = await requestJson("/api/rcsr-topologies");
      noteWarnings(answer);
      addNetNames(answer.names);
    } catch {
      netNote = "The list of further nets from RCSR could not be loaded.";
      showNetCount();
    }
  });
}

start();
