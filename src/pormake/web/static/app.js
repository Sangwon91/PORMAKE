// The page. State lives in one object and in the address; everything that
// needs chemistry is asked of the server.
//
// Text from the server or from files is only ever set as textContent.

import { Viewer, typeColor } from "./viewer.js";

const GOOD_FIT = 0.3;
const MAX_UPLOAD_BYTES = 256 * 1024;

const state = {
  net: null, // description of the open net
  blocks: new Map(), // name -> facts about a bundled building block, rod or sheet
  uploads: new Map(), // file name -> facts, atoms and text of an own block
  nodes: {}, // node type -> block
  edges: {}, // edge type -> block
  cells: [1, 1, 1],
  mirror: "auto", // whether rods and sheets may be mirrored
  arrangement: 1, // which way to join the chosen rods or sheets
  slot: null, // the node or edge type being filled: {kind, type, connections}
  fits: new Map(), // node type -> Map of block -> RMSD
  block: null, // block shown in the 3D view
  result: null,
  view: "net",
  actions: 0, // counts what the user did, see build()
};

const $ = (id) => document.getElementById(id);
let viewer = null;
let netRequest = new AbortController();
let fitRequest = new AbortController(); // ends with the slot it is for
let blockRequest = new AbortController();
let buildRequest = null;

// ---------------------------------------------------------------- helpers

function make(tag, properties = {}, ...children) {
  const element = Object.assign(document.createElement(tag), properties);
  element.append(...children);
  return element;
}

async function request(path, { body, signal } = {}) {
  let response;
  try {
    // The server refuses requests without our mark, see _check_origin().
    const headers = { "X-Pormake": "1" };
    response = await fetch(path, body === undefined ? { headers, signal } : {
      method: "POST",
      headers: { ...headers, "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("PORMAKE does not answer. Is it still running in the terminal?");
  }
  if (!response.ok) {
    const answer = await response.json().catch(() => ({}));
    throw new Error(answer.error ?? `The server answered ${response.status}.`);
  }
  return response;
}

const requestJson = async (path, options) => (await request(path, options)).json();

// Yields the JSON lines of an answer as they arrive.
async function* readLines(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read().catch((error) => {
      if (error.name === "AbortError") throw error;
      throw new Error("The connection to PORMAKE was lost.");
    });
    rest += value ?? "";
    const lines = rest.split("\n");
    rest = done ? "" : lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
    if (done) return;
  }
}

// Runs a task and shows what goes wrong in the given element.
async function reportTo(id, task) {
  $(id).textContent = "";
  try {
    return await task();
  } catch (error) {
    if (error.name !== "AbortError") $(id).textContent = error.message;
    return undefined;
  }
}

const isFile = (reference) => reference.endsWith(".xyz");
const factsOf = (reference) => (isFile(reference) ? state.uploads : state.blocks).get(reference);
const chosen = (slot) => (slot.kind === "node" ? state.nodes : state.edges)[slot.type];
// Rods and sheets repeat by themselves, ordinary building blocks do not.
const kindOf = (reference) => factsOf(reference)?.kind;
const repeats = (reference) => ["rod", "sheet"].includes(kindOf(reference));
// The kind on the nodes now: "rod", "sheet" or undefined. They never mix.
const repeatingKind = () => Object.values(state.nodes).filter(repeats).map(kindOf)[0];
const isSameSlot = (a, b) => a?.kind === b?.kind && a?.type === b?.type;
const slotName = (slot) => `${slot.kind} type ${slot.type}`;
const plural = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;
const periodsOf = ({ periods }) => `${periods.map((length) => length.toFixed(2)).join(" × ")} Å`;
const capitalize = (text) => text[0].toUpperCase() + text.slice(1);

// In the narrow layout the next step may be below the fold.
function revealIfNarrow(id) {
  if (window.matchMedia("(max-width: 1023px)").matches) $(id).scrollIntoView();
}

function slots() {
  if (!state.net) return [];
  return [
    ...state.net.node_types.map((t) => ({ kind: "node", ...t, type: String(t.type) })),
    ...state.net.edge_types.map((t) => ({ kind: "edge", ...t, connections: 2 })),
  ];
}

// The kind of block that repeats where a net does not, by its periodicity.
const REPEATING = { 1: "sheet", 2: "rod" };
const HOME = { rod: "a layer net, such as hcb or sql", sheet: "the net stack" };

// How many connection points the blocks at both ends of an edge have for each
// neighbor, as far as they are chosen.
function sharesAt(edge) {
  return slots().filter((s) => s.kind === "node" && edge.type.split("-").includes(s.type) && chosen(s))
    .map((s) => factsOf(chosen(s)).connection_points / s.connections);
}

// Says why a block cannot go somewhere; an empty text if it can.
function misfit(slot, reference) {
  const { kind, connection_points: n } = factsOf(reference);
  const points = plural(n, "connection point");
  if (repeats(reference)) {
    if (kind !== REPEATING[state.net.periodicity]) return `${reference} is a ${kind}, which needs ${HOME[kind]}`;
    if (slot.kind === "edge") return `${reference} is a ${kind}, which goes on nodes and not on edges`;
    if (n >= slot.connections) return "";
    return `${reference} has ${points} per period, too few for the ${slot.connections} neighbors of ${slotName(slot)}`;
  }
  if (slot.kind === "edge" && repeatingKind()) {
    // Half of the points go to each side, and every point needs a partner.
    const size = n / 2;
    const serves = (share) => (Number.isInteger(share) ? share % size === 0 : size < share);
    if (Number.isInteger(size) && sharesAt(slot).every(serves)) return "";
    return `${reference} has ${points}, which do not match those of the ${repeatingKind()}s in pairs`;
  }
  return n === slot.connections ? "" : `${reference} has ${points}, but ${slotName(slot)} needs ${slot.connections}`;
}

const suits = (slot, reference) => Boolean(factsOf(reference)) && !misfit(slot, reference);

// Bundled linkers for rods and sheets would only repeat what the others offer.
const isOffered = (slot, reference) => suits(slot, reference)
  && (kindOf(reference) !== "linker" || (slot.kind === "edge" && (repeatingKind() || chosen(slot) === reference)));

const fitOf = (slot, reference) => (isFile(reference)
  ? state.uploads.get(reference)?.fits[slot.type]
  : state.fits.get(slot.type)?.get(reference));

// ----------------------------------------------- address and stored files

function selection() {
  const cells = state.cells.join("x");
  return {
    topology: state.net.name, nodes: state.nodes, edges: state.edges, supercell: cells, mirror: state.mirror,
  };
}

function writeAddress({ push = false } = {}) {
  const query = new URLSearchParams({ net: state.net.name });
  for (const [type, block] of Object.entries(state.nodes)) query.set(`node.${type}`, block);
  for (const [type, block] of Object.entries(state.edges)) query.set(`edge.${type}`, block);
  if (state.cells.some((n) => n !== 1)) query.set("cells", state.cells.join("x"));
  if (state.mirror !== "auto") query.set("mirror", state.mirror);
  if (state.arrangement !== 1) query.set("arrangement", state.arrangement);
  const address = `?${query}`;
  if (address === location.search) return;
  history[push ? "pushState" : "replaceState"](null, "", address);
}

function readAddress() {
  const query = new URLSearchParams(location.search);
  const wanted = { net: query.get("net"), nodes: {}, edges: {} };
  for (const [key, block] of query) {
    if (key.startsWith("node.")) wanted.nodes[key.slice(5)] = block;
    if (key.startsWith("edge.")) wanted.edges[key.slice(5)] = block;
  }
  if (/^[1-9]x[1-9]x[1-9]$/.test(query.get("cells") ?? "")) {
    wanted.cells = query.get("cells").split("x").map(Number);
  }
  if (["allow", "forbid"].includes(query.get("mirror"))) wanted.mirror = query.get("mirror");
  if (/^[1-9][0-9]?$/.test(query.get("arrangement") ?? "")) wanted.arrangement = Number(query.get("arrangement"));
  return wanted;
}

// Own blocks stay in this browser tab, so that reloading the page keeps them.
function storeUploads() {
  const files = [...state.uploads].map(([name, { text }]) => [name, text]);
  try {
    sessionStorage.setItem("uploads", JSON.stringify(files));
  } catch {
    // Without storage they last until the page is reloaded.
  }
}

function storedUploads() {
  try {
    return JSON.parse(sessionStorage.getItem("uploads")) ?? [];
  } catch {
    return [];
  }
}

// -------------------------------------------------------------------- net

let openedName = null; // the net that is open or being opened
let isOpening = false;
let opening = Promise.resolve(); // settles when the last net is open or refused

function openNet(...args) {
  opening = replaceNet(...args);
}

async function replaceNet(name, wanted = {}, { push = true } = {}) {
  openedName = name;
  isOpening = true;
  netRequest.abort();
  netRequest = new AbortController();
  const { signal } = netRequest;
  $("net").value = name;
  showNetCount();
  await reportTo("net-message", async () => {
    try {
      const net = await requestJson(`/api/topologies/${encodeURIComponent(name)}`, { signal });
      noteWarnings(net);
      const files = [...new Map([...storedUploads(), ...[...state.uploads].map(([n, f]) => [n, f.text])])];
      const uploads = await Promise.all(files.map(([filename, text]) => checkFile(filename, text, name, signal)));
      signal.throwIfAborted();
      state.uploads = new Map(uploads.filter(Boolean).map((file) => [file.filename, file]));
      const removed = applyNet(net, wanted);
      writeAddress({ push });
      refresh();
      if (removed.length) {
        throw new Error(`Not used, because this net or this tab has no place for it: ${removed.join(", ")}.`);
      }
    } catch (error) {
      if (!signal.aborted) openedName = state.net?.name;
      throw error;
    } finally {
      if (!signal.aborted) {
        isOpening = false;
        showNetCount();
      }
    }
  });
}

const checkFile = (filename, text, topology, signal) => requestJson("/api/building-blocks", {
  body: { filename, text, topology }, signal,
}).then((facts) => ({ ...facts, filename, text }), (error) => {
  if (error.name === "AbortError") throw error;
  return null;
});

// Takes over a net and the blocks that fit it. Returns what does not.
function applyNet(net, wanted) {
  blockRequest.abort();
  Object.assign(state, { net, nodes: {}, edges: {}, fits: new Map(), block: null, slot: null });
  const removed = [];
  for (const kind of ["node", "edge"]) {
    for (const [type, block] of Object.entries(wanted[`${kind}s`] ?? {})) {
      const slot = slots().find((s) => s.kind === kind && s.type === type);
      const isMixed = kind === "node" && Object.values(state.nodes).some((other) => repeats(other) !== repeats(block));
      if (slot && suits(slot, block) && !isMixed) {
        state[`${kind}s`][type] = block;
      } else {
        removed.push(`${block} (${kind} type ${type})`);
      }
    }
  }
  state.cells = keepUsefulCells(wanted.cells ?? [1, 1, 1]);
  state.mirror = (repeatingKind() && wanted.mirror) || "auto";
  state.arrangement = (repeatingKind() && wanted.arrangement) || 1;
  clearStatus();
  $("slots-note").textContent = "";
  drawSlots();
  selectSlot(slots()[0]);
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
    text = netNames.has(openedName) ? "Opening the net…"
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

// ------------------------------------------------------- node, edge types

const PERIODICITY = { 1: "chain", 2: "layer", 3: "net" };

function drawSlots() {
  const { net } = state;
  $("net-details").hidden = false;
  $("net-facts").textContent = `${net.name}: ${PERIODICITY[net.periodicity]} in ${net.spacegroup}, `
    + `${plural(net.n_nodes, "node")} and ${plural(net.n_edges, "edge")} per cell`;
  for (const kind of ["node", "edge"]) {
    $(`${kind}-types`).replaceChildren(...slots().filter((s) => s.kind === kind).map((slot) => {
      const swatch = make("span", { className: "swatch", ariaHidden: "true" });
      if (kind === "node") swatch.style.background = typeColor(Number(slot.type));
      else swatch.style.visibility = "hidden";
      const detail = kind === "node"
        ? `${plural(slot.connections, "connection")}, ${slot.count} per cell`
        : `${slot.count} per cell`;
      const button = make(
        "button",
        { type: "button", id: `slot-${kind}-${slot.type}` },
        swatch,
        make("span", { textContent: `${capitalize(kind)} ${slot.type}` }),
        make("span", { className: "choice" }),
        make("span", { className: "detail", textContent: detail }),
        make("span", { className: "fit measure" }),
      );
      button.addEventListener("click", () => {
        state.actions += 1;
        selectSlot(slot);
        const block = chosen(slot);
        if (block) showBlock(block);
        revealIfNarrow("picker");
      });
      return make("li", {}, button);
    }));
  }
}

function setFit(element, rmsd, unit = "") {
  const known = rmsd !== undefined;
  const poor = known && (rmsd === null || rmsd > GOOD_FIT);
  element.classList.toggle("poor", poor);
  element.textContent = known ? `${poor ? "poor " : ""}${unit}${rmsd === null ? "?" : rmsd.toFixed(3)}` : "";
}

// Forgets the outcome of a build that no longer matches the selection.
function clearStatus() {
  if (!$("build").disabled) $("build-status").textContent = "";
  $("build-message").textContent = "";
}

// Updates everything that depends on the chosen blocks.
function refresh() {
  for (const slot of slots()) {
    const button = $(`slot-${slot.kind}-${slot.type}`);
    const block = chosen(slot);
    const choice = button.querySelector(".choice");
    choice.textContent = block ?? (slot.kind === "node" ? "choose" : "no linker");
    choice.classList.toggle("missing", !block);
    button.ariaPressed = String(isSameSlot(slot, state.slot));
    const fit = button.querySelector(".fit");
    if (slot.kind === "node" && !(block && repeats(block))) {
      setFit(fit, block && fitOf(slot, block), "RMSD ");
    } else {
      fit.classList.remove("poor");
      fit.textContent = block ? measureOf(slot, block) + (factsOf(block).length ? " Å" : "") : "";
    }
  }
  drawOptions();
  noteMixing();
  markOutdated();
  updateCode();
}

// Rods and sheets come already repeated along their own directions.
const isUsefulCell = (axis) => ({ rod: axis !== 2, sheet: axis === 2 }[repeatingKind()] ?? true);
const keepUsefulCells = (cells) => cells.map((n, axis) => (isUsefulCell(axis) ? n : 1));

function drawOptions() {
  const kind = repeatingKind();
  document.querySelectorAll("#cells input").forEach((input, axis) => {
    input.value = state.cells[axis];
    input.disabled = !isUsefulCell(axis);
  });
  $("cells-hint").textContent = {
    rod: "Rods repeat along c by themselves. More cells along a and b allow neighbors to differ.",
    sheet: "Sheets repeat along a and b by themselves. More cells along c allow neighbors to differ.",
  }[kind] ?? "";
  $("mirror-choice").hidden = !kind;
  $("mirror-label").textContent = `Mirror images of the ${kind}s`;
  $("mirror").value = state.mirror;
}

// To be called after every change of what is to be built.
function selectionChanged() {
  state.cells = keepUsefulCells(state.cells);
  if (!repeatingKind()) state.mirror = "auto";
  state.arrangement = 1;
  clearStatus();
  refresh();
  writeAddress();
}

function selectSlot(slot) {
  // Its answers belong to the list that is replaced here, as do its errors.
  fitRequest.abort();
  $("upload-message").textContent = "";
  if (!isSameSlot(slot, state.slot)) $("filter").value = "";
  state.slot = slot;
  drawPicker();
  refresh();
  if (slot.kind === "node") compareBlocks(slot);
}

// -------------------------------------------------------- building blocks

const rowOf = new Map(); // block -> its row in the list
let headings = []; // of rods, sheets or their linkers, and of ordinary blocks

const groupOf = (reference) => (kindOf(reference) ? 0 : 1);

function drawPicker() {
  const { slot } = state;
  const isNode = slot.kind === "node";
  $("picker-body").hidden = false;
  $("picker-title").textContent = `Building blocks for ${slotName(slot)}`;
  rowOf.clear();
  for (const [name, facts] of [...state.uploads, ...state.blocks]) {
    if (isOffered(slot, name)) rowOf.set(name, makeRow(name, facts, slot));
  }
  const measure = isNode ? "RMSD of fit" : "Length (Å)";
  const special = [...rowOf.keys()].map(kindOf).find(Boolean);
  headings = special ? [
    isNode ? makeHeading(`${capitalize(special)}s`, "points per period")
      : makeHeading("For rods and sheets", measure),
    makeHeading("Ordinary building blocks", measure),
  ] : [];
  $("measure").textContent = special ? "" : measure;
  const rows = [...headings, ...rowOf.values()];
  if (!isNode) rows.unshift(makeRow("", null, slot));
  $("blocks").replaceChildren(...rows);
  sortRows();
  filterRows();
  describePicker(isNode ? "" : describeLinkers());
  $("blocks").querySelector(":checked")?.closest("label").scrollIntoView({ block: "nearest" });
}

function describeLinkers() {
  const kind = repeatingKind();
  if (!kind) return "A linker is optional. Without one, the nodes are joined directly.";
  return `A linker has half of its connection points on each side. Without one, the ${kind}s are joined directly.`;
}

function makeHeading(text, measure) {
  return make("div", { className: "group" },
    make("h3", {}, text, make("span", { textContent: measure })), make("p", { className: "hint" }));
}

// Says before the choice what it does to the other nodes.
function noteMixing() {
  if (!headings.length || state.slot.kind !== "node") return;
  const others = slots().filter((s) => s.kind === "node" && !isSameSlot(s, state.slot));
  const kind = REPEATING[state.net.periodicity];
  const notes = [true, false].map((repeating) => {
    const removed = others.map(chosen).filter((block) => block && repeats(block) !== repeating);
    if (removed.length) {
      return `Choosing one removes ${removed.join(", ")} from the other nodes, as ${kind}s and ordinary blocks cannot `
        + "be mixed.";
    }
    return repeating && others.length ? `All nodes have to be ${kind}s then.` : "";
  });
  headings.forEach((heading, i) => { heading.querySelector("p").textContent = notes[i]; });
}

function describePicker(text) {
  $("picker-hint").textContent = text;
}

// Lets a long formula break between elements, not inside "O13".
const breakable = (formula) => formula.split(/(?=[A-Z])/).flatMap((part) => [make("wbr"), part]);

function makeRow(name, facts, slot) {
  const radio = make("input", { type: "radio", name: "block", value: name });
  radio.checked = (chosen(slot) ?? "") === name && (name !== "" || slot.kind === "edge");
  radio.addEventListener("change", () => chooseBlock(slot, name));
  if (!facts) return make("label", {}, radio, make("span", { className: "none", textContent: "No linker" }));
  const measure = make("span", { className: "measure" });
  if (slot.kind === "edge") {
    measure.textContent = measureOf(slot, name);
  } else if (repeats(name)) {
    measure.textContent = (sharesEqually(slot, name) ? "" : "uneven, ") + measureOf(slot, name);
    measure.classList.toggle("poor", !sharesEqually(slot, name));
  } else {
    setFit(measure, fitOf(slot, name));
  }
  return make(
    "label",
    {},
    radio,
    make("span", { className: "name", textContent: name }),
    make("span", { className: "formula" }, ...breakable(facts.formula)),
    measure,
  );
}

const sharesEqually = (slot, reference) => factsOf(reference).connection_points % slot.connections === 0;

// What to go by when choosing, apart from the fit of an ordinary block.
function measureOf(slot, reference) {
  const facts = factsOf(reference);
  if (repeats(reference)) return `${facts.connection_points} per ${periodsOf(facts)}`;
  return facts.length ? facts.length.toFixed(1) : `${facts.connection_points} points`;
}

function sortRows() {
  const { slot } = state;
  const measure = (name) => {
    if (slot.kind === "edge") return factsOf(name).length ?? 1000 + factsOf(name).connection_points;
    if (repeats(name)) return sharesEqually(slot, name) ? 0 : 1;
    return fitOf(slot, name) ?? Infinity;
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
  const shown = [0, 0];
  for (const [name, row] of rowOf) {
    // Case matters in formulas only: Co is not CO.
    const visible = name.toLowerCase().includes(text.toLowerCase()) || factsOf(name).formula.includes(text);
    row.hidden = !visible;
    shown[groupOf(name)] += visible;
  }
  headings.forEach((heading, group) => { heading.hidden = !shown[group]; });
  $("no-blocks").hidden = shown[0] + shown[1] > 0;
}

async function compareBlocks(slot) {
  fitRequest = new AbortController();
  const { signal } = fitRequest;
  if (!state.fits.has(slot.type)) state.fits.set(slot.type, new Map());
  const fits = state.fits.get(slot.type);
  const bundled = [...rowOf.keys()].filter((name) => !isFile(name));
  const total = bundled.filter((name) => !repeats(name)).length;
  const finish = () => {
    sortRows();
    const others = bundled.length - total;
    describePicker((others ? `${plural(others, REPEATING[state.net.periodicity])}, and ` : "")
      + `${plural(total, "block")} with ${plural(slot.connections, "connection point")}, `
      + `best fit first. An RMSD below ${GOOD_FIT} is usually good.`);
  };
  if (fits.size === total) {
    finish();
    return;
  }
  await reportTo("upload-message", async () => {
    describePicker("Comparing the shapes…");
    const net = encodeURIComponent(state.net.name);
    try {
      const response = await request(`/api/topologies/${net}/fits/${slot.type}`, { signal });
      for await (const { name, rmsd } of readLines(response)) {
        signal.throwIfAborted();
        fits.set(name, rmsd);
        setFit(rowOf.get(name).querySelector(".measure"), rmsd);
        describePicker(`Comparing the shapes… ${fits.size} of ${total}`);
      }
      // An answer that is cut off ends like a complete one.
      if (fits.size < total) throw new Error("The comparison stopped early.");
    } catch (error) {
      if (!signal.aborted) {
        sortRows();
        describePicker(`Only ${fits.size} of ${total} blocks were compared. `
          + `Choose ${slotName(slot)} again to go on.`);
      }
      throw error;
    }
    finish();
    refresh();
  });
}

function chooseBlock(slot, name) {
  state.actions += 1;
  const group = slot.kind === "node" ? state.nodes : state.edges;
  if (name) group[slot.type] = name;
  else delete group[slot.type];
  $("slots-note").textContent = slot.kind === "node" ? removeMisfits(slot, name) : "";
  selectionChanged();
  if (name) showBlock(name);
}

// Takes away what cannot stay after a block was put on a node. Returns a
// sentence for each.
function removeMisfits(slot, name) {
  const notes = [];
  for (const [type, other] of Object.entries(state.nodes)) {
    if (type !== slot.type && repeats(other) !== repeats(name)) {
      delete state.nodes[type];
      const kind = kindOf(repeats(name) ? name : other);
      notes.push(`${other} was removed from node type ${type}, as ${kind}s and ordinary blocks cannot be mixed.`);
    }
  }
  for (const edge of slots()) {
    const linker = edge.kind === "edge" && chosen(edge);
    if (linker && !suits(edge, linker)) {
      delete state.edges[edge.type];
      notes.push(`${linker} was removed from edge type ${edge.type}, as its connection points do not match those of `
        + "the nodes.");
    }
  }
  return notes.join(" ");
}

let lastUpload = Promise.resolve();

// One file after the other, so that the last one chosen counts.
function addFile(file) {
  const { net, slot } = state;
  lastUpload = lastUpload.then(() => reportTo("upload-message", () => checkAndAdd(file, net, slot)));
}

async function checkAndAdd(file, net, slot) {
  if (file.size > MAX_UPLOAD_BYTES) throw new Error(`${file.name} is larger than ${MAX_UPLOAD_BYTES / 1024} KB.`);
  const text = await file.text();
  let facts;
  let current;
  do { // again if another net was opened, as the block is compared with it
    current = opening;
    await current;
    facts = await requestJson("/api/building-blocks", {
      body: { filename: file.name, text, topology: state.net.name },
    });
  } while (opening !== current);
  state.uploads.set(file.name, { ...facts, filename: file.name, text });
  storeUploads();

  if (net !== state.net || !isSameSlot(slot, state.slot)) {
    selectSlot(state.slot);
    const points = plural(facts.connection_points, "connection point");
    throw new Error(`${file.name} has ${points} and is listed for the types it fits.`);
  }
  $("filter").value = "";
  const problem = misfit(slot, file.name);
  if (problem) showBlock(file.name);
  else chooseBlock(slot, file.name);
  selectSlot(slot);
  if (problem) throw new Error(`${problem}. It is listed for the types it fits.`);
}

// ---------------------------------------------------------------- 3D view

async function showBlock(name) {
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
  // Together, so that no view shows the atoms of one under the name of another.
  Object.assign(state, { block: name, structure });
  // Do not take the view away from someone who went on to something else.
  if (state.actions === actions || state.view === "block") show("block");
  else drawTabs();
}

function drawTabs() {
  const available = { net: state.net, block: state.block, framework: state.result };
  for (const button of document.querySelectorAll("#tabs button")) {
    button.disabled = !available[button.dataset.view];
    button.ariaPressed = String(button.dataset.view === state.view);
  }
}

function show(view) {
  state.view = view;
  drawTabs();
  if (view === "net") {
    $("caption").textContent = `Net ${state.net.name}. The colors are those of the node types.`;
    viewer?.showNet(withSlots(state.net));
  } else if (view === "block") {
    $("caption").textContent = describeShownBlock();
    viewer?.showBlock(state.structure);
  } else {
    const { title, cif } = shownStructure();
    const { kind, owners } = state.result;
    const cells = viewer?.showStructure({ cif, kind, owners }) ?? [1, 1, 1];
    const along = kind === "rod" ? " Seen along the rods." : "";
    const several = cells.some((n) => n > 1) ? ` ${cells.join(" × ")} cells are drawn.` : "";
    $("caption").textContent = `${title}.${along}${several} `
      + "Building blocks on the faces of the cell are drawn whole.";
  }
}

// The server does not number the nodes and edges yet.
function withSlots(net) {
  if (net.nodes) return net;
  const nodes = new Map();
  const edges = net.edges.map((ends, i) => ({
    slot: -1 - i,
    ends: ends.map(([type, ...position]) => {
      const key = position.map((v) => v.toFixed(2)).join();
      if (!nodes.has(key)) nodes.set(key, { slot: nodes.size, type, position });
      return { slot: nodes.get(key).slot, position };
    }),
  }));
  return { ...net, nodes: [...nodes.values()], edges };
}

function describeShownBlock() {
  const facts = factsOf(state.block);
  const { formula, connection_points: n } = facts;
  if (!repeats(state.block)) return `${state.block}, ${formula}. Pink: the ${n} connection points.`;
  const copies = Array(facts.periods.length).fill(state.structure.repeats).join(" × ");
  return `${state.block}, ${formula} per ${periodsOf(facts)}. A ${facts.kind} that goes on along the dashed bonds; `
    + `${copies} periods are drawn. Pink: the ${n} connection points of each.`;
}

// ------------------------------------------------------------------ build

// Everything a build depends on.
function buildOrder() {
  const used = new Set([...Object.values(state.nodes), ...Object.values(state.edges)].filter(isFile));
  return { ...selection(), uploads: Object.fromEntries([...used].map((name) => [name, state.uploads.get(name).text])) };
}

// Text that is equal for equal orders, in whichever sequence they were chosen.
const fingerprint = ({ topology, supercell, mirror, ...groups }) => JSON.stringify(
  [topology, supercell, mirror, ...Object.values(groups).map((group) => Object.entries(group).sort())],
);

async function build() {
  const missing = slots().find((slot) => slot.kind === "node" && !chosen(slot));
  if (missing) {
    selectSlot(missing);
    $("build-message").textContent = `Choose a building block for ${slotName(missing)} first.`;
    return;
  }
  const order = buildOrder();
  const started = performance.now();
  const seconds = () => Math.round((performance.now() - started) / 1000);
  const { actions } = state;
  const kind = repeatingKind();

  buildRequest = new AbortController();
  $("build").disabled = true;
  $("larger").disabled = true;
  $("cancel").hidden = false;
  $("build-status").textContent = "Building… You can go on browsing.";
  // Silent for screen readers, which would read out every second.
  const clock = make("span", { ariaHidden: "true" });
  $("build-status").append(" ", clock);
  const timer = setInterval(() => { clock.textContent = `${seconds()} s`; }, 1000);
  let status = "";
  await reportTo("build-message", async () => {
    const response = await request("/api/builds", {
      body: order, signal: buildRequest.signal,
    });
    let result;
    for await (const line of readLines(response)) result = line;
    if (!result) throw new Error("The build stopped without a result. The terminal may say why.");
    if (result.error) {
      const earlier = fingerprint(order) === fingerprint(buildOrder()) ? ""
        : `Your earlier selection for the net ${order.topology}: `;
      throw new Error(earlier + result.error);
    }
    state.result = { ...result, kind, order: fingerprint(order), shown: 1 };
    // The address may ask for another than the best arrangement.
    if (isCurrent()) state.result.shown = Math.min(state.arrangement, result.arrangements?.length ?? 1);
    drawResult();
    markOutdated();
    writeAddress();
    updateCode();
    status = `${result.title} is ready.`;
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
  $("build").disabled = false;
  $("larger").disabled = false;
  $("cancel").hidden = true;
}

// Rods and sheets come in several arrangements, everything else in one.
const shownStructure = () => state.result.arrangements?.[state.result.shown - 1] ?? state.result;
const percent = (fraction) => `${(100 * fraction).toFixed(0)}%`;

function drawResult() {
  const { result } = state;
  $("result").hidden = false;
  $("result-title").textContent = `Built: ${result.title}`;
  drawArrangements();
  drawShown();
}

function drawArrangements() {
  const { arrangements = [], n_arrangements: n, may_have_more: mayHaveMore, shown } = state.result;
  $("arrangements").hidden = arrangements.length < 2 && !(n > 1);
  $("arrangements-hint").textContent = `The ${state.result.kind}s fit together in ${n} ways, best first.`
    + (mayHaveMore ? " There may be more." : "")
    + (n > arrangements.length ? ` Only the best ${arrangements.length} are shown, as the structures are large.` : "")
    + " Contact: the closest atoms that are not bonded, relative to their van der Waals distance.";
  $("arrangement-rows").replaceChildren(...arrangements.map((each, i) => {
    const radio = make("input", { type: "radio", name: "arrangement", value: i + 1, checked: i + 1 === shown });
    radio.addEventListener("change", () => chooseArrangement(i + 1));
    const cell = each.cell.map((x, k) => x.toFixed(k < 3 ? 2 : 1));
    const contact = make("td", { textContent: percent(each.min_contact) + (each.overlaps ? ", overlap" : "") });
    contact.classList.toggle("poor", each.overlaps);
    const row = make(
      "tr",
      {},
      make("td", {}, make("label", {}, radio, String(i + 1))),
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
    Atoms: `${result.n_atoms.toLocaleString("en")} (${result.formula})`,
    Cell: `a ${a.toFixed(2)}, b ${b.toFixed(2)}, c ${c.toFixed(2)} Å; `
      + `α ${alpha.toFixed(1)}, β ${beta.toFixed(1)}, γ ${gamma.toFixed(1)}°`,
    ...(shown === result ? {
      "RMSD of nodes": `${result.mean_rmsd.toFixed(3)} mean, ${result.max_rmsd.toFixed(3)} worst`,
      "Bonds between blocks": `at most ${result.max_joint_length.toFixed(2)} Å`,
    } : {
      "Largest gap, bend": `${shown.max_gap.toFixed(2)} Å, ${shown.max_bend.toFixed(1)}°`,
      "Closest contact": `${percent(shown.min_contact)} of the van der Waals distance`,
      "Mirror images": shown.mirrored.length ? `of ${shown.mirrored.join(", ")}` : "none",
    }),
  };
  $("facts").replaceChildren(...Object.entries(facts).flatMap(([name, value]) => [
    make("dt", { textContent: name }), make("dd", { textContent: value }),
  ]));
  URL.revokeObjectURL($("download").href);
  $("download").href = URL.createObjectURL(new Blob([shown.cif], { type: "chemical/x-cif" }));
  $("download").download = `${shown.title}.cif`;
}

const isCurrent = () => state.result?.order === fingerprint(buildOrder());

// The result stays when the user goes on, but nobody should take it for the
// current selection, whose Python code is shown below it.
function markOutdated() {
  const current = isCurrent();
  $("outdated").hidden = !state.result || current;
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

// ------------------------------------------------------------ Python code

let codeRequest = 0;

async function updateCode() {
  const number = ++codeRequest;
  const body = { ...selection(), arrangement: state.arrangement, periodic: Boolean(repeatingKind()) };
  const answer = await requestJson("/api/code", { body }).catch(() => null);
  if (number !== codeRequest) return;
  $("code-panel").hidden = !answer;
  $("code").textContent = answer?.code ?? "";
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

function connectControls() {
  $("net-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const name = $("net").value.trim();
    // Opening the same net again would discard the chosen blocks.
    if (name === openedName) return;
    state.actions += 1;
    openNet(name);
  });
  // Choosing a suggestion opens it without a further click.
  $("net").addEventListener("input", (event) => {
    if (event.inputType === "insertReplacementText" || !event.inputType) $("net-form").requestSubmit();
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
    state.cells = inputs.map((input) => Math.min(9, Math.max(1, Math.round(Number(input.value)) || 1)));
    selectionChanged();
  });
  $("mirror").addEventListener("change", () => {
    state.mirror = $("mirror").value;
    selectionChanged();
  });
  $("larger").addEventListener("click", () => {
    state.cells = largerCell();
    selectionChanged();
    build();
  });
  for (const link of document.querySelectorAll("[data-net]")) {
    link.addEventListener("click", () => {
      $("net").value = link.dataset.net;
      $("net-form").requestSubmit();
    });
  }
  $("build").addEventListener("click", build);
  $("cancel").addEventListener("click", () => buildRequest.abort());
  $("copy").addEventListener("click", copyCode);
  for (const button of document.querySelectorAll("#tabs button")) {
    button.addEventListener("click", () => {
      state.actions += 1;
      show(button.dataset.view);
    });
  }
  window.addEventListener("popstate", () => {
    if (readAddress().net) openFromAddress();
    else location.reload(); // back to the empty page
  });
}

function openFromAddress() {
  const wanted = readAddress();
  if (wanted.net) openNet(wanted.net, wanted, { push: false });
}

async function start() {
  try {
    viewer = new Viewer($("viewer"), { tools: $("view-tools") });
  } catch (error) {
    $("caption").textContent = error.message;
  }
  connectControls();
  await reportTo("net-message", async () => {
    const [{ names }, { blocks }] = await Promise.all([
      requestJson("/api/topologies"), requestJson("/api/building-blocks"),
    ]);
    state.blocks = new Map(blocks.map((block) => [block.name, block]));
    addNetNames(names);
    openFromAddress();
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
