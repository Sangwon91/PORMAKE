// The page. State lives in one object and in the address; everything that
// needs chemistry is asked of the server.
//
// Text from the server or from files is only ever set as textContent.

import { Viewer, typeColor } from "./viewer.js";

const GOOD_FIT = 0.3;
const MAX_UPLOAD_BYTES = 256 * 1024;

const state = {
  net: null, // description of the open net
  blocks: new Map(), // name -> facts about a bundled building block
  uploads: new Map(), // file name -> facts, atoms and text of an own block
  nodes: {}, // node type -> block
  edges: {}, // edge type -> block
  cells: [1, 1, 1],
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
const isSameSlot = (a, b) => a?.kind === b?.kind && a?.type === b?.type;
const slotName = (slot) => `${slot.kind} type ${slot.type}`;
const plural = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;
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

const fitOf = (slot, reference) => (isFile(reference)
  ? state.uploads.get(reference)?.fits[slot.type]
  : state.fits.get(slot.type)?.get(reference));

// ----------------------------------------------- address and stored files

function selection() {
  const cells = state.cells.join("x");
  return { topology: state.net.name, nodes: state.nodes, edges: state.edges, supercell: cells };
}

function writeAddress({ push = false } = {}) {
  const query = new URLSearchParams({ net: state.net.name });
  for (const [type, block] of Object.entries(state.nodes)) query.set(`node.${type}`, block);
  for (const [type, block] of Object.entries(state.edges)) query.set(`edge.${type}`, block);
  if (state.cells.some((n) => n !== 1)) query.set("cells", state.cells.join("x"));
  const address = `?${query}`;
  if (address === location.search) return;
  history[push ? "pushState" : "replaceState"](null, "", address);
}

function readAddress() {
  const query = new URLSearchParams(location.search);
  const wanted = { net: query.get("net"), nodes: {}, edges: {}, cells: [1, 1, 1] };
  for (const [key, block] of query) {
    if (key.startsWith("node.")) wanted.nodes[key.slice(5)] = block;
    if (key.startsWith("edge.")) wanted.edges[key.slice(5)] = block;
  }
  if (/^[1-9]x[1-9]x[1-9]$/.test(query.get("cells") ?? "")) {
    wanted.cells = query.get("cells").split("x").map(Number);
  }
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
  state.cells = wanted.cells ?? [1, 1, 1];
  const removed = [];
  for (const kind of ["node", "edge"]) {
    for (const [type, block] of Object.entries(wanted[`${kind}s`] ?? {})) {
      const slot = slots().find((s) => s.kind === kind && s.type === type);
      if (slot && factsOf(block)?.connection_points === slot.connections) {
        state[`${kind}s`][type] = block;
      } else {
        removed.push(`${block} (${kind} type ${type})`);
      }
    }
  }
  clearStatus();
  drawSlots();
  document.querySelectorAll("#cells input").forEach((input, i) => { input.value = state.cells[i]; });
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
  $("net-names").replaceChildren(...sorted.map((value) => make("option", { value })));
  showNetCount();
}

// ------------------------------------------------------- node, edge types

const PERIODICITY = { 1: "rod", 2: "layer", 3: "net" };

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
    if (slot.kind === "node") {
      setFit(fit, block && fitOf(slot, block), "RMSD ");
    } else {
      fit.textContent = block ? `${factsOf(block).length.toFixed(1)} Å` : "";
    }
  }
  markOutdated();
  updateCode();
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

function drawPicker() {
  const { slot } = state;
  const isNode = slot.kind === "node";
  $("picker-body").hidden = false;
  $("picker-title").textContent = `Building blocks for ${slotName(slot)}`;
  $("measure").textContent = isNode ? "RMSD of fit" : "Length (Å)";
  rowOf.clear();
  for (const [name, facts] of [...state.uploads, ...state.blocks]) {
    if (facts.connection_points === slot.connections) rowOf.set(name, makeRow(name, facts, slot));
  }
  const rows = [...rowOf.values()];
  if (!isNode) rows.unshift(makeRow("", null, slot));
  $("blocks").replaceChildren(...rows);
  sortRows();
  filterRows();
  describePicker(isNode ? "" : "A linker is optional. Without one, the nodes are joined directly.");
  $("blocks").querySelector(":checked")?.closest("label").scrollIntoView({ block: "nearest" });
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
  if (slot.kind === "edge") measure.textContent = facts.length.toFixed(1);
  else setFit(measure, fitOf(slot, name));
  return make(
    "label",
    {},
    radio,
    make("span", { className: "name", textContent: name }),
    make("span", { className: "formula" }, ...breakable(facts.formula)),
    measure,
  );
}

function sortRows() {
  const { slot } = state;
  const measure = slot.kind === "edge"
    ? (name) => factsOf(name).length
    : (name) => fitOf(slot, name) ?? Infinity;
  const order = [...rowOf.keys()].sort((a, b) => (isFile(b) - isFile(a))
    // Differences below what is shown would look like no order at all.
    || (Math.round(measure(a) * 1000) - Math.round(measure(b) * 1000) || 0)
    || a.localeCompare(b, "en", { numeric: true }));
  const focused = document.activeElement;
  $("blocks").append(...order.map((name) => rowOf.get(name)));
  if ($("blocks").contains(focused)) focused.focus();
}

function filterRows() {
  const text = $("filter").value.trim();
  let shown = 0;
  for (const [name, row] of rowOf) {
    // Case matters in formulas only: Co is not CO.
    const visible = name.toLowerCase().includes(text.toLowerCase()) || factsOf(name).formula.includes(text);
    row.hidden = !visible;
    shown += visible;
  }
  $("no-blocks").hidden = shown > 0;
}

async function compareBlocks(slot) {
  fitRequest = new AbortController();
  const { signal } = fitRequest;
  if (!state.fits.has(slot.type)) state.fits.set(slot.type, new Map());
  const fits = state.fits.get(slot.type);
  const total = [...rowOf.keys()].filter((name) => !isFile(name)).length;
  const finish = () => {
    sortRows();
    describePicker(`${plural(total, "block")} with ${plural(slot.connections, "connection point")}, `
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
  clearStatus();
  writeAddress();
  refresh();
  if (name) showBlock(name);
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

  const points = plural(facts.connection_points, "connection point");
  if (net !== state.net || !isSameSlot(slot, state.slot)) {
    selectSlot(state.slot);
    throw new Error(`${file.name} has ${points} and is listed for the types it fits.`);
  }
  $("filter").value = "";
  const fits = facts.connection_points === slot.connections;
  if (fits) chooseBlock(slot, file.name);
  else showBlock(file.name);
  selectSlot(slot);
  if (!fits) {
    throw new Error(`${file.name} has ${points}, but ${slotName(slot)} needs ${slot.connections}. `
      + "It is listed for the types it fits.");
  }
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
    viewer?.showNet(state.net);
  } else if (view === "block") {
    const { formula, connection_points: n } = factsOf(state.block);
    $("caption").textContent = `${state.block}, ${formula}. Pink: the ${n} connection points.`;
    viewer?.showBlock(state.structure);
  } else {
    $("caption").textContent = `${state.result.title}. Atoms bonded across a cell face are repeated outside the cell.`;
    viewer?.showFramework(state.result.cif);
  }
}

// ------------------------------------------------------------------ build

// Everything a build depends on.
function buildOrder() {
  const used = new Set([...Object.values(state.nodes), ...Object.values(state.edges)].filter(isFile));
  return { ...selection(), uploads: Object.fromEntries([...used].map((name) => [name, state.uploads.get(name).text])) };
}

// Text that is equal for equal orders, in whichever sequence they were chosen.
const fingerprint = ({ topology, supercell, ...groups }) => JSON.stringify(
  [topology, supercell, ...Object.values(groups).map((group) => Object.entries(group).sort())],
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

  buildRequest = new AbortController();
  $("build").disabled = true;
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
    state.result = { ...result, order: fingerprint(order) };
    drawResult();
    markOutdated();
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
  $("cancel").hidden = true;
}

function drawResult() {
  const { result } = state;
  const [a, b, c, alpha, beta, gamma] = result.cell;
  $("result").hidden = false;
  $("result-title").textContent = `Built: ${result.title}`;
  $("warnings").replaceChildren(...result.warnings.map((textContent) => make("li", { textContent })));
  const facts = {
    Atoms: `${result.n_atoms.toLocaleString("en")} (${result.formula})`,
    Cell: `a ${a.toFixed(2)}, b ${b.toFixed(2)}, c ${c.toFixed(2)} Å; `
      + `α ${alpha.toFixed(1)}, β ${beta.toFixed(1)}, γ ${gamma.toFixed(1)}°`,
    "RMSD of nodes": `${result.mean_rmsd.toFixed(3)} mean, ${result.max_rmsd.toFixed(3)} worst`,
  };
  $("facts").replaceChildren(...Object.entries(facts).flatMap(([name, value]) => [
    make("dt", { textContent: name }), make("dd", { textContent: value }),
  ]));
  URL.revokeObjectURL($("download").href);
  $("download").href = URL.createObjectURL(new Blob([result.cif], { type: "chemical/x-cif" }));
  $("download").download = `${result.title}.cif`;
}

// The result stays when the user goes on, but nobody should take it for the
// current selection, whose Python code is shown below it.
function markOutdated() {
  $("outdated").hidden = !state.result || state.result.order === fingerprint(buildOrder());
}

// ------------------------------------------------------------ Python code

let codeRequest = 0;

async function updateCode() {
  const number = ++codeRequest;
  const answer = await requestJson("/api/code", { body: selection() }).catch(() => null);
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
    inputs.forEach((input, i) => { input.value = state.cells[i]; });
    clearStatus();
    writeAddress();
    refresh();
  });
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
    viewer = new Viewer($("viewer"));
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
