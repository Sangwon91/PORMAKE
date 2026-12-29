// Runs in the page, before its own script. The server is replaced by answers
// that each check gives when it wants to, because what matters here is what
// the page does when an answer arrives late. Results go to the Python test.

const send = window.fetch.bind(window);
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

// Four atoms in a ring. Where Chrome can draw, the view reads this.
const CIF = `data_ring
_cell_length_a 9
_cell_length_b 9
_cell_length_c 9
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.4 0.4 0.5
O2 O 0.6 0.4 0.5
C3 C 0.6 0.6 0.5
C4 C 0.4 0.6 0.5
loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_geom_bond_distance
_geom_bond_site_symmetry_2
_ccdc_geom_bond_type
C1 O2 1.8 . S
O2 C3 1.8 . S
C3 C4 1.8 . S
`;

const FACTS = { N1: 3, N2: 3, N3: 3, L1: 2, L2: 2 };
const FITS = Object.entries({ "N_trigonal_*": 0.4, "N_pyramidal_*": 0.05, N1: 0.1, N2: 0.1, N3: 0.1 })
  .map(([name, rmsd]) => ({ name, rmsd }));
const describe = (name, n) => ({ name, connection_points: n, formula: "C", length: 1 });
const PAIR = { ...describe("P2", 2), note: "hydrogen-bonded pair" };
const describeRod = (name, n) => ({ name, connection_points: n, formula: "Zn", kind: "rod", periods: [6.8] });
const SPECIAL = [
  PAIR,
  describeRod("R2", 2), { ...describeRod("R3", 3), nets: ["layer"] }, describeRod("R4", 4),
  { ...describeRod("R6", 6), nets: ["layer"], builds_on: ["layer"] },
  { name: "S2", connection_points: 2, formula: "Zn", kind: "sheet", periods: [9, 9] },
  { name: "K2", connection_points: 2, formula: "C", kind: "linker", length: 4 },
  { name: "K4", connection_points: 4, formula: "C", kind: "linker" },
];
// Every net has two nodes and three edges per cell; the last edge is in a class
// of its own. Nets called "layer" are layers. One called "layers" has two types
// of nodes, as has every net after a step of symmetry. In "splits", that makes
// the class a type of its own. In "strands", rods can lie along either class.
function describeNet({ topology: name, supercell = "1x1x1", symmetry }) {
  const cells = supercell.split("x").reduce((product, n) => product * n, 1);
  const types = name === "layers" || symmetry ? [0, 1] : [0, 0];
  const pair = `${types[0]}-${types[1]}`;
  const lastPair = name === "splits" && symmetry ? "1-1" : pair;
  const classes = [{ type: "-1", count: 2 * cells }, { type: "-2", count: cells }];
  const slots = (first, n) => Array.from({ length: cells * n }, (_, i) => 5 * Math.floor(i / n) + first + (i % n));
  const position = [0, 0, 0];
  const strands = name !== "strands" ? [] : ["-2", "-1"].map((type) => ({
    kind: "rod", classes: [type], node_types: [...new Set(types)], strands: Array.from({ length: cells }, (_, i) => [5 * i, 5 * i + 1]),
  }));
  return {
    name, spacegroup: "P1", periodicity: name === "stack" ? 1 : name.startsWith("layer") ? 2 : 3, warnings: [], strands,
    n_nodes: 2 * cells, n_edges: 3 * cells, cell: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    entries: name.endsWith(".cgd") ? ["first", "second"] : [], steps: symmetry ? symmetry.split(".") : [],
    node_types: [...new Set(types)].map((type) => ({ type, connections: name === "stack" ? 2 : 3, count: 2 * cells / new Set(types).size })),
    edge_types: lastPair === pair ? [{ type: pair, count: 3 * cells, classes }]
      : [pair, lastPair].map((type, i) => ({ type, count: classes[i].count, classes: [classes[i]] })),
    nodes: slots(0, 2).map((slot) => ({ slot, type: types[slot % 5], position })),
    edges: slots(2, 3).map((slot) => ({
      slot, type: slot % 5 === 4 ? lastPair : pair, symmetry_type: slot % 5 === 4 ? -2 : -1,
      ends: [0, 1].map((end) => ({ slot: slot - (slot % 5) + end, position })),
    })),
  };
}
const describeResult = (title) => ({
  title, cif: CIF, formula: "C", n_atoms: 1, cell: [1, 1, 1, 90, 90, 90],
  warnings: [], mean_rmsd: 0, max_rmsd: 0, max_joint_length: 1.5, larger_cell: null,
  cells: "1x1x1", is_enlarged: false,
  charge: null, relax_obj: 0, max_twist: null, mean_twist: null, owners: [], slots: [], packing: null,
  settled: false, settled_symmetry: null, joint_strain: 0, joint_strain_before: 0, folded: false,
});
const describePacked = (kind, copies) => ({
  kind, copies, summary: `${copies} ${kind}`, room: 0.9, overlaps: false, copy_of_atom: Array(copies).fill(0),
});
const describeArrangement = (title, a, more = {}) => ({
  title, cif: CIF, cell: [a, 1, 1, 90, 90, 90], max_joint_length: 1.5, max_gap: 0, max_bend: 0, min_contact: 0.8,
  formula: "C", n_atoms: 1, charge: null, owners: [], slots: [], cells: "1x1x1", is_enlarged: false,
  strain: 0, relax_obj: 0, max_twist: null, max_rmsd: 0, mean_rmsd: 0, overlaps: false, mirrored: [], warnings: [], ...more,
});

// Chance takes one edge, another one for every seed. Both nodes of a cell are
// periods of the same rod.
const hasRods = ({ nodes }) => Object.values(nodes ?? {}).some((block) => /^R\d/.test(block));
const isNothingLeft = (removed, periodic) => text(removed) === "[0,1]" || (periodic && text(removed) === "[0]");
const describeMissing = ({ removed = [], drawn = {}, seed, nodes }, periodic = hasRods({ nodes })) => ({
  slots: [...removed, ...(periodic && removed.includes(0) ? [1] : []), ...Object.keys(drawn).map(() => 1 + seed)],
  drawn: Object.fromEntries(Object.keys(drawn).map((type) => [type, [1, 3]])),
  notes: Object.values(drawn).filter((amount) => amount === "1%").map(() => "This takes nothing out."),
  ...(isNothingLeft(removed, periodic)
    ? { problem: "Nothing is left.", choices: { cells: [2, 1, 1] } } : {}),
});

// A crystal with four atoms in a ring. Two of its bonds look the same.
const describeCrystal = ({ filename }) => ({
  name: filename.replace(".cif", ""), formula: "C4", n_atoms: 4, cell: [9, 9, 9, 90, 90, 90], cif: CIF, warnings: [],
  kinds: [
    { ends: ["C(CO)", "O(C2)"], pairs: [[0, 1], [2, 3]], n: 2, length: 1.4 },
    { ends: ["C(CO)", "C(CO)"], pairs: [[1, 2]], n: 1, length: 1.5 },
  ],
});
const describeUnit = (number, formula, n) => ({
  number, count: 2, formula, connection_points: n, text: `text of ${formula}`, atoms: [], bonds: [], open_bonds: [],
});

// A crystal with two units, a chain and what joins it, and one free molecule.
const describePart = (name, number, more = {}) => ({
  name, kind: "node", known_as: null, remark: "", formula: "C2", connection_points: 3, periodicity: 0, count: 2, spread: 0,
  text: `text of ${name}`, atoms: [["C", 0, 0, 0], ["X", 1, 0, 0]], bonds: [[0, 1]], open_bonds: [], ...more,
});
const describeParts = ({ filename }) => ({
  name: filename.replace(".cif", ""), convention: "blocks", formula: "C4", n_atoms: 4, n_units: 2, n_frameworks: 1,
  units: [describePart("node1", 0, { known_as: "N1" }), describePart("linker1", 1, { connection_points: 2, remark: "<b>new</b>" })],
  nets: [{ names: ["one", "uno"], certainty: "proven", text: "one (proven), also called uno", notes: [], copies: 1, periodicity: 3, vertices: 2, edges: 3 }],
  contents: [{ kind: "framework", formula: "C3", name: "", count: 1, charge: null, note: "" },
    { kind: "guest", formula: "H2O", name: "water", count: 2, charge: null, note: "" }],
  notes: [], warnings: [], doubts: [],
  structure: { cif: CIF, owners: [0, 0, 1, 2], kinds: [0, 1, null], is_whole: true },
  selection: { topology: "one", nodes: { 0: 0 }, edges: { "0-0": 1 } },
});
const PROOF = { conclusion: "All is right.", checks: ["Laid back: fine.", "Another check: far, but told why."], starts: ["", "places"], is_complete: true, is_cut: false, seconds: 20, more_seconds: null };
const REST = { nets: [{ convention: "blocks", text: "one (proven)" }, { convention: "all-node", text: "no net here" }], files: btoa("all") };

function normalAnswer({ path, body }) {
  if (path === "/api/topologies" && !body) return { names: ["one", "two"] };
  if (path.startsWith("/api/topologies/search")) {
    const nets = body.coordination_numbers.length === 2 ? ["two", "three"] : [];
    return { nets: nets.map((name, i) => ({ name, coordination_numbers: [3, 4], n_edge_types: i + 1, periodicity: 3 })), is_complete: false };
  }
  if (path.startsWith("/api/topologies/ranking")) {
    if (body.blocks.includes("N9")) return [{ error: "The search failed." }];
    const periodic = { R6: "layer", "sheet.xyz": "stack" }[body.blocks[0]];
    return [{
      nets: (periodic ? [[periodic, 0.01]] : [["two", 0.04], ["one", 1.5]]).map(([name, strain]) => ({
        name, strain, contact: 0.876, overlaps: name === "one", rmsd: 0.1, nodes: { 0: body.blocks.at(-1) }, edges: ["0-0"],
      })),
      is_complete: true,
    }];
  }
  if (path === "/api/building-blocks" && !body) {
    return {
      blocks: [...Object.entries(FACTS).map(([name, n]) => describe(name, n)), ...SPECIAL],
      elements: ["H", "Li", "F", "Ni"], geometries: { bischelate: 2, trigonal: 3, pyramidal: 3, octahedral: 6 },
    };
  }
  if (path === "/api/building-blocks" && body.filename.startsWith("rod")) {
    return { ...describeRod(body.filename, 6), atoms: [], bonds: [], repeats: 3, open_bonds: [], fits: {}, warnings: [] };
  }
  if (path === "/api/building-blocks" && body.filename === "sheet.xyz") {
    return { ...describe(body.filename, 2), kind: "sheet", periods: [9, 9], atoms: [], bonds: [], fits: {}, warnings: [] };
  }
  if (path === "/api/building-blocks" && body.filename.startsWith("cap")) {
    return { ...describe(body.filename, 1), atoms: [], bonds: [], fits: {}, warnings: [] };
  }
  if (path === "/api/building-blocks" && body.filename.includes("linker")) {
    return { ...describe(body.filename, 2), atoms: [], bonds: [], fits: {}, warnings: [] };
  }
  if (path === "/api/building-blocks") return { ...describe(body.filename, 3), atoms: [], bonds: [], fits: { 0: 0.1 }, warnings: body.filename === "odd.xyz" ? ["A bond is long."] : [] };
  if (path === "/api/crystals") return describeCrystal(body);
  if (path === "/api/crystals/blocks") return { units: [describeUnit(0, "C6", 3), describeUnit(3, "H2O", 0)], n_units: 4, warnings: [] };
  if (path === "/api/decompositions") return [describeParts(body), { proof: PROOF }, REST];
  if (path === "/api/decompositions/code") return { code: `parts of ${body.filename} ${JSON.stringify(body.blocks)}` };
  if (path === "/api/crystals/code") return { code: `code for ${body.filename}` };
  if (path.startsWith("/api/topologies/identity")) return [{ pieces: [{ count: 1, names: [], undecided: [] }], rcsr: true }];
  if (path === "/api/batches/code") return { code: "code for many" };
  if (path === "/api/code" && (body.removed || body.drawn)) return { code: "", missing: describeMissing(body) };
  if (path === "/api/code") return { code: `code for ${body.topology}` };
  if (path.startsWith("/api/building-blocks/")) return { atoms: [], bonds: [] };
  if (path === "/api/builds/room") return [body.nodes[0] === "N2" ? { room_for: 2, inverted: true, room: 0.81 } : { room_for: 4, inverted: false, room: 1.2 }];
  if (path === "/api/turns") return { turns: [[0, 1, 2], [1, 2, 0], [2, 0, 1]] };
  if (path.startsWith("/api/topologies/subgroups")) return { subgroups: [{ step: "0", label: "P1", splits: true }] };
  if (path.startsWith("/api/topologies/fits")) return FITS;
  return describeNet(body);
}

// Every request so far, with functions to answer it. The net is part of the
// path here, to tell the requests for different nets apart.
const requests = [];
let held = /rcsr/; // paths whose answers a check gives by hand

window.fetch = (url, { body: json, signal } = {}) => new Promise((resolve, reject) => {
  const body = json && JSON.parse(json);
  const path = url.startsWith("/api/topologies") && body ? `${url}/${body.topology}` : url;
  let stream;
  const text = new TextEncoder();
  const lines = new ReadableStream({ start(controller) { stream = controller; } });
  const request = {
    path,
    body,
    signal,
    answer: (value, status = 200) => resolve(Response.json(value, { status })),
    begin: () => resolve(new Response(lines)),
    line: (value) => { if (!signal?.aborted) stream.enqueue(text.encode(`${JSON.stringify(value)}\n`)); },
    end: () => { if (!signal?.aborted) stream.close(); },
  };
  signal?.addEventListener("abort", () => { reject(signal.reason); stream.error(signal.reason); });
  requests.push(request);
  if (held.test(path)) return;
  const answer = normalAnswer(request);
  if (!Array.isArray(answer)) request.answer(answer);
  else { request.begin(); answer.forEach(request.line); request.end(); }
});

// The script of the page, if it or a file that it needs did not arrive.
let missing = null;
window.addEventListener("error", ({ target }) => { if (target.src) missing = target.src; }, true);

async function until(condition, what) {
  const end = performance.now() + PATIENCE;
  while (performance.now() < end) {
    if (missing) {
      const failed = performance.getEntriesByType("resource")
        .filter(({ responseStatus }) => responseStatus !== 200)
        .map((file) => `${file.name} (status ${file.responseStatus})`);
      throw new Error(`${missing} did not run. Not loaded: ${failed.join(", ") || "nothing"}`);
    }
    const value = condition();
    if (value) return value;
    await sleep(10);
  }
  throw new Error(`waited in vain for ${what}`);
}
const requested = (path) => until(() => requests.findLast((r) => path.test(r.path)), path);

function equal(actual, expected, what) {
  if (actual !== expected) throw new Error(`${what} is ${JSON.stringify(actual)}, not ${JSON.stringify(expected)}`);
}
const isShown = (view) => document.querySelector(`#tabs [data-view=${view}]`).ariaPressed === "true";
const chosenFor = (slot) => $(`slot-${slot}`).querySelector(".choice").textContent;
const rows = () => [...document.querySelectorAll("#blocks label:not([hidden]) input")].map((input) => input.value);
const lastCode = () => requests.findLast((r) => r.path === "/api/code").body;
const row = (name) => document.querySelector(`#blocks input[value="${name}"]`);

async function open(name) {
  $("net").value = name;
  $("net-form").requestSubmit();
  await until(() => $("net-facts").textContent.startsWith(`${name}:`), `net ${name}`);
}

const upload = (name, input = "upload-file") => uploadText(name, `text of ${name}`, input);

function uploadText(name, content, input) {
  const files = new DataTransfer();
  files.items.add(new File([content], name));
  $(input).files = files.files;
  $(input).dispatchEvent(new Event("change"));
}

function enter(input, value) {
  input.value = value;
  input.dispatchEvent(new Event("change", { bubbles: true }));
}
const lastNet = () => requests.findLast((r) => /topologies\/[^/]+$/.test(r.path) && r.body).body;
const way = (name) => document.querySelector(`#ways [data-way=${name}]`);
const lastParts = () => requests.findLast((r) => r.path === "/api/decompositions");
const divisionLink = () => document.querySelector("#edge-types .link");
const area = (name) => document.querySelector(`#areas [data-area=${name}]`);
const text = (value) => JSON.stringify(value);
const options = (id) => [...$(id).options].map(({ textContent }) => textContent);

const CHECKS = {
  // While Safari shows suggestions, Enter closes them and sends nothing.
  async enter_opens_the_net_even_if_the_browser_does_nothing() {
    const press = () => $("net").dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
    $("net").value = "one";
    press();
    await until(() => $("net-facts").textContent.startsWith("one:"), "net one");
    const count = () => requests.filter((r) => /topologies\/two$/.test(r.path)).length;
    $("net").value = "two";
    press();
    $("net-form").requestSubmit(); // as other browsers do at once
    await until(() => $("net-facts").textContent.startsWith("two:"), "net two");
    await sleep(300);
    equal(count(), 1, "requests for the net");
  },

  // Safari ignores the least height of a list.
  async lists_are_as_high_as_buttons() {
    await open("one");
    const lists = [...document.querySelectorAll("select")].filter((list) => list.offsetHeight);
    equal(lists.length > 2, true, "lists on the page");
    for (const list of lists) equal(list.offsetHeight, $("net-form").querySelector("button").offsetHeight, `height of ${list.id}`);
  },

  async page_without_a_view_says_why() {
    await open("one");
    equal($("view-tools").textContent, "The browser cannot show 3D graphics (WebGL2 is off).", "what is below the view");
    equal($("caption").textContent.startsWith("Net one"), true, "the caption");
  },

  async comparison_ends_when_a_linker_is_chosen() {
    held = /fits/;
    await open("one");
    const fits = await requested(/fits/);
    fits.begin();
    fits.line({ name: "N1", rmsd: 0.1 });
    await until(() => $("picker-hint").textContent.includes("1 of 5"), "the first fit");
    $("slot-edge-0-0").click();
    fits.line({ name: "N2", rmsd: 0.1 });
    fits.end();
    await sleep(50);
    equal($("upload-message").textContent, "", "the message");
    equal($("picker-hint").textContent.includes("linker is optional"), true, "hint for linkers");
    equal(fits.signal.aborted, true, "end of the comparison");
  },

  async error_of_a_comparison_goes_with_its_slot() {
    held = /fits/;
    await open("one");
    const fits = await requested(/fits/);
    fits.begin();
    fits.end();
    await until(() => $("upload-message").textContent, "the message");
    $("slot-edge-0-0").click();
    equal($("upload-message").textContent, "", "the message");
  },

  async comparison_ends_when_another_net_opens() {
    held = /fits\/one/;
    await open("one");
    const fits = await requested(/fits/);
    fits.begin();
    await open("two");
    equal(fits.signal.aborted, true, "end of the comparison");
    await until(() => $("picker-hint").textContent.includes("best fit first"), "the new fits");
    equal($("upload-message").textContent, "", "the message");
  },

  async comparison_goes_on_when_no_other_net_opens() {
    held = /fits|nope/;
    await open("one");
    const fits = await requested(/fits/);
    fits.begin();
    $("net").value = "nope";
    $("net-form").requestSubmit();
    (await requested(/nope/)).answer({ error: "There is no such net." }, 404);
    await until(() => $("net-message").textContent, "the message");
    FITS.forEach(fits.line);
    fits.end();
    await until(() => $("picker-hint").textContent.includes("best fit first"), "all fits");
  },

  async list_of_nets_does_not_hide_that_one_is_opening(list) {
    held = /topologies\/one$/;
    $("net").value = "one";
    $("net-form").requestSubmit();
    const net = await requested(/topologies\/one$/);
    list.answer({ names: ["three"], warnings: [] });
    await sleep(50);
    equal($("net-count").textContent, "Opening the net…", "the hint");
    net.answer(describeNet({ topology: "one" }));
    await until(() => $("net-count").textContent.startsWith("3 nets"), "the count");
  },

  async late_block_does_not_take_the_view() {
    await open("one");
    held = /building-blocks\/N/;
    row("N1").click();
    const first = await requested(/N1/);
    row("N2").click();
    const second = await requested(/N2/);
    document.querySelector("#tabs [data-view=net]").click();
    second.answer({ atoms: [], bonds: [] });
    first.answer({ atoms: [], bonds: [] });
    await sleep(50);
    equal(isShown("net"), true, "view of the net");
    document.querySelector("#tabs [data-view=block]").click();
    equal($("caption").textContent.startsWith("N2,"), true, "caption of the last block");
  },

  async late_block_of_another_net_is_dropped() {
    await open("one");
    held = /building-blocks\/N/;
    row("N1").click();
    const block = await requested(/N1/);
    await open("two");
    block.answer({ atoms: [], bonds: [] });
    await sleep(50);
    equal(isShown("net"), true, "view of the net");
    equal(document.querySelector("#tabs [data-view=block]").disabled, true, "absence of a block");
  },

  async upload_goes_to_the_slot_it_was_made_for() {
    await open("one");
    held = /building-blocks$/;
    upload("mine.xyz");
    const check = await until(() => requests.find((r) => r.body?.filename), "the upload");
    $("slot-edge-0-0").click();
    $("filter").value = "L2";
    check.answer({ ...describe("mine", 2), atoms: [], bonds: [], fits: {}, warnings: [] });
    await until(() => row("mine.xyz"), "the file in the list");
    equal(chosenFor("edge-0-0"), "no linker", "the linker");
    equal(chosenFor("node-0"), "choose", "the node");
    equal($("filter").value, "L2", "the filter");
    equal($("upload-message").textContent.includes("mine.xyz"), true, "message about the file");
  },

  async upload_that_looks_wrong_is_taken_with_a_warning() {
    await open("one");
    $("slot-node-0").click();
    upload("mine.xyz");
    await until(() => chosenFor("node-0") === "mine.xyz", "the block without a warning");
    equal($("upload-message").textContent, "", "no message");
    upload("odd.xyz");
    await until(() => $("upload-message").textContent, "the message");
    equal($("upload-message").textContent, "A bond is long.", "the warning");
    equal(chosenFor("node-0"), "odd.xyz", "the block with a warning");
  },

  async upload_is_compared_with_the_net_that_is_open() {
    held = /topologies\/two$/;
    await open("one");
    $("net").value = "two";
    $("net-form").requestSubmit();
    const net = await requested(/topologies\/two$/);
    held = /^$/;
    upload("mine.xyz");
    await sleep(50);
    net.answer(describeNet({ topology: "two" }));
    await until(() => row("mine.xyz"), "the file in the list");
    equal($("net-facts").textContent.startsWith("two:"), true, "opening of the net");
    const last = requests.findLast((r) => r.body?.filename);
    equal(last.body.topology, "two", "net of the comparison");
  },

  async code_that_cannot_be_written_is_not_the_old_one() {
    await open("one");
    await until(() => $("code").textContent === "code for one", "the code");
    held = /code/;
    row("N1").click();
    const code = await requested(/code/);
    code.answer({ error: "No." }, 500);
    await until(() => $("code-panel").hidden, "the code to disappear");
  },

  async late_build_is_marked_as_outdated() {
    await open("one");
    row("N1").click();
    await until(() => isShown("block"), "the block");
    held = /builds/;
    $("build").click();
    const build = await requested(/builds/);
    build.begin();
    await open("two");
    build.line(describeResult("one-N1"));
    build.end();
    await until(() => !$("result").hidden, "the result");
    equal($("outdated").hidden, false, "note about the change");
    equal(isShown("net"), true, "view of the net");
  },

  async error_of_an_earlier_selection_says_so() {
    await open("one");
    row("N1").click();
    held = /builds/;
    $("build").click();
    const build = await requested(/builds/);
    build.begin();
    await open("two");
    build.line({ error: "It failed." });
    build.end();
    await until(() => $("build-message").textContent, "the message");
    equal($("build-message").textContent, "Your earlier selection for the net one: It failed.", "the message");
  },

  async larger_cell_is_built_when_asked_for() {
    await open("one");
    row("N1").click();
    held = /builds/;
    $("build").click();
    const build = await requested(/builds/);
    build.begin();
    build.line({ ...describeResult("one-N1"), larger_cell: "2x1x2" });
    build.end();
    await until(() => !$("advice").hidden, "the advice");
    await until(() => !$("build").disabled, "the end of the build");
    requests.length = 0;
    $("larger").click();
    const second = await requested(/builds/);
    equal(second.body.supercell, "2x1x2", "the cell that is built");
    equal(location.search.includes("cells=2x1x2"), true, "the cell in the address");
    equal($("advice").hidden, true, "end of the advice");
  },

  async an_enlarged_cell_is_told() {
    await open("one");
    row("N1").click();
    enter($("enlarge"), "0");
    equal(lastCode().max_enlarged_atoms, 0, "the option in the code");
    equal(location.search.includes("max_enlarged_atoms=0"), true, "the option in the address");
    enter($("enlarge"), "");
    equal("max_enlarged_atoms" in lastCode(), false, "the default again");
    held = /builds/;
    $("build").click();
    const build = await requested(/builds/);
    build.begin();
    build.line({ ...describeResult("one-N1"), cells: "2x1x2", is_enlarged: true });
    build.end();
    await until(() => $("facts").textContent.includes("Cells of the net"), "the facts");
    equal($("facts").textContent.includes("2 × 1 × 2, as the blocks arrange better there"), true, "the cells");
    equal($("advice").hidden, true, "absence of advice");
  },

  async rods_are_offered_on_layers_only() {
    await open("one");
    equal(rows().join(), "N1,N2,N3", "blocks for a net");
    equal($("blocks").querySelector(".group"), null, "headings for a net");
    await open("layer");
    // The one that can be built on this net comes first, and the one with an unequal
    // share last, but before ordinary blocks.
    equal(rows().join(), "R6,R3,R4,N1,N2,N3", "blocks for a layer");
    equal(row("R4").closest("label").textContent.includes("uneven, 4 per 6.80"), true, "mark of the uneven rod");
    await until(() => $("picker-hint").textContent.startsWith("3 rods, and 3 blocks with"), "the number of each");
    $("filter").value = "R6";
    $("filter").dispatchEvent(new Event("input"));
    equal([...document.querySelectorAll(".group")].map((group) => group.hidden).join(), "false,true", "empty group");
  },

  async ordinary_blocks_go_next_to_rods() {
    await open("layers");
    row("N1").click();
    $("slot-node-1").click();
    row("R3").click();
    equal([chosenFor("node-0"), chosenFor("node-1")].join(), "N1,R3", "a rod next to a block");
    equal($("slots-note").textContent, "", "note about nothing");
    $("slot-node-0").click();
    // Three connection points around the node, which pairs share over two periods.
    equal(rows().join(), "R3,R6,R4,N1,N2,N3,L1,L2,P2", "the blocks next to a rod");
    equal(row("L1").closest("label").textContent.includes("uneven, 2 points"), true, "mark of the uneven block");
    await until(() => $("picker-hint").textContent.includes("3 others can share"), "the number of the others");
    row("L1").click();
    equal(text(lastCode().nodes), '{"0":"L1","1":"R3"}', "the blocks in the code");
    $("slot-node-1").click();
    row("N2").click();
    equal([chosenFor("node-0"), chosenFor("node-1")].join(), "choose,N2", "without a rod");
    equal($("slots-note").textContent.includes("L1 was removed from node type 0"), true, "note about it");
    $("slot-node-0").click();
    equal(rows().join(), "R3,R6,R4,N1,N2,N3", "the blocks without a rod");
  },

  async one_node_can_be_a_block_among_rods() {
    await open("layer");
    row("R6").click();
    enter($("scope"), "1");
    row("L1").click();
    equal(text([lastCode().nodes, lastCode().slots]), '[{"0":"R6"},{"1":"L1"}]', "the blocks in the code");
    enter($("scope"), "0");
    row("N1").click();
    // No rod was left for L1, so its slot has the rod of the type again.
    equal(text([lastCode().nodes, lastCode().slots]), '[{"0":"R6"},{"0":"N1"}]', "both slots");
    equal($("slots-note").textContent.includes("L1 was removed from slot 1"), true, "note about it");
  },

  async a_rod_takes_its_strand() {
    await open("strands");
    equal([...$("strand").options].map((option) => option.textContent).join("; "), "edge 0-0 class -2; edge 0-0 class -1", "the strands");
    // Four bonds beside each strand, or eight with larger linkers.
    equal(rows().join(), "R2,R4,N1,N2,N3", "rods that fit");
    equal($("blocks").textContent.includes("A rod also takes edge 0-0 class -2"), true, "what else it takes");
    row("R4").click();
    equal([chosenFor("node-0"), chosenFor("edge--1"), chosenFor("edge--2")].join(), "R4,no linker,R4", "the blocks");
    equal(text([lastCode().nodes, lastCode().edges]), '[{"0":"R4"},{"-2":"R4"}]', "the blocks in the code");
    equal(location.search.includes("edge.-2=R4"), true, "the strand in the address");
    equal(divisionLink(), null, "link that would join the classes");
    $("slot-edge--1").click();
    equal(rows().join(), ",K2,K4,L1,L2,P2", "linkers between the rods");
    row("L1").click();
    $("slot-edge--2").click();
    equal($("picker-title").textContent, "Building blocks for node type 0", "where the rod is chosen");
    enter($("strand"), "-1");
    equal(text(lastCode().edges), '{"-1":"R4"}', "the other strand");
    enter($("scope"), "1");
    equal(rows().join(), "", "blocks for a part of the rod");
    equal($("picker-hint").textContent.includes("is a part of a rod"), true, "the reason");
    enter($("scope"), "");
    row("N1").click();
    equal(text([lastCode().nodes, lastCode().edges]), '[{"0":"N1"},{}]', "an ordinary block again");
  },

  async a_rod_in_an_address_gets_its_strand() {
    history.pushState(null, "", "?net=strands&node.0=R4&edge.-2=K4");
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("net-facts").textContent.startsWith("strands:"), "the net");
    equal($("net-message").textContent, "", "the message");
    equal(text(lastCode().edges), '{"-2":"K4","-1":"R4"}', "the strand that is free");
    enter(document.querySelector("#cells input"), "2");
    await until(() => $("net-facts").textContent.includes("4 nodes"), "the larger net");
    equal(text([lastCode().nodes, lastCode().edges]), '[{"0":"R4"},{"-1":"R4","-2":"K4"}]', "the blocks in more cells");
    history.pushState(null, "", "?net=strands&node.0=R3");
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("net-message").textContent, "the message");
    equal($("net-message").textContent.includes("R3 (node type 0)"), true, "a rod that fits nowhere");
  },

  async many_rods_share_a_strand() {
    await open("strands");
    area("many").click();
    row("R4").click();
    row("R2").click();
    equal($("build").textContent, "Build 2 structures", "the number");
    held = /batches$/;
    $("build").click();
    const { body } = await requested(/batches$/);
    equal(text([body.nodes, body.edges, body.follows]), '[{"0":["R4","R2"]},{},{"nodes":{},"edges":{"-2":0}}]', "the order");
  },

  async linkers_have_to_suit_the_rods() {
    await open("layer");
    $("slot-edge-0-0").click();
    equal(rows().join(), ",L1,L2,P2", "linkers for ordinary blocks");
    $("slot-node-0").click();
    row("R6").click();
    $("slot-edge-0-0").click();
    // Those with three points alternate between the rods.
    equal(rows().join(), ",K2,K4,L1,L2,P2,N1,N2,N3", "linkers for two points per neighbor");
    row("K4").click();
    $("slot-node-0").click();
    row("R3").click();
    equal(chosenFor("edge-0-0"), "no linker", "linker with too many points");
    equal($("slots-note").textContent.includes("K4 was removed"), true, "note about it");
    $("slot-edge-0-0").click();
    equal(rows().join(), ",K2,L1,L2,P2,N1,N2,N3", "linkers for one point per neighbor");
  },

  async every_arrangement_can_be_viewed() {
    await open("layer");
    row("R3").click();
    held = /builds/;
    $("build").click();
    const build = await requested(/builds/);
    equal(build.body.mirror, "auto", "the choice for mirror images");
    build.begin();
    build.line({
      title: "best", warnings: [], n_arrangements: 5, may_have_more: false,
      arrangements: [
        describeArrangement("best", 11, {
          number: 1, mirrored: ["R3"], formula: "C2", n_atoms: 2, cells: "1x2x1", is_enlarged: true,
          slots: [0, 1, 2, 3].map((slot) => ({ slot, type: "0", block: "R3", unit: null, turn: null, twists: null })),
        }),
        describeArrangement("second", 22, { number: 2, max_joint_length: 2.08, overlaps: true, min_contact: 0.5, warnings: ["Atoms overlap."] }),
      ],
    });
    build.end();
    await until(() => !$("arrangements").hidden, "the arrangements");
    $("numbers").open = true;
    await until(() => $("slot-rows").childElementCount, "the slots");
    equal($("arrangements-hint").textContent.includes("5 ways"), true, "number of all");
    equal($("arrangements-hint").textContent.includes("Only the best 2"), true, "number of those shown");
    equal($("facts").textContent.includes("a 11.00"), true, "cell of the best");
    equal($("facts").textContent.includes("at most 1.50 Å"), true, "bonds between blocks in the best");
    equal($("facts").textContent.includes("of R3"), true, "mirror images in the best");
    equal($("facts").textContent.includes("2 (C2)"), true, "atoms of the best");
    equal($("facts").textContent.includes("1 × 2 × 1, as the blocks arrange better there"), true, "cells of the best");
    equal($("slot-rows").children.length, 4, "slots of the best");
    equal($("warnings").textContent, "", "warnings about the best");

    const second = document.querySelector('#arrangement-rows input[value="2"]');
    equal(second.closest("tr").textContent.includes("50%, overlap"), true, "mark of the overlap");
    second.click();
    equal($("facts").textContent.includes("a 22.00"), true, "cell of the second");
    equal($("facts").textContent.includes("1 (C)"), true, "atoms of the second");
    equal($("facts").textContent.includes("Cells of the net"), false, "cells of the second");
    equal($("slot-rows").children.length, 0, "slots of the second");
    equal($("facts").textContent.includes("at most 2.08 Å"), true, "bonds between blocks in the second");
    equal($("warnings").textContent, "Atoms overlap.", "warnings about the second");
    equal($("download").download, "second.cif", "name of the file");
    equal(lastCode().arrangement, 2, "arrangement of the code");
    equal(location.search.includes("arrangement=2"), true, "arrangement in the address");
    equal($("outdated").hidden, true, "note about a change");

    const choose = (mirror) => { $("mirror").value = mirror; $("mirror").dispatchEvent(new Event("change")); };
    choose("forbid");
    equal($("outdated").hidden, false, "note about the change");
    equal(lastCode().mirror, "forbid", "choice in the code");
    equal(lastCode().arrangement, 1, "arrangement of what is not built yet");
    choose("auto");
    equal($("outdated").hidden, true, "note after going back");
    equal(lastCode().arrangement, 2, "arrangement after going back");
  },

  async address_keeps_the_choices_for_rods() {
    history.pushState(null, "", "?net=layer&node.0=R6&edge.0-0=K4&cells=2x1x3&mirror=forbid&arrangement=2");
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("net-facts").textContent.startsWith("layer:"), "the net");
    equal([chosenFor("node-0"), chosenFor("edge-0-0")].join(), "R6,K4", "the blocks");
    equal($("mirror").value, "forbid", "the choice for mirror images");
    const cells = [...document.querySelectorAll("#cells input")];
    equal(cells.map((input) => input.value + input.disabled).join(), "2false,1false,3false", "the cells");
    equal(lastCode().arrangement, 2, "the arrangement");
  },

  async address_takes_rods_before_what_is_next_to_them() {
    history.pushState(null, "", "?net=layers&node.0=L1&node.1=R3&edge.0-1=K4");
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("net-facts").textContent.startsWith("layers:"), "the net");
    equal($("net-message").textContent, "", "the message");
    equal([chosenFor("node-0"), chosenFor("node-1"), chosenFor("edge-0-1")].join(), "L1,R3,K4", "the blocks");
    history.pushState(null, "", "?net=layers&node.0=L1&node.1=N1");
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("net-message").textContent, "the message");
    equal($("net-message").textContent.includes("L1 (node type 0)"), true, "the block that is left out");
  },

  async uploaded_rod_waits_for_a_layer() {
    await open("one");
    upload("rod.xyz");
    await until(() => $("upload-message").textContent, "the message");
    equal($("upload-message").textContent.includes("rod.xyz is a rod, which needs a layer net"), true, "the reason");
    equal(chosenFor("node-0"), "choose", "the node");
    await open("layer");
    equal(rows()[0], "rod.xyz", "first of the list");
    row("rod.xyz").click();
    held = /builds/;
    $("build").click();
    const build = await requested(/builds/);
    equal(build.body.uploads["rod.xyz"], "text of rod.xyz", "the file");
    equal(text(lastCode().endless), '["rod.xyz"]', "the file that holds a rod");
  },

  async one_slot_can_have_a_block_of_its_own() {
    await open("one");
    row("N1").click();
    enter($("scope"), "1");
    equal(row("").closest("label").textContent.includes("N1"), true, "the block of the type in the list");
    row("N2").click();
    equal(chosenFor("node-0"), "N1", "the block of the type");
    equal($("slot-node-0").textContent.includes("1 set apart"), true, "note at the type");
    equal(text(lastCode().slots), '{"1":"N2"}', "the single slot");
    equal(location.search.includes("slot.1=N2"), true, "the slot in the address");
    row("").click();
    equal(text(lastCode().slots), "{}", "the slots after going back");
  },

  async single_atom_of_any_element_goes_on_a_node() {
    await open("one");
    await until(() => $("picker-hint").textContent.startsWith("3 blocks with 3"), "the fits");
    const shapes = () => [...document.querySelectorAll("#shapes button")];
    equal(shapes().map((button) => button.textContent).join(), "pyramidalRMSD 0.050,trigonalpoor RMSD 0.400", "the shapes");
    equal(rows().join(), "N1,N2,N3", "the list before");
    $("atom").open = true;
    $("element").value = "Li";
    shapes()[1].focus();
    shapes()[1].click();
    equal(document.activeElement, shapes()[1], "the focus");
    equal(chosenFor("node-0"), "N_trigonal_Li", "the block");
    equal(rows().join(), "N1,N2,N3,N_trigonal_Li", "the list");
    equal([row("N_trigonal_Li").checked, row("N_trigonal_Li").closest("label").textContent].join(), "true,N_trigonal_LiLipoor 0.400", "its row");
    await until(() => $("caption").textContent === "N_trigonal_Li, Li. Pink: the 3 connection points.", "the block in the view");
    enter($("scope"), "1");
    $("element").value = "F";
    shapes()[0].click();
    equal(text([lastCode().nodes, lastCode().slots]), '[{"0":"N_trigonal_Li"},{"1":"N_pyramidal_F"}]', "the code");
    row("N1").click();
    area("many").click();
    shapes()[0].click();
    equal(chosenFor("node-0"), "N_trigonal_Li and 1 more", "several atoms");
    equal(location.search.endsWith("node.0=N_trigonal_Li&slot.1=N1&node.0=N_pyramidal_F"), true, "the address");
    area("one").click();
    $("slot-edge-0-0").click();
    equal($("atom").hidden, false, "single atoms on an edge");
    $("element").value = "Ni";
    equal(shapes()[0].textContent, "bischelate", "one point per donor pair");
    shapes()[0].click();
    equal(chosenFor("edge-0-0"), "N_bischelate_Ni", "atom between two nodes");
  },

  async address_keeps_single_atoms() {
    held = /fits/;
    history.pushState(null, "", "?net=one&node.0=N_trigonal_Li&slot.0=N_trigonal_Xx&slot.1=N_octahedral_Li");
    window.dispatchEvent(new PopStateEvent("popstate"));
    const fits = await requested(/fits/);
    fits.begin();
    fits.line(FITS[0]);
    await until(() => row("N_trigonal_Li").closest("label").textContent.endsWith("poor 0.400"), "the fit");
    equal(row("N_trigonal_Li").checked, true, "the choice");
    await until(() => $("net-message").textContent, "the message");
    equal($("net-message").textContent.endsWith("no place for it: N_trigonal_Xx (slot 0), N_octahedral_Li (slot 1)."), true, "what is not used");
    equal(location.search, "?net=one&node.0=N_trigonal_Li", "the address");
  },

  async one_edge_can_be_without_a_linker() {
    await open("one");
    $("slot-edge-0-0").click();
    row("L1").click();
    enter($("scope"), "3");
    document.querySelectorAll('#blocks input[value=""]')[1].click();
    equal(text([lastCode().edges, lastCode().slots]), '[{"0-0":"L1"},{"3":""}]', "the edges");
  },

  async classes_of_edges_can_have_different_linkers() {
    await open("one");
    $("slot-edge-0-0").click();
    row("L1").click();
    divisionLink().click();
    equal([chosenFor("edge--1"), chosenFor("edge--2")].join(), "L1,L1", "the linkers at first");
    $("slot-edge--2").click();
    row("L2").click();
    equal(text(lastCode().edges), '{"-1":"L1","-2":"L2"}', "the linkers");
    divisionLink().click();
    equal(text(lastCode().edges), '{"0-0":"L1"}', "the linker of all");
  },

  async blocks_stay_when_cells_or_symmetry_change() {
    await open("one");
    row("N1").click();
    enter($("scope"), "1");
    row("N2").click();
    const [a, b] = document.querySelectorAll("#cells input");
    enter(a, "2"); // the second number comes before the net with the first
    enter(b, "3");
    await until(() => $("net-facts").textContent.includes("12 nodes"), "the larger net");
    equal(lastNet().supercell, "2x3x1", "the cells");
    equal(text([lastCode().nodes, Object.keys(lastCode().slots)]), '[{"0":"N1"},["1","6","11","16","21","26"]]', "the blocks");
    $("symmetry").open = true;
    const step = await until(() => $("subgroups").querySelector("button"), "a subgroup");
    step.click();
    await until(() => $("slot-node-1"), "the second type");
    equal(lastNet().symmetry, "0", "the step");
    equal(text([lastCode().nodes, lastCode().slots]), '[{"0":"N1","1":"N2"},{}]', "the blocks by type");
    $("undo-step").click();
    await until(() => !$("slot-node-1"), "the net before");
    equal(Object.keys(lastCode().slots).length, 6, "single slots again");
  },

  async net_of_a_file_is_opened_with_its_text() {
    upload("mine.cgd", "net-file-input");
    await until(() => $("net-facts").textContent.startsWith("mine.cgd:"), "the net");
    equal(lastNet().uploads["mine.cgd"], "text of mine.cgd", "the text");
    equal($("entry-choice").hidden, false, "the choice of the net");
    enter($("entry"), "1");
    await until(() => location.search.includes("entry=1"), "the second net");
    equal(lastNet().entry, 1, "the net in the file");
  },

  async net_is_found_by_the_connection_points_of_blocks() {
    $("blocks-wanted").value = "3, 4";
    $("blocks-form").requestSubmit();
    await until(() => $("found-nets").childElementCount, "the nets");
    equal($("found-note").textContent.startsWith("2 nets,"), true, "how many there are");
    equal($("found-nets").firstElementChild.title.includes("1 symmetry edge class,"), true, "one class");
    equal($("found-nets").lastElementChild.title.includes("2 symmetry edge classes,"), true, "two classes");
    equal($("found-note").textContent.includes("Not all nets could be searched"), true, "what is missing");
    $("found-nets").firstElementChild.click();
    await until(() => $("net-facts").textContent.startsWith("two:"), "the net");
    $("blocks-wanted").value = "7";
    $("blocks-form").requestSubmit();
    await until(() => $("found-note").textContent.startsWith("There is no such net."), "the answer");
    equal($("found-nets").childElementCount, 0, "no nets");
    $("linker-wanted").value = "L1";
    $("blocks-form").requestSubmit();
    await until(() => $("found-note").textContent.startsWith("With a linker, give the names"), "the advice");
  },

  async best_nets_for_blocks_open_with_them() {
    await open("one");
    upload("my node.xyz");
    await until(() => sessionStorage.getItem("uploads")?.includes("my node.xyz"), "the file");
    $("blocks-wanted").value = "N1, my node.xyz";
    $("linker-wanted").value = "L1";
    $("blocks-form").requestSubmit();
    await until(() => $("found-nets").childElementCount, "the nets");
    const { body } = requests.findLast(({ path }) => path.startsWith("/api/topologies/ranking"));
    equal(text([body.blocks, body.linker, body.periodicity]), '[["N1","my node.xyz"],"L1",null]', "what was asked for");
    equal(text(Object.keys(body.uploads)), '["my node.xyz"]', "the files");
    equal(text([...$("found-nets").children].map((net) => net.textContent)), '["two 0.04","one 1.50, atoms overlap"]', "the nets");
    equal($("found-nets").firstElementChild.title.includes("88 %"), true, "how close the atoms are");
    $("found-nets").firstElementChild.click();
    await until(() => $("net-facts").textContent.startsWith("two:"), "the net");
    await until(() => lastCode()?.topology === "two", "the choice");
    equal(text([lastCode().nodes, lastCode().edges]), '[{"0":"my node.xyz"},{"0-0":"L1"}]', "the blocks");
    $("blocks-wanted").value = "N9 N1";
    $("blocks-form").requestSubmit();
    await until(() => $("found-note").textContent === "The search failed.", "the reason");
    equal($("found-nets").childElementCount, 0, "no nets");
  },

  async nets_for_rods_and_sheets_open_with_their_linkers() {
    $("blocks-wanted").value = "R6";
    $("linker-wanted").value = "K4";
    $("blocks-form").requestSubmit();
    await until(() => $("found-nets").textContent === "layer 0.01", "the layer");
    $("found-nets").firstElementChild.click();
    await until(() => requests.some(({ path }) => path === "/api/code"), "the blocks on the layer");
    equal(text([lastCode().nodes, lastCode().edges]), '[{"0":"R6"},{"0-0":"K4"}]', "the rod and linker");
    $("blocks-wanted").value = "";
    $("linker-wanted").value = "K2";
    upload("sheet.xyz", "wanted-files-input");
    await until(() => $("blocks-wanted").value === "sheet.xyz", "the sheet with two arms");
    $("blocks-form").requestSubmit();
    await until(() => $("found-nets").textContent === "stack 0.01", "the stack");
    $("found-nets").firstElementChild.click();
    await until(() => lastCode().topology === "stack", "the blocks on the stack");
    equal(text([lastCode().nodes, lastCode().edges]), '[{"0":"sheet.xyz"},{"0-0":"K2"}]', "the sheet and pillar");
  },

  async nets_are_found_for_files_without_an_open_net() {
    $("blocks-wanted").value = "3 N1";
    upload("my node.xyz", "wanted-files-input");
    await until(() => $("blocks-wanted").value === "N1, my node.xyz", "the block among the others");
    upload("my linker.xyz", "wanted-files-input");
    await until(() => $("linker-wanted").value === "my linker.xyz", "the linker");
    equal(text(requests.filter(({ path, body }) => path === "/api/building-blocks" && body?.topology)), "[]", "no net was asked for");
    $("blocks-form").requestSubmit();
    await until(() => $("found-nets").childElementCount, "the nets");
    const { body } = requests.findLast(({ path }) => path.startsWith("/api/topologies/ranking"));
    equal(text([body.blocks, body.linker]), '[["N1","my node.xyz"],"my linker.xyz"]', "what was asked for");
    equal(body.uploads["my linker.xyz"], "text of my linker.xyz", "the file");
    $("found-nets").firstElementChild.click();
    await until(() => requests.some(({ path }) => path === "/api/code"), "the net");
    equal(text(lastCode().nodes), '{"0":"my node.xyz"}', "the block on it");
    upload("another.xyz", "wanted-files-input");
    await until(() => $("blocks").textContent.includes("another.xyz"), "the block in the list of the open net");
    uploadText("large.xyz", "x".repeat(2 ** 21), "wanted-files-input");
    await until(() => $("found-note").textContent.startsWith("large.xyz is larger than"), "what is wrong");
  },

  async pasted_net_goes_away_when_it_is_open() {
    $("net-paste").click();
    $("net-text").value = "CRYSTAL";
    $("net-text-form").requestSubmit();
    await until(() => $("net-facts").textContent.startsWith("pasted.cgd:"), "the net");
    equal(lastNet().uploads["pasted.cgd"], "CRYSTAL", "the text");
    equal($("net-text-form").hidden, true, "end of the form");
  },

  async number_of_copies_is_asked_for() {
    held = /mine\.cgd$/;
    upload("mine.cgd", "net-file-input");
    const first = await requested(/mine\.cgd$/);
    held = /^$/;
    first.answer({ error: "Choose how many are meant.", choices: { copies: [3, 5] } }, 400);
    await until(() => !$("copies-choice").hidden, "the question");
    equal($("net-message").textContent, "Choose how many are meant.", "the message");
    enter($("copies"), "5");
    await until(() => !$("net-details").hidden, "the net");
    equal(lastNet().copies, 5, "the number");
    enter($("copies"), "3");
    await until(() => location.search.includes("copies=3"), "the other number");
  },

  async mirror_image_of_a_block_is_used() {
    await open("one");
    row("N1").click();
    await until(() => isShown("block"), "the block");
    $("mirror-image").click();
    equal(chosenFor("node-0"), "N1 (mirror image)", "the block");
    equal(row("N1").checked, true, "its row in the list");
    equal(lastCode().nodes[0], "N1 (mirror image)", "the block in the code");
    await until(() => $("caption").textContent.startsWith("N1 (mirror image)"), "the mirror image in the view");
    $("mirror-image").click();
    equal(chosenFor("node-0"), "N1", "the block after going back");
  },

  async block_of_one_slot_can_be_turned() {
    await open("one");
    row("N1").click();
    equal($("turn-choice").hidden, true, "absence of turns for a type");
    enter($("scope"), "0");
    await until(() => !$("turn-on").disabled, "the turns");
    $("turn-on").click();
    $("turn-on").click();
    equal($("turn").textContent, "Turn: 2 of 3", "the turn");
    equal(text(lastCode().turns), '{"0":[1,2,0]}', "the turn in the code");
    equal(location.search.includes("turn.0=1.2.0"), true, "the turn in the address");
    row("N2").click();
    equal(text(lastCode().turns), "{}", "the turn of another block");
  },

  async options_are_sent_only_when_changed() {
    await open("one");
    equal($("gap-choice").hidden, true, "absence of a gap in a net");
    equal("accuracy" in lastCode(), false, "a default in the code");
    enter($("accuracy"), "8");
    equal([$("settle").checked, "settle" in lastCode()].join(), "true,false", "blocks that settle");
    $("settle").click();
    equal([lastCode().settle, location.search.endsWith("&settle=false")].join(), "false,true", "blocks that stay");
    $("settle").click();
    equal("settle" in lastCode(), false, "blocks that settle again");
    $("symmetrize").click();
    equal([lastCode().symmetrize, location.search.endsWith("&symmetrize=true")].join(), "true,true", "exact blocks");
    $("symmetrize").click();
    equal("symmetrize" in lastCode(), false, "blocks as they are");
    $("optimize").click();
    equal([lastCode().accuracy, lastCode().optimize_orientation].join(), "8,false", "the options");
    equal([$("settle").disabled, $("settle").checked].join(), "true,false", "blocks that cannot settle");
    await open("layer");
    equal($("gap-choice").hidden, false, "the gap of a layer");
    equal($("accuracy").value, "6", "the accuracy for another net");
    enter($("gap"), "4.5");
    enter($("enlarge"), "800");
    equal(lastCode().gap, 4.5, "the gap");
    row("R3").click();
    equal($("fit-options").hidden, true, "absence of these options for rods");
    equal("gap" in lastCode(), false, "the gap for rods");
    equal([$("enlarge-choice").hidden, lastCode().max_enlarged_atoms].join(), "false,800", "the largest cell for rods");
    enter($("enlarge"), "0");
    equal(location.search.includes("max_enlarged_atoms=0"), true, "the option for rods in the address");
  },

  async strain_of_the_bonds_is_told() {
    await open("one");
    row("N1").click();
    held = /builds$/;
    const tell = async (more) => {
      const { length } = requests;
      $("build").click();
      const build = await until(() => requests.slice(length).find((r) => r.path === "/api/builds"), "a build");
      build.begin();
      build.line({ ...describeResult("a"), ...more });
      build.end();
      await until(() => !$("build").disabled, "the end of the build");
      return $("facts").textContent.split("Strain per bond")[1];
    };
    equal(await tell({ settled: true, settled_symmetry: "Im-3m", joint_strain: 0.004, joint_strain_before: 2.561 }),
      "0.00, and 2.56 before the blocks settled", "blocks that settled");
    equal($("strain-hint").hidden, false, "the explanation");
    equal(await tell({ joint_strain: 0.012, joint_strain_before: 0.012 }), "0.01, the blocks stayed in their places", "blocks that stayed");
    equal(await tell({ joint_strain: null, joint_strain_before: null }), "not known with open ends, the blocks stayed in their places", "open ends");
    equal($("strain-hint").hidden, true, "absence of the explanation");
  },

  async address_keeps_slots_turns_and_options() {
    const address = "?net=one&cells=1x1x2&node.0=N1&edge.-1=L1&edge.-2=L2&slot.1=N2+%28mirror+image%29&slot.4=&turn.0=2.0.1&accuracy=9&settle=false&symmetrize=true";
    history.pushState(null, "", address);
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("net-facts").textContent.startsWith("one:"), "the net");
    equal($("net-message").textContent, "", "the message");
    equal(location.search, address, "the address");
    const { nodes, edges, slots, turns, accuracy, settle } = lastCode();
    equal(
      text([nodes, edges, slots, turns, accuracy, settle]),
      '[{"0":"N1"},{"-1":"L1","-2":"L2"},{"1":"N2 (mirror image)","4":""},{"0":[2,0,1]},9,false]',
      "the selection",
    );
  },

  async examples_need_their_blocks() {
    await until(() => $("net-count").textContent, "the start");
    equal($("examples").hidden, true, "absence of examples whose blocks are not there");
  },

  async results_of_other_selections_keep_their_names() {
    await open("one");
    row("N1").click();
    held = /builds/;
    $("build").click();
    const build = await requested(/builds/);
    equal(build.body.taken.join(), "", "names at first");
    build.begin();
    build.line(describeResult("one-N1"));
    build.end();
    await until(() => !$("build").disabled, "the end of the build");
    equal(lastCode().taken.join(), "", "the own name");
    enter($("accuracy"), "8");
    equal(lastCode().taken.join(), "one-N1", "the name of the other");
  },

  async contacts_of_ordinary_blocks_are_shown_when_known() {
    await open("one");
    row("N1").click();
    held = /builds/;
    $("build").click();
    const build = await requested(/builds/);
    build.begin();
    build.line({ ...describeResult("one-N1"), min_contact: 0.5, overlaps: true, mirrored: ["N1"] });
    build.end();
    await until(() => !$("result").hidden, "the result");
    equal($("facts").textContent.includes("50% of the van der Waals distance, so atoms overlap"), true, "the contact");
    equal($("facts").textContent.includes("of N1"), true, "the mirror image");
  },

  async several_blocks_make_many_structures() {
    await open("one");
    row("N1").click();
    area("many").click();
    equal(row("N1").checked, true, "the block of the single structure");
    $("filter").value = "N";
    $("tick-good").click();
    equal(chosenFor("node-0"), "N1 and 2 more", "the nodes");
    $("slot-edge-0-0").click();
    row("L1").click();
    equal(chosenFor("edge-0-0"), "no linker and 1 more", "the edges");
    equal($("build").textContent, "Build 6 structures", "the number");
    equal(location.search.includes("node.0=N1&node.0=N2&node.0=N3&edge.0-0=&edge.0-0=L1"), true, "the address");
    const code = requests.findLast((r) => r.path === "/api/batches/code").body;
    equal(text([code.nodes, code.edges]), '[{"0":["N1","N2","N3"]},{"0-0":["","L1"]}]', "the selection");
    area("one").click();
    equal([chosenFor("node-0"), chosenFor("edge-0-0")].join(), "N1,no linker", "the single structure");
    equal(text([lastCode().nodes, lastCode().edges]), '[{"0":"N1"},{}]', "its selection");
    area("many").click();
    $("slot-node-0").click();
    $("tick-none").click();
    equal(chosenFor("node-0"), "choose", "the nodes without a block");
  },

  async address_keeps_several_blocks() {
    const address = "?net=one&area=many&node.0=N2&edge.-1=&edge.-2=L2&node.0=N1&edge.-1=L1";
    history.pushState(null, "", address);
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("net-facts").textContent.startsWith("one:"), "the net");
    equal([chosenFor("node-0"), chosenFor("edge--1"), chosenFor("edge--2")].join(), "N2 and 1 more,no linker and 1 more,L2", "the blocks");
    enter(document.querySelector("#cells input"), "2");
    await until(() => $("net-facts").textContent.includes("4 nodes"), "the larger net");
    equal($("build").textContent, "Build 4 structures", "the number for more cells");
  },

  async table_of_many_structures_can_be_sorted_and_filtered() {
    await open("one");
    row("N1").click();
    area("many").click();
    row("N2").click();
    row("N3").click();
    held = /batches/;
    $("build").click();
    const start = await requested(/batches$/);
    equal(text(start.body.nodes), '{"0":["N1","N2","N3"]}', "the order");
    start.answer({ id: "x" });
    const batch = await requested(/batches\/x$/);
    batch.begin();
    batch.line({
      id: "x", order: start.body, places: [["nodes", "0"]], labels: { N1: "N1", N2: "N2", N3: "N3" },
      combinations: [["one_N1", "N1"], ["one_N2", "N2"], ["one_N3", "N3"]],
    });
    const usual = { formula: "C", n_atoms: 1, max_joint_length: 1.5, min_contact: 0.9, density: 1, warnings: [] };
    batch.line({ number: 2, error: "It does not fit." });
    await until(() => $("batch-rows").childElementCount, "a row without numbers");
    batch.line({ number: 1, ...usual, max_rmsd: 0.2 });
    const names = () => [...document.querySelectorAll("#batch-rows tr")].map((each) => each.title).join();
    await until(() => names() === "one_N1,one_N2", "the first rows");
    equal($("build").disabled, true, "rest of the button");
    equal($("batch-status").textContent.startsWith("2 of 3 done, 1 failed"), true, "the state");
    const [failed] = document.querySelectorAll('[title="one_N2"]');
    equal(failed.childElementCount, $("batch-titles").childElementCount, "cells of a row that came first");
    batch.line({ number: 3, ...usual, max_rmsd: 0.1, min_contact: 0.5, overlaps: true, warnings: ["Atoms overlap."] });
    batch.line({ end: "" });
    batch.end();
    await until(() => !$("build").disabled, "the end");
    equal(document.querySelector("#batch-rows .problem").textContent, "", "no problem of the first");
    equal($("batch-rows").textContent.includes("It does not fit."), true, "the reason");
    await until(() => $("batch-rows").textContent.includes("Atoms overlap."), "the overlap");
    equal(document.querySelector('[title="one_N3"] .problem').textContent, "Atoms overlap.", "the warning, once");
    document.querySelector('[data-key="max_rmsd"] button').click();
    equal(names(), "one_N3,one_N1,one_N2", "the rows by RMSD");
    document.querySelector('[data-key="max_rmsd"] button').click();
    equal(names(), "one_N1,one_N3,one_N2", "the rows the other way round");
    const contact = document.querySelector('[aria-label="Contact at least"]');
    contact.value = "75";
    contact.dispatchEvent(new Event("input"));
    await until(() => names() === "one_N1", "the rows without contacts");
    equal($("batch-hidden").textContent, "2 rows not shown.", "note about the others");

    document.querySelector("#batch-rows input").click();
    (await requested(/batches\/x\/1$/)).answer(describeResult("one_N1"));
    await until(() => isShown("framework"), "the structure");
    equal($("outdated").hidden, true, "absence of a note about changes");
    $("adopt").click();
    await until(() => area("one").ariaPressed === "true" && isShown("framework"), "the single structure");
    equal(chosenFor("node-0"), "N1", "its block");
    equal($("outdated").hidden, true, "that nothing is to be built again");
    area("many").click();
    equal(chosenFor("node-0"), "N1 and 2 more", "the ticked blocks");
  },

  async bonds_of_a_crystal_are_cut_by_kind() {
    area("crystal").click();
    equal([$("setup").hidden, $("crystal").hidden, location.search].join(), "true,false,?area=crystal", "the area");
    way("hand").click();
    upload("ring.cif", "crystal-file");
    await until(() => $("bond-kinds").childElementCount === 2, "the bonds");
    equal($("cut").disabled, true, "rest of the button without bonds");
    const [box] = document.querySelectorAll("#bond-kinds input");
    box.click();
    equal($("cut").textContent, "Cut 2 bonds", "the button");
    held = /blocks$/;
    $("cut").click();
    const old = await requested(/crystals.blocks$/);
    equal(text(old.body.cuts), "[[0,1],[2,3]]", "the bonds");
    box.click();
    equal(old.signal.aborted, true, "end of the request for other bonds");
    document.querySelectorAll("#bond-kinds input")[1].click();
    held = /^$/;
    $("cut").click();
    await until(() => $("unit-list").childElementCount === 2, "the units");
    equal($("cut").disabled, false, "readiness for other bonds");
    equal(document.querySelector("#unit-list label").textContent, "C6Block with 3 connection points, 2 per cell", "a unit");
    await until(() => $("code").textContent === "code for ring.cif", "the code");
    box.click();
    equal($("unit-list").childElementCount, 0, "number of units after a change");
    await until(() => $("code-panel").hidden, "the end of the code");
  },

  async blocks_from_a_crystal_are_used() {
    await open("one");
    area("crystal").click();
    way("hand").click();
    upload("ring.cif", "crystal-file");
    await until(() => $("bond-kinds").childElementCount, "the bonds");
    document.querySelector("#bond-kinds input").click();
    $("cut").click();
    await until(() => $("unit-list").childElementCount, "the units");
    const [name] = document.querySelectorAll("#unit-list .row input");
    equal(name.value, "ring-C6", "the usual name");
    enter(name, "a/b");
    equal(name.value, "a_b", "a name for a file");
    const [use, water] = document.querySelectorAll("#unit-list .row button:last-child");
    equal(water.disabled, true, "rest of the button for a molecule");
    use.click();
    await until(() => $("units-done").textContent.startsWith("a_b.xyz is now"), "the end");
    equal(requests.findLast((r) => r.path === "/api/building-blocks").body.text, "text of C6", "the file");
    area("one").click();
    row("a_b.xyz").click();
    equal(chosenFor("node-0"), "a_b.xyz", "the block");
    equal(lastCode().nodes[0], "a_b.xyz", "the block in the code");
  },

  async latest_crystal_wins_and_returns() {
    area("crystal").click();
    way("hand").click();
    held = /crystals$/;
    upload("slow.cif", "crystal-file");
    const slow = await requested(/crystals$/);
    // It is no reason to open an older one again.
    area("one").click();
    area("crystal").click();
    equal(slow.signal.aborted, false, "end of the reading");
    held = /^$/;
    upload("quick.cif", "crystal-file");
    await until(() => $("crystal-facts").textContent.startsWith("quick:"), "the second file");
    equal(slow.signal.aborted, true, "end of the first request");
    document.querySelector("#bond-kinds input").click();
    const { filename, cuts } = JSON.parse(sessionStorage.getItem("crystal"));
    equal(text([filename, cuts]), '["quick.cif",[[0,1],[2,3]]]', "what a reload finds");
  },

  async crystal_is_taken_apart_and_then_proven() {
    area("crystal").click();
    held = /decompositions$/;
    upload("ring.cif", "crystal-file");
    const { begin, line, end } = await requested(/decompositions$/);
    equal([lastParts().body.convention, lastParts().body.ambiguous, "seconds" in lastParts().body].join(), "blocks,raise,false", "the wishes");
    begin();
    line(describeParts({ filename: "ring.cif" }));
    await until(() => $("found-units").childElementCount === 2, "the units");
    equal($("apart-nets").textContent, "one (proven)2 nodes and 3 edges per cell; also called uno.", "the net");
    equal($("contents").textContent, "Framework: C3In the pores: 2 H2OWater", "what else is there");
    equal($("found-units").querySelectorAll("label .detail")[2].textContent, "<b>new</b>", "text from the server");
    equal([$("proof").hidden, $("save-parts").disabled, $("apart-cancel").hidden].join(), "true,true,false", "the proof");
    equal(isShown("crystal"), true, "the crystal in the 3D view");
    line({ proof: PROOF });
    await until(() => !$("proof").hidden, "the proof");
    equal($("conclusion").textContent, "All is right.", "the headline");
    equal([...$("checks").children].map((item) => item.textContent).join("|"), "Laid backFine.|Another check (started from the places in the crystal)Far, but told why.", "the checks");
    line(REST);
    end();
    await until(() => $("apart-cancel").hidden, "the end");
    equal($("save-parts").disabled, false, "readiness of the archive");
    equal($("other-nets").querySelector("dl").textContent, "Every branch pointNo net here", "the other conventions");
    document.querySelector("#found-units input").click();
    equal($("caption").textContent, "node1 = N1, C2. Pink: the 3 connection points.", "the unit alone");
    await until(() => $("code").textContent === "parts of ring.cif {}", "the code");
  },

  async refused_crystal_is_taken_on_request() {
    area("crystal").click();
    held = /decompositions$/;
    upload("ring.cif", "crystal-file");
    const refused = await requested(/decompositions$/);
    refused.begin();
    refused.line({ error: "The file leaves it open.", choices: { ambiguous: "accept" } });
    refused.end();
    const buttons = () => [...$("ways-out").children];
    await until(() => buttons().length === 2, "the ways out");
    equal($("apart-message").textContent, "The file leaves it open.", "the reason");
    buttons()[0].click();
    equal([buttons().length, $("ambiguous").checked, lastParts().body.ambiguous].join(), "0,true,accept", "the request");
    const { begin, line } = lastParts();
    begin();
    line({ ...describeParts({ filename: "ring.cif" }), doubts: ["O or N"] });
    await until(() => !$("doubts").hidden, "the doubts");
    equal($("doubts").querySelector("ul").textContent, "O or N", "the list of doubts");
    // The next crystal has to be asked about again.
    upload("next.cif", "crystal-file");
    await until(() => lastParts().body.filename === "next.cif", "the next crystal");
    equal([$("doubts").hidden, lastParts().body.ambiguous].join(), "true,raise", "the wish for the next one");
    lastParts().begin();
    lastParts().line({ error: "It consists of molecules.", choices: {} });
    lastParts().end();
    await until(() => buttons().length === 1, "the other way");
    held = /^$/;
    buttons()[0].click();
    await until(() => $("bond-kinds").childElementCount === 2, "the bonds");
    equal(requests.findLast((r) => r.path === "/api/crystals").body.filename, "next.cif", "the same file");
  },

  async proof_can_be_stopped_and_taken_up() {
    area("crystal").click();
    held = /decompositions$/;
    upload("ring.cif", "crystal-file");
    const first = await requested(/decompositions$/);
    first.begin();
    first.line(describeParts({ filename: "ring.cif" }));
    await until(() => $("found-units").childElementCount === 2, "the units");
    $("apart-cancel").click();
    await until(() => !$("more-time-choice").hidden, "the end");
    equal([first.signal.aborted, $("found-units").childElementCount, $("more-time").textContent].join(), "true,2,Compare it", "what stays");
    const [, exchange] = document.querySelectorAll("#found-units select");
    enter(exchange, "L2");
    $("more-time").click();
    const { begin, line, end } = lastParts();
    begin();
    line(describeParts({ filename: "ring.cif" }));
    line({ proof: { ...PROOF, is_cut: true, more_seconds: 120 } });
    line(REST);
    end();
    await until(() => !$("more-time-choice").hidden, "the offer");
    equal($("more-time").textContent, "Search for up to 120 s", "the offer");
    equal([exchange.isConnected, exchange.value].join(), "true,L2", "the exchange that was chosen");
    $("more-time").click();
    equal(lastParts().body.seconds, 120, "the time");
  },

  async parts_of_a_crystal_are_exchanged_and_used() {
    area("crystal").click();
    upload("ring.cif", "crystal-file");
    await until(() => !$("save-parts").disabled, "the parts");
    const [, exchange] = document.querySelectorAll("#found-units select");
    equal([...exchange.options].map((option) => option.value).join(), ",L1,L2,P2", "the linkers to choose from");
    equal($("rebuild").hidden, true, "that nothing is to be built");
    enter(exchange, "L2");
    await until(() => $("code").textContent === 'parts of ring.cif {"linker1":"L2"}', "the code");
    held = /builds$/;
    $("rebuild-start").click();
    const { body, begin, line, end } = await requested(/decompositions.builds$/);
    equal(text([body.blocks, body.net, body.framework]), '[{"linker1":"L2"},"crystal",null]', "the order");
    equal($("rebuild-framework-choice").hidden, true, "that there is only one framework");
    begin();
    line(describeResult("ring-L2"));
    end();
    await until(() => $("result-title").textContent === "Built: ring-L2", "the result");
    equal([isShown("framework"), $("outdated").hidden, $("adopt").hidden].join(), "true,true,true", "the view");
    enter(exchange, "");
    $("to-one").click();
    await until(() => $("net-facts").textContent.startsWith("one:"), "the net");
    equal(location.search, "?net=one&node.0=N1&edge.0-0=ring-linker1.xyz", "the address");
    equal([lastCode().nodes[0], $("result").hidden].join(), "N1,true", "the other page");
    area("crystal").click();
    equal($("result-title").textContent, "Built: ring-L2", "the result that is still there");
    held = /decompositions$/;
    upload("next.cif", "crystal-file");
    await until(() => $("result").hidden, "the end of the result");
    equal($("found-units").childElementCount, 0, "number of units of the last crystal");
  },

  async own_net_keeps_the_shape_and_the_linker_class() {
    area("crystal").click();
    held = /decompositions$/;
    upload("ring.cif", "crystal-file");
    const { begin, line, end } = await requested(/decompositions$/);
    begin();
    const selection = {
      topology: "ring.cgd", net_text: "CRYSTAL",
      nodes: { 0: 0 }, edges: { "-2": 1 },
    };
    line({ ...describeParts({ filename: "ring.cif" }), selection });
    line({ proof: PROOF });
    line(REST);
    end();
    await until(() => !$("save-parts").disabled, "the parts");
    $("to-one").click();
    await until(() => location.search.includes("net=ring.cgd"), "the net");
    equal(lastCode().nodes[0], "ring-node1.xyz", "the actual node");
    equal(lastCode().edges["-2"], "ring-linker1.xyz", "the linker class");
  },

  async sheets_of_a_crystal_keep_their_number() {
    area("crystal").click();
    held = /decompositions$/;
    upload("ring.cif", "crystal-file");
    const { begin, line, end } = await requested(/decompositions$/);
    begin();
    line({ ...describeParts({ filename: "ring.cif" }), selection: { topology: "stack", sheets: 2, nodes: { 0: 0 }, edges: {} } });
    line({ proof: PROOF });
    line(REST);
    end();
    await until(() => !$("save-parts").disabled, "the parts");
    $("to-one").click();
    await until(() => location.search.includes("net=stack"), "the net");
    equal(location.search.includes("sheets=2"), true, "that there are two kinds of sheets");
    equal([$("sheets-choice").hidden, $("sheets").value].join(), "false,2", "the choice");
  },

  async blocks_that_suit_the_place_of_a_unit_are_found() {
    area("crystal").click();
    upload("ring.cif", "crystal-file");
    await until(() => !$("save-parts").disabled, "the parts");
    const [other, list] = document.querySelectorAll("#found-units select");
    const [, search] = document.querySelectorAll("#found-units select + button");
    const note = () => $("found-units").lastElementChild.lastElementChild.textContent;
    const groups = () => [...list.querySelectorAll("optgroup")].map(({ label, children }) => `${label}: ${[...children].map(({ textContent }) => textContent).join("; ")}`).join(" | ");
    const fit = (name, more) => ({ name, bend: 2.4, size: 1.5, has_same_ends: true, is_built: false, strain: null, doubts: [], refusal: "", ...more });
    held = /ranking$/;
    equal(search.textContent, "Find the best", "the button");
    search.click();
    const first = await requested(/decompositions.ranking$/);
    equal(text([first.body.unit, first.body.candidates, first.body.blocks]), '["linker1",["L1","L2","P2"],{}]', "the order");
    first.begin();
    first.line({ fits: [fit("L2"), fit("L1", { bend: 31, has_same_ends: false })] });
    await until(() => note().includes("0 so far"), "the progress");
    equal([search.textContent, groups()].join(), "Stop,", "a list that nobody disturbs");
    first.line({ fits: [fit("L2", { is_built: true, strain: 0.04 }), fit("L1", { refusal: "too short" })] });
    first.end();
    await until(() => search.textContent === "Find the best", "the end");
    equal(note(), "1 of the 2 that were tried fit. The list has the best first.", "the result");
    equal(groups().replaceAll(/ \([^)]*\)/g, ""), "Fit in the crystal: L2, strain 0.04 | Cannot be built: L1 | Not compared: P2", "the groups");
    enter(list, "L1");
    equal(note(), "L1 is 1.50 times as large as linker1, and its bonds deviate from those by up to 2°. Too short", "what is known of a block");
    // What is left, if the search is stopped, is what was known until then.
    enter(list, "");
    search.click();
    const second = await requested(/decompositions.ranking$/);
    second.begin();
    second.line({ fits: [fit("L1", { bend: 31, has_same_ends: false })] });
    await until(() => note().includes("so far"), "the progress");
    search.click();
    await until(() => note().startsWith("Stopped."), "the end");
    equal([second.signal.aborted, list.querySelector("optgroup").children[0].textContent.replace(/ \([^)]*\)/, "")].join(), "true,L1, bonds 31° off, ends in other elements", "what stays");
    // With another node, other linkers may fit.
    enter(other, other.options[1].value);
    equal([groups(), note()].join(), ",", "that everything is open again");
    search.click();
    const third = await requested(/decompositions.ranking$/);
    equal(text(third.body.blocks), text({ node1: other.value }), "the other exchange");
    third.begin();
    third.line({ error: "This crystal has no room." });
    third.end();
    await until(() => note() === "This crystal has no room.", "the reason");
  },

  async units_of_a_crystal_are_left_out() {
    const orders = () => requests.filter(({ path }) => /decompositions.builds$/.test(path)).map(({ body }) => body);
    const left = () => [...document.querySelectorAll("#lacking li")].map((row) => row.firstChild.textContent).join();
    const build = async (slots) => {
      const n = orders().length;
      held = /builds$/;
      $("rebuild-start").click();
      const { begin, line, end } = await until(() => orders().length > n
        && requests.findLast(({ path }) => /decompositions.builds$/.test(path)), "the build");
      begin();
      line({ ...describeResult(`ring-${n}`), slots, owners: slots.map(({ slot }) => slot) });
      end();
      await until(() => $("result-title").textContent === `Built: ring-${n}`, "the result");
    };
    area("crystal").click();
    upload("ring.cif", "crystal-file");
    await until(() => !$("save-parts").disabled, "the parts");
    equal([$("rebuild").hidden, $("lack-cap-choice").hidden, $("picked").hidden].join(), "true,true,true", "nothing yet");
    enter(document.querySelector("#more-cells input"), "2");
    equal([$("rebuild").hidden, $("rebuild-hint").textContent].join(), "false,2 × 1 × 1 cells.", "the larger cell");
    equal([...$("lack-unit").options].map(({ value }) => value).join(), "node1,linker1", "the units");
    enter($("lack-unit"), "linker1");
    enter($("lack-amount"), "0");
    $("lack").click();
    equal([$("lack-message").textContent, left()].join("|"), "Take out more than 0 and at most 100%.|", "no such amount");
    enter($("lack-amount"), "25");
    $("lack").click();
    equal(left(), "25% of linker1", "what is out");
    $("lack-seed-next").click();
    enter($("lack-metal-cap"), "F");
    const slots = [{ slot: 0, type: 0, block: "node1", unit: "node1" }, { slot: 7, type: -1, block: "L", unit: "linker1" }];
    await build(slots);
    const { supercell, drawn, removed, seed, cap, metal_cap: metalCap } = orders().at(-1);
    equal(text([supercell, drawn, removed, seed, cap, metalCap]), '["2x1x1",{"linker1":"25%"},[],2,"H","F"]', "the order");
    const pick = (slot) => [...document.querySelectorAll("#slot-rows button")].find((each) => each.textContent === slot).click();
    $("numbers").open = true;
    await until(() => $("slot-rows").childElementCount, "the slots");
    pick("7");
    equal([$("picked").hidden, $("picked-name").textContent].join(), "false,Linker1 at slot 7", "the unit that was clicked");
    $("lack-one").click();
    equal([left(), $("lack-one").textContent].join("|"), "25% of linker1,Linker1 at slot 7|Put it back", "one more");
    await build(slots);
    equal(text(orders().at(-1).removed), "[7]", "the slot");
    document.querySelector("#lacking button").click();
    equal(left(), "Linker1 at slot 7", "what is left after putting back");
    enter(document.querySelectorAll("#more-cells input")[1], "3");
    equal([left(), $("picked").hidden].join(), ",true", "that slots have other numbers in another cell");
    pick("7");
    equal([$("picked").hidden, $("lack-message").textContent].join(),
      "true,The blocks have other numbers now. Build it again first.", "a click on the old structure");
    upload("next.cif", "crystal-file");
    await until(() => !$("save-parts").disabled && $("apart-facts").textContent.startsWith("next"), "the next crystal");
    equal([$("rebuild").hidden, document.querySelector("#more-cells input").value].join(), "true,1", "a new start");
  },

  async one_or_all_frameworks_are_built() {
    area("crystal").click();
    held = /decompositions$/;
    const open_ = async (filename) => {
      upload(filename, "crystal-file");
      const { begin, line, end } = await until(
        () => requests.findLast(({ path, body }) => /decompositions$/.test(path) && body.filename === filename), "the crystal");
      const answer = describeParts({ filename });
      begin();
      line({ ...answer, n_frameworks: 2, nets: [...answer.nets, ...answer.nets] });
      line({ proof: PROOF });
      line(REST);
      end();
      await until(() => !$("save-parts").disabled, "the parts");
      enter(document.querySelectorAll("#found-units select")[1], "L2");
    };
    await open_("woven.cif");
    const [which, shape] = [$("rebuild-framework"), $("rebuild-net")];
    equal([$("rebuild-framework-choice").hidden, which.value].join(), "false,", "all of them");
    enter(shape, "ideal");
    equal([which.value, which.options[0].disabled].join(), "0,true", "the first one on a regular net");
    enter(shape, "crystal");
    equal([which.value, which.options[0].disabled].join(), ",false", "all of them again");
    enter(which, "1");
    enter(shape, "ideal");
    enter(shape, "crystal");
    equal(which.value, "1", "the one that somebody chose");
    await open_("other.cif");
    equal(which.value, "", "all of the next crystal");
  },

  async a_net_without_a_name_has_a_regular_shape_and_a_chain_has_none() {
    area("crystal").click();
    held = /decompositions$/;
    for (const [filename, periodicity, isMissing] of [["net.cif", 3, false], ["layer.cif", 2, false], ["chain.cif", 1, true]]) {
      upload(filename, "crystal-file");
      const { begin, line, end } = await until(
        () => requests.findLast(({ path, body }) => /decompositions$/.test(path) && body.filename === filename), "the crystal");
      const answer = describeParts({ filename });
      begin();
      line({ ...answer, nets: [{ ...answer.nets[0], names: [], periodicity }] });
      line({ proof: PROOF });
      line(REST);
      end();
      await until(() => !$("save-parts").disabled, "the parts");
      equal($("rebuild-net").options[1].disabled, isMissing, filename);
    }
  },

  async own_net_is_told_which_one_it_is() {
    const said = () => $("net-identity").textContent;
    await open("one");
    equal($("net-identity").hidden, true, "silence about a known net");
    held = /identity/;
    upload("own.cgd", "net-file-input");
    await until(() => said() === "Comparing it with the known nets…", "the start");
    equal($("net-facts").textContent.startsWith("own.cgd:"), true, "the net that is open already");
    row("N1").click();
    const first = await requested(/identity/);
    const answer = (request, pieces, rcsr = true) => { request.begin(); request.line({ pieces, rcsr }); request.end(); };
    enter(document.querySelector("#cells input"), "2");
    await until(() => first.signal.aborted, "the larger cell");
    const second = await until(() => requests.findLast((r) => /identity/.test(r.path) && r !== first), "the next request");
    equal(second.body.supercell, "1x1x1", "the cell that is compared");
    answer(second, [{ count: 2, names: ["one", "one-b"], undecided: [] }, { count: 1, names: [], undecided: [] }], false);
    await until(() => said().startsWith("It consists of 3 separate nets. 2 of them are the net one. 1 of them is none"), "the answer");
    equal(said().endsWith("The nets of RCSR are not available, so they were not compared."), true, "what is missing");
    const n = requests.filter((r) => /identity/.test(r.path)).length;
    enter(document.querySelector("#cells input"), "1");
    await until(() => $("net-facts").textContent.includes(" 2 nodes"), "the smaller cell");
    equal(said().startsWith("It consists of 3"), true, "the answer that is kept");
    equal(requests.filter((r) => /identity/.test(r.path)).length, n, "number of comparisons");
    $("net-identity").querySelector("button").click();
    await until(() => $("net-facts").textContent.startsWith("one:"), "the known net");
    equal($("net-identity").hidden, true, "silence about it");
  },

  async a_linker_is_taken_out_and_put_back() {
    await open("one");
    $("slot-edge-0-0").click();
    enter($("scope"), "3");
    equal($("take-out").hidden, true, "absence of the button without a linker");
    enter($("scope"), "");
    row("L1").click();
    equal($("take-out").hidden, true, "absence of the button for a type");
    enter($("scope"), "3");
    $("take-out").click();
    equal(text([lastCode().removed, lastCode().cap]), '[[3],"H"]', "what is out");
    equal(location.search.endsWith("edge.0-0=L1&removed=3"), true, "the slot in the address");
    equal($("slot-edge-0-0").textContent.includes("1 taken out"), true, "note at the type");
    equal(isShown("net"), true, "view of the net");
    equal($("take-out").textContent, "Put it back", "the button");
    equal($("scope").selectedOptions[0].textContent, "only slot 3: taken out", "the slot in the list");
    equal($("blocks").querySelector(":checked"), null, "the block that is marked in the list");
    equal($("blocks").textContent.startsWith("Taken out"), true, "what the list says instead");
    $("take-out").click();
    equal(text([lastCode().removed, lastCode().cap]), "[null,null]", "what is out in the end");
    equal($("blocks").querySelector(":checked").parentElement.textContent, "As the rest of its type: L1", "the mark");
    enter($("cap"), "F");
    $("take-out").click();
    equal(lastCode().cap, "F", "the cap");
    row("L2").click();
    equal(text([lastCode().removed, lastCode().slots]), '[null,{"3":"L2"}]', "a slot that gets another block");
  },

  async chance_takes_linkers_out() {
    await open("one");
    equal(options("draw-type").join(), "node 0", "what can be drawn without linkers");
    equal([$("draw-hint").hidden, options("draw-unit").join()].join(), "false,% of nodes,nodes", "the words for nodes");
    $("slot-edge-0-0").click();
    row("L1").click();
    enter($("draw-amount"), "0");
    $("draw").click();
    equal($("cap-message").textContent.startsWith("Take out more than 0"), true, "the message");
    enter($("draw-amount"), "1");
    $("draw").click();
    await until(() => $("defects-problem").textContent === "This takes nothing out.", "the warning");
    enter($("draw-amount"), "12.5");
    $("draw").click();
    await until(() => $("defects-problem").textContent === "", "the end of the warning");
    equal(text([lastCode().drawn, lastCode().seed]), '[{"0-0":"12.5%"},1]', "the order");
    await until(() => $("taken-out").textContent.includes("1 of 3 linkers of edge 0-0, 12.5%"), "the number");
    await until(() => $("slot-edge-0-0").textContent.includes("1 taken out"), "the note at the type");
    enter($("scope"), "2");
    equal([$("take-out").disabled, $("take-out").textContent].join(), "true,Is out", "the button for its slot");
    $("seed-next").click();
    equal(lastCode().seed, 2, "the next seed");
    enter($("seed"), "77");
    equal(location.search.endsWith("drawn.0-0=12.5%25&seed=77"), true, "the seed in the address");
    enter($("draw-unit"), "");
    $("draw").click();
    equal($("cap-message").textContent.startsWith("Take out a whole number"), true, "the message for numbers");
    enter($("draw-amount"), "2");
    $("draw").click();
    equal(text(lastCode().drawn), '{"0-0":"2"}', "the number that is sent");
    enter($("scope"), "");
    document.querySelector('#blocks input[value=""]').click();
    equal(lastCode().drawn, undefined, "what is out without linkers");
  },

  async chance_takes_nodes_out() {
    await open("one");
    $("slot-edge-0-0").click();
    row("L1").click();
    equal(options("draw-type").join(), "edge 0-0,node 0", "what can be drawn");
    equal(options("draw-unit").join(), "% of linkers,linkers", "the words for linkers");
    enter($("draw-type"), "0");
    equal(options("draw-unit").join(), "% of nodes,nodes", "the words for nodes");
    enter($("draw-amount"), "0");
    $("draw").click();
    equal($("cap-message").textContent, "Take out more than 0 and at most 100% of the nodes.", "the message");
    enter($("draw-amount"), "50");
    $("draw").click();
    equal(text(lastCode().drawn), '{"0":"50%"}', "the order");
    await until(() => $("taken-out").textContent.includes("1 of 3 nodes of type 0, 50%"), "the number");
    equal(location.search.endsWith("drawn.0=50%25"), true, "the address");
    enter(document.querySelector("#cells input"), "2");
    await until(() => $("net-facts").textContent.includes("4 nodes"), "the larger net");
    equal(text(lastCode().drawn), '{"0":"50%"}', "what chance takes of more cells");
    $("symmetry").open = true;
    (await until(() => $("subgroups").querySelector("button"), "a subgroup")).click();
    await until(() => $("slot-node-1"), "the second type");
    equal(text(lastCode().drawn), '{"0":"50%","1":"50%"}', "what chance takes by the new types");
  },

  async taking_out_every_node_offers_more_cells() {
    await open("one");
    row("N1").click();
    enter($("scope"), "0");
    $("take-out").click();
    enter($("scope"), "1");
    $("take-out").click();
    await until(() => $("defects-problem").textContent === "Nothing is left.", "the problem");
    $("build").click();
    equal(requests.some(({ path }) => path === "/api/builds"), false, "a build");
    $("defects-cells").click();
    await until(() => $("net-facts").textContent.includes("4 nodes"), "the larger net");
    equal(lastNet().supercell, "2x1x1", "the cells");
    equal(text(lastCode().removed), "[0,1]", "what is out in one of the cells");
  },

  async taking_out_the_only_rod_offers_a_second_one() {
    await open("layer");
    row("R3").click();
    enter($("scope"), "0");
    $("take-out").click();
    await until(() => $("defects-problem").textContent === "Nothing is left.", "the problem");
    $("defects-cells").click();
    await until(() => $("net-facts").textContent.includes("4 nodes"), "the larger net");
    equal(text(lastCode().removed), "[0]", "the rod that is still out");
  },

  async defects_stay_when_cells_or_symmetry_change() {
    history.pushState(null, "", "?net=one&node.0=N1&edge.0-0=L1&removed=0.3&drawn.0-0=20%25&drawn.-2=1&seed=5&cap=Li&metal_cap=F");
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("net-facts").textContent.startsWith("one:"), "the net");
    equal($("net-message").textContent, "", "the message");
    equal(text(lastCode().drawn), '{"0-0":"20%","-2":"1"}', "what chance takes");
    enter(document.querySelector("#cells input"), "2");
    await until(() => $("net-facts").textContent.includes("4 nodes"), "the larger net");
    const { removed, seed, cap, metal_cap: metalCap } = lastCode();
    equal(text([removed, seed, cap, metalCap]), '[[0,3,5,8],5,"Li","F"]', "what is out");
    $("symmetry").open = true;
    (await until(() => $("subgroups").querySelector("button"), "a subgroup")).click();
    await until(() => $("slot-node-1"), "the second type");
    equal(text(lastCode().drawn), '{"0-1":"20%","-2":"1"}', "what chance takes by the new types");
  },

  async a_number_becomes_a_share_of_several_types() {
    history.pushState(null, "", "?net=splits&node.0=N1&edge.0-0=L1&drawn.0-0=2");
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("taken-out").textContent.includes("1 of 3 linkers"), "the number");
    $("symmetry").open = true;
    (await until(() => $("subgroups").querySelector("button"), "a subgroup")).click();
    await until(() => $("slot-node-1"), "the second type");
    equal(text(lastCode().drawn), '{"0-1":"66.667%","1-1":"66.667%"}', "what chance takes of both");
  },

  async a_type_without_one_of_its_classes_is_named() {
    history.pushState(null, "", "?net=one&node.0=N1&edge.0-0=L1&drawn.0-0=1&drawn.-2=1");
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("taken-out").textContent.includes("1 of 3 linkers of edge 0-0 (its other classes)"), "it");
  },

  async a_file_can_be_the_cap() {
    await open("one");
    row("N1").click();
    enter($("scope"), "0");
    $("take-out").click();
    upload("own.xyz", "cap-file");
    await until(() => $("cap-message").textContent, "the message");
    equal($("cap-message").textContent, "own.xyz has 3 connection points, but a cap needs exactly 1 (an atom called X).", "it");
    upload("cap.xyz", "cap-file");
    await until(() => $("cap").value === "cap.xyz", "the cap");
    equal(lastCode().cap, "cap.xyz", "the cap in the code");
    held = /builds/;
    $("build").click();
    equal(text((await requested(/builds/)).body.uploads), '{"cap.xyz":"text of cap.xyz"}', "the files of the build");
    upload("cap2.xyz");
    await until(() => $("upload-message").textContent.startsWith("cap2.xyz can be a cap"), "its use elsewhere");
  },

  async metal_atoms_can_have_a_cap_of_their_own() {
    await open("one");
    row("N1").click();
    equal($("metal-cap-choice").hidden, true, "no choice as long as all is there");
    enter($("scope"), "0");
    $("take-out").click();
    equal([$("metal-cap-choice").hidden, $("metal-cap").value, "metal_cap" in lastCode()].join(), "false,,false", "the usual");
    upload("cap.xyz", "cap-file");
    await until(() => $("cap").value === "cap.xyz", "the cap");
    enter($("cap"), "H");
    enter($("metal-cap"), "cap.xyz");
    equal(text([lastCode().cap, lastCode().metal_cap]), '["H","cap.xyz"]', "the caps in the code");
    equal(location.search.endsWith("&metal_cap=cap.xyz"), true, "the address");
    held = /builds/;
    $("build").click();
    equal(text((await requested(/builds/)).body.uploads), '{"cap.xyz":"text of cap.xyz"}', "the files of the build");
    enter($("metal-cap"), "");
    equal(["metal_cap" in lastCode(), location.search.includes("metal_cap")].join(), "false,false", "the usual again");
  },

  async defects_that_the_net_cannot_have_are_told() {
    history.pushState(null, "", "?net=one&node.0=N1&edge.0-0=L1&removed=2.99&drawn.0-7=20%25&drawn.7=1&cap=gone.xyz&metal_cap=away.xyz");
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => $("net-message").textContent, "the message");
    for (const part of ["slot 99", "edge type 0-7", "node type 7", "gone.xyz (cap)", "away.xyz (cap at metal atoms)"]) {
      equal($("net-message").textContent.includes(part), true, part);
    }
    equal(text([lastCode().removed, lastCode().cap]), '[[2],"H"]', "what is out");
    await open("layer");
    row("R3").click();
    enter($("scope"), "0");
    $("take-out").click();
    equal(text([lastCode().removed, lastCode().nodes]), '[[0],{"0":"R3"}]', "a rod that is out");
  },

  async hydrogen_bonded_linkers_are_found() {
    await open("one");
    $("slot-edge-0-0").click();
    equal(row("P2").closest("label").textContent.includes("hydrogen-bonded pair"), true, "the label");
    for (const words of ["hydrogen bond", "Hydrogen-bond", "hydrogen bonded"]) {
      $("filter").value = words;
      $("filter").dispatchEvent(new Event("input"));
      equal(rows().filter(Boolean).join(), "P2", `the list for ${words}`);
    }
  },

  async layers_can_be_stacked() {
    await open("one");
    equal($("pack-layers").hidden, true, "absence of layers in a net");
    await open("layer");
    equal([$("packing").hidden, $("pack-nets").hidden].join(), "false,true", "the choice for layers only");
    row("N1").click();
    equal("stacking" in lastCode(), false, "layers as they are built");
    const stack = (name) => document.querySelector(`#stackings input[value="${name}"]`);
    stack("staggered").click();
    equal([lastCode().stacking, "slip" in lastCode(), $("slip-choice").hidden].join(), "staggered,false,true", "nodes over pores");
    stack("inclined").click();
    enter($("slip"), "2.5");
    enter($("direction"), "-30");
    enter($("spacing"), "3.46");
    equal(location.search.endsWith("&stacking=inclined&slip=2.5&direction=-30&spacing=3.46"), true, "the address");
    stack("").click();
    equal(text([lastCode().stacking, lastCode().slip, lastCode().spacing]), '["eclipsed",null,3.46]', "the distance alone");
    enter($("spacing"), "");
    equal("stacking" in lastCode(), false, "layers as they are built again");
    stack("abc").click();
    row("R3").click();
    equal("stacking" in lastCode(), false, "layers between rods");
    equal($("pack-nets").hidden, false, "the choice for nets of rods");
  },

  async another_packing_is_built_at_once() {
    await open("one");
    row("N1").click();
    enter($("nets"), "2");
    equal(requests.some(({ path }) => path === "/api/builds"), false, "a build that nobody asked for");
    held = /builds$/;
    $("build").click();
    let build = await requested(/builds$/);
    const finish = async (result) => {
      build.begin();
      build.line(result);
      build.end();
      await until(() => $("build").disabled === false, "the end of the build");
    };
    const next = async () => { build = await until(() => requests.findLast((r) => r.path === "/api/builds" && r !== build), "a build"); };
    await finish({ ...describeResult("two nets"), packing: describePacked("nets", 2) });
    equal($("facts").textContent.includes("Packing2 netsBetween nets90%"), true, "the facts");

    enter($("nets"), "3");
    await until(() => requests.findLast((r) => r.path === "/api/builds").body.nets === 3, "the build of 3");
    enter($("nets"), "9");
    await until(() => requests.findLast((r) => r.path === "/api/builds").body.nets === 9, "the build of 9");
    equal(requests.findLast((r) => r.body?.nets === 3 && r.path === "/api/builds").signal.aborted, true, "end of the build of 3");
    await next();
    await finish({ error: "There is no room.", choices: { nets: 2, inverted: true } });
    equal($("fewer-nets").textContent, "Use 2 nets, one inverted", "the offer of an inverted net");
    $("fewer-nets").click();
    await until(() => requests.findLast((r) => r.path === "/api/builds").body.inverted, "the build with an inverted net");
    equal($("inverted").checked, true, "the choice of an inverted net");
    await next();
    await finish({ error: "There is no room.", choices: { nets: 4, inverted: false } });
    equal($("build-message").textContent, "There is no room.", "the message");
    equal($("fewer-nets").textContent, "Use 4 nets", "the offer");
    $("fewer-nets").click();
    await until(() => requests.findLast((r) => r.path === "/api/builds").body.nets === 4, "the build of 4");
    equal($("fewer-nets").hidden, true, "the offer that was taken");
    await next();
    await finish({ ...describeResult("four nets"), packing: describePacked("nets", 4) });
    equal([$("nets").value, $("outdated").hidden].join(), "4,true", "the choice and the structure");
    const { length } = requests.filter((r) => r.path === "/api/builds");
    row("N2").click();
    enter($("nets"), "5");
    await sleep(50);
    equal(requests.filter((r) => r.path === "/api/builds").length, length, "number of builds after another block");
  },

  async room_for_nets_is_told() {
    await open("one");
    $("room").click();
    equal($("build-message").textContent.startsWith("Choose a building block"), true, "the message");
    row("N1").click();
    $("room").click();
    await until(() => $("room-answer").textContent === "Up to 4 nets fit. Real materials often have fewer.", "it");
    enter($("nets"), "2");
    equal($("room-answer").textContent.startsWith("Up to 4"), true, "the answer for the same structure");
    row("N2").click();
    equal($("room-answer").textContent, "", "the answer for another one");
    $("room").click();
    await until(() => $("room-answer").textContent.startsWith("A second net fits if it is inverted, but only just"), "a tight one");
    equal($("room-answer").textContent.includes("81%"), true, "how tight it is");
    history.pushState(null, "", "?net=one&node.0=N1&nets=3&inverted=true&stacking=abc");
    window.dispatchEvent(new PopStateEvent("popstate"));
    await until(() => lastCode().nets === 3, "the choice in an address");
    equal([lastCode().inverted, $("inverted").checked, $("packing").open, "stacking" in lastCode()].join(),
      "true,true,true,false", "the rest of it");
  },

  async work_returns_from_a_file() {
    const wrong = { format: "pormake-web-1", address: "//elsewhere", files: {}, crystal: null };
    if (!sessionStorage.getItem("saved")) {
      await open("one");
      upload("own.xyz");
      await until(() => chosenFor("node-0") === "own.xyz", "the block");
      area("crystal").click();
      way("hand").click();
      upload("ring.cif", "crystal-file");
      await until(() => $("bond-kinds").childElementCount, "the bonds");
      document.querySelector("#bond-kinds input").click();
      const blobs = [];
      URL.createObjectURL = (blob) => { blobs.push(blob); return "#"; };
      $("work-save").click();
      const saved = await blobs[0].text();
      uploadText("wrong.json", text(wrong), "work-file");
      await until(() => $("work-message").textContent.startsWith("wrong.json was not saved"), "the refusal");
      equal($("bond-kinds").childElementCount, 2, "number of bonds that stay");
      sessionStorage.clear();
      sessionStorage.setItem("done", Object.keys(CHECKS).indexOf("work_returns_from_a_file"));
      sessionStorage.setItem("saved", saved);
      history.replaceState(null, "", "/");
      uploadText("work.json", saved, "work-file");
      await new Promise(() => {}); // the page is loaded again, see below
    }
    await until(() => location.search === "?net=one&area=crystal&node.0=own.xyz", "the address");
    await until(() => $("cut").textContent === "Cut 2 bonds", "the crystal");
    area("one").click();
    await until(() => chosenFor("node-0") === "own.xyz", "the block after the start");
    equal(lastCode().nodes[0], "own.xyz", "the block in the code");
  },

  async list_of_nets_can_be_updated() {
    const count = () => $("net-count").textContent;
    await until(() => count().startsWith("2 nets"), "the start");
    held = /rcsr/;
    $("update").click();
    equal($("update").disabled, true, "rest of the link");
    (await requested(/rcsr/)).answer({ error: "No network." }, 503);
    await until(() => $("net-message").textContent === "No network.", "the reason");
    $("update").click();
    await until(() => requests.at(-1).body, "a new request");
    requests.at(-1).answer({ names: ["three"], warnings: [] });
    await until(() => count() === "3 nets to choose from. Up to date, 1 new net.", "the new number");
    equal($("update").disabled, false, "readiness of the link");
  },

  async all_numbers_of_a_result_are_listed() {
    await open("one");
    row("N1").click();
    held = /builds/;
    $("build").click();
    const build = await requested(/builds/);
    build.begin();
    build.line({
      ...describeResult("one-N1"), charge: 0.25, relax_obj: 0.125, mean_twist: 3, max_twist: 7,
      slots: [{ slot: 0, type: "0", block: "N1", turn: [1, 2, 0], rmsd: 0.1, twists: [7, null, 3] }],
    });
    build.end();
    await until(() => !$("result").hidden, "the result");
    equal($("facts").textContent.includes("0.250 e"), true, "the charge");
    $("numbers").open = true;
    await until(() => $("slot-rows").childElementCount, "the slots");
    equal($("more-facts").textContent.includes("0.125"), true, "the misfit of the net");
    equal($("slot-rows").textContent, "00N11 2 07.0, -, 3.0", "the slot");
  },
};

// The script of the page comes after this one, and makes the view.
if (Object.keys(CHECKS)[Number(sessionStorage.getItem("done"))] === "page_without_a_view_says_why") {
  HTMLCanvasElement.prototype.getContext = () => null;
}

// One check for each load of the page.
window.addEventListener("load", async () => {
  const names = Object.keys(CHECKS);
  const done = Number(sessionStorage.getItem("done"));
  if (done >= names.length) return;
  let result = "ok";
  try {
    const check = CHECKS[names[done]];
    const list = await requested(/rcsr/); // the last thing the page asks for
    held = /^$/;
    if (!check.length) list.answer({ names: [], warnings: [] });
    await check(list);
  } catch (error) {
    result = error.message;
  }
  // Firefox keeps the views of pages that are gone in memory for a while.
  document.querySelector("#viewer canvas")?.getContext("webgl2")?.getExtension("WEBGL_lose_context").loseContext();
  sessionStorage.clear(); // uploads
  localStorage.clear(); // the last batch
  sessionStorage.setItem("done", done + 1);
  await send("/results", { method: "POST", body: JSON.stringify([names[done], result]) });
  location.assign("/");
});
