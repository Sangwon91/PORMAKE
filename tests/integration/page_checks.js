// Runs in the page, before its own script. The server is replaced by answers
// that each check gives when it wants to, because what matters here is what
// the page does when an answer arrives late. Results go to the Python test.

const send = window.fetch.bind(window);
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

const FACTS = { N1: 3, N2: 3, N3: 3, L1: 2, L2: 2 };
const describe = (name, n) => ({ name, connection_points: n, formula: "C", length: 1 });
const describeNet = (name) => ({
  name, spacegroup: "P1", periodicity: 3, n_nodes: 1, n_edges: 1, edges: [], warnings: [],
  cell: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  node_types: [{ type: 0, connections: 3, count: 1 }],
  edge_types: [{ type: "0-0", count: 1 }],
});

function normalAnswer({ path, body }) {
  if (path === "/api/topologies") return { names: ["one", "two"] };
  if (path === "/api/building-blocks" && !body) {
    return { blocks: Object.entries(FACTS).map(([name, n]) => describe(name, n)) };
  }
  if (path === "/api/building-blocks") return { ...describe(body.filename, 3), atoms: [], bonds: [], fits: { 0: 0.1 } };
  if (path === "/api/code") return { code: `code for ${body.topology}` };
  if (path.startsWith("/api/building-blocks/")) return { atoms: [], bonds: [] };
  if (path.includes("/fits/")) return ["N1", "N2", "N3"].map((name) => ({ name, rmsd: 0.1 }));
  return describeNet(path.split("/").at(-1));
}

// Every request so far, with functions to answer it.
const requests = [];
let held = /rcsr/; // paths whose answers a check gives by hand

window.fetch = (path, { body, signal } = {}) => new Promise((resolve, reject) => {
  let stream;
  const text = new TextEncoder();
  const lines = new ReadableStream({ start(controller) { stream = controller; } });
  const request = {
    path,
    body: body && JSON.parse(body),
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

async function until(condition, what) {
  for (let i = 0; i < 300; i += 1) {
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
const row = (name) => document.querySelector(`#blocks input[value="${name}"]`);

async function open(name) {
  $("net").value = name;
  $("net-form").requestSubmit();
  await until(() => $("net-facts").textContent.startsWith(`${name}:`), `net ${name}`);
}

function upload(name) {
  const files = new DataTransfer();
  files.items.add(new File([`text of ${name}`], name));
  $("upload-file").files = files.files;
  $("upload-file").dispatchEvent(new Event("change"));
}

const CHECKS = {
  async comparison_ends_when_a_linker_is_chosen() {
    held = /fits/;
    await open("one");
    const fits = await requested(/fits/);
    fits.begin();
    fits.line({ name: "N1", rmsd: 0.1 });
    await until(() => $("picker-hint").textContent.includes("1 of 3"), "the first fit");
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
    held = /one\/fits/;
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
    ["N1", "N2", "N3"].forEach((name) => fits.line({ name, rmsd: 0.1 }));
    fits.end();
    await until(() => $("picker-hint").textContent.includes("best fit first"), "all fits");
  },

  async list_of_nets_does_not_hide_that_one_is_opening(list) {
    held = /topologies\/one$/;
    $("net").value = "one";
    $("net-form").requestSubmit();
    const net = await requested(/one$/);
    list.answer({ names: ["three"], warnings: [] });
    await sleep(50);
    equal($("net-count").textContent, "Opening the net…", "the hint");
    net.answer(describeNet("one"));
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
    check.answer({ ...describe("mine", 2), atoms: [], bonds: [], fits: {} });
    await until(() => row("mine.xyz"), "the file in the list");
    equal(chosenFor("edge-0-0"), "no linker", "the linker");
    equal(chosenFor("node-0"), "choose", "the node");
    equal($("filter").value, "L2", "the filter");
    equal($("upload-message").textContent.includes("mine.xyz"), true, "message about the file");
  },

  async upload_is_compared_with_the_net_that_is_open() {
    held = /two$/;
    await open("one");
    $("net").value = "two";
    $("net-form").requestSubmit();
    const net = await requested(/two$/);
    held = /^$/;
    upload("mine.xyz");
    await sleep(50);
    net.answer(describeNet("two"));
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
    build.line({
      title: "one-N1", cif: "", formula: "C", n_atoms: 1, cell: [1, 1, 1, 90, 90, 90],
      warnings: [], mean_rmsd: 0, max_rmsd: 0,
    });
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
};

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
  sessionStorage.clear(); // uploads
  sessionStorage.setItem("done", done + 1);
  await send("/results", { method: "POST", body: JSON.stringify([names[done], result]) });
  location.assign("/");
});
