// Many structures at once: starts a batch on the server, follows it, and
// shows what came out in a table that can be sorted and filtered.

import { orderOf } from "./choices.js";
import { $, make, plural, readLines, reportTo, request, requestJson, saveFile } from "./common.js";

// What tells whether a structure is usable. `limit` is the side on which a
// value is good, `scale` turns it into the unit of the table.
const COLUMNS = [
  { key: "n_atoms", title: "Atoms", digits: 0, limit: "max" },
  { key: "max_rmsd", title: "RMSD", digits: 3, limit: "max", note: "Worst fit of a node, good below 0.3" },
  { key: "max_joint_length", title: "Bond", digits: 2, limit: "max", note: "Longest bond between two blocks (Å)" },
  { key: "joint_strain", title: "Strain", digits: 2, limit: "max", note: "Of an average bond between two blocks; a gap of 0.1 Å or a bend of 15° counts 1" },
  { key: "max_gap", title: "Gap", digits: 2, limit: "max", note: "Largest gap at a joint (Å)" },
  { key: "max_bend", title: "Bend", digits: 1, limit: "max", note: "Largest bend at a joint (°)" },
  {
    key: "min_contact", title: "Contact", digits: 0, scale: 100, unit: "%", limit: "min",
    note: "Closest atoms that are not bonded, relative to their van der Waals distance",
  },
  {
    key: "room", title: "Room", digits: 0, scale: 100, unit: "%", limit: "min",
    note: "Closest atoms of different layers or nets, relative to their van der Waals distance",
  },
  { key: "density", title: "Density", digits: 2, limit: "max", note: "Without solvent (g/cm³)" },
];
const STORED = "pormake-batch";

let page = {}; // what the page does for this module, see connectBatch()
let batch = null; // description and rows of the batch in the table
let watching = new AbortController();
let sorting = { key: "number", down: false };
let limits = {}; // key -> number typed below the title of a column
let drawing = 0;

export const isRunning = () => Boolean(batch) && batch.end === undefined;

// What a tab can say about a batch that nobody looks at.
export const progress = () => (isRunning() ? ` (${batch.rows.size} of ${batch.combinations.length})` : "");

export async function startBatch(order) {
  const { id } = await requestJson("/api/batches", { body: order });
  try {
    localStorage.setItem(STORED, id);
  } catch {
    // Without storage the table lasts until the page is loaded again.
  }
  watch(id);
}

// Shows the batch that was started before the page was loaded, if any.
export function resumeBatch() {
  let id = null;
  try {
    id = localStorage.getItem(STORED);
  } catch { /* as above */ }
  if (!id) return;
  watch(id).then(() => { if (!batch) localStorage.removeItem(STORED); });
}

async function watch(id) {
  watching.abort();
  watching = new AbortController();
  const { signal } = watching;
  const isKnown = batch?.id === id;
  if (!isKnown) batch = null;
  await reportTo("batch-message", async () => {
    let response;
    try {
      response = await request(`/api/batches/${id}`, { signal });
    } catch (error) {
      if (isKnown) throw error;
      return; // PORMAKE was started again, which nobody has to hear about
    }
    let head;
    for await (const line of readLines(response)) {
      signal.throwIfAborted();
      if (!head) {
        head = line;
        batch = { ...head, rows: new Map(), started: performance.now(), seen: null };
        limits = {};
        sorting = { key: "number", down: false };
        page.changed();
      } else if ("end" in line) {
        batch.end = line.end;
        page.changed();
      } else {
        addRow(line);
      }
      drawSoon();
    }
    if (batch.end === undefined) throw new Error("The connection to PORMAKE was lost. Load the page again.");
  });
}

function addRow(row) {
  const [title, ...references] = batch.combinations[row.number - 1];
  // What is the same in all of them says nothing.
  const names = references.map((r) => batch.labels[r]).filter((_, i) => batch.combinations.some(
    (other) => other[i + 1] !== references[i],
  ));
  batch.rows.set(row.number, {
    ...row, title, references, name: names.join(" · ") || title,
    problem: row.error ?? [...(row.overlaps ? ["Atoms overlap."] : []), ...row.warnings].join(" "),
  });
}

// Many lines may arrive together.
function drawSoon() {
  cancelAnimationFrame(drawing);
  drawing = requestAnimationFrame(drawBatch);
}

function columns() {
  const rows = [...batch.rows.values()];
  return COLUMNS.filter(({ key }) => rows.some((row) => key in row));
}
const shownValue = (column, row) => (row[column.key] ?? null) === null ? null : row[column.key] * (column.scale ?? 1);

function shownRows() {
  const text = $("batch-filter").value.trim().toLowerCase();
  const rows = [...batch.rows.values()].filter((row) => {
    if ($("batch-usable").checked && row.problem) return false;
    if (text && !`${row.title} ${row.formula} ${row.problem}`.toLowerCase().includes(text)) return false;
    return Object.entries(limits).every(([key, limit]) => {
      const column = COLUMNS.find((each) => each.key === key);
      const value = shownValue(column, row);
      return value !== null && (column.limit === "max" ? value <= limit : value >= limit);
    });
  });
  const { key, down } = sorting;
  const compare = (a, b) => (typeof a === "string" ? a.localeCompare(b, "en", { numeric: true }) : a - b);
  return rows.sort((a, b) => {
    const [x, y] = [a[key] ?? null, b[key] ?? null];
    // Rows without a value stay at the end in both directions.
    if (x === null || y === null) return (x === null) - (y === null) || a.number - b.number;
    return (down ? compare(y, x) : compare(x, y)) || a.number - b.number;
  });
}

export function drawBatch() {
  $("batch").hidden = !batch;
  if (!batch) return;
  drawStatus();
  drawHead();
  const rows = shownRows();
  const focused = document.activeElement;
  $("batch-rows").replaceChildren(...rows.map((row) => { row.element ??= makeRow(row); return row.element; }));
  if (focused?.isConnected === false || $("batch-rows").contains(focused)) focused.focus();
  const hidden = batch.rows.size - rows.length;
  $("batch-hidden").textContent = hidden ? `${plural(hidden, "row")} not shown.` : "";
  const nFiles = rows.filter((row) => !row.error).length;
  $("batch-files").disabled = !nFiles;
  $("batch-files").textContent = `Download ${plural(nFiles, "CIF file")} (ZIP)`;
  $("batch-csv").disabled = !rows.length;
}

function drawStatus() {
  const total = batch.combinations.length;
  const done = batch.rows.size;
  // What is there when the page is loaded tells nothing about the speed.
  batch.seen ??= { rows: done, time: performance.now() };
  const failed = [...batch.rows.values()].filter((row) => row.error).length;
  $("batch-title").textContent = plural(total, "structure");
  $("batch-stop").hidden = !isRunning();
  const parts = [`${done.toLocaleString("en")} of ${total.toLocaleString("en")} done`];
  if (failed) parts.push(`${failed} failed`);
  const news = done - batch.seen.rows;
  if (isRunning() && news > 0) {
    const seconds = (total - done) * (performance.now() - batch.seen.time) / news / 1000;
    parts.push(seconds < 90 ? `about ${Math.ceil(seconds)} s left` : `about ${Math.ceil(seconds / 60)} min left`);
  }
  if (batch.end === "stopped") parts.push("stopped");
  $("batch-status").textContent = `${parts.join(", ")}.`
    + (batch.end && batch.end !== "stopped" ? ` ${batch.end}` : "");
}

// Titles sort, and the numbers below them say what is good enough.
function drawHead() {
  const shown = columns();
  const key = shown.map((column) => column.key).join();
  if (batch.head !== key) {
    batch.head = key;
    for (const row of batch.rows.values()) row.element = undefined;
    const all = [{ key: "name", title: "Blocks" }, ...shown, { key: "problem", title: "Problem" }];
    $("batch-titles").replaceChildren(...all.map((column) => {
      const button = make("button", { type: "button", textContent: column.title, title: column.note ?? "" });
      button.addEventListener("click", () => {
        sorting = { key: column.key, down: sorting.key === column.key && !sorting.down };
        drawBatch();
      });
      const cell = make("th", { scope: "col" }, button);
      cell.dataset.key = column.key;
      return cell;
    }));
    $("batch-limits").replaceChildren(...all.map((column) => {
      if (!column.limit) return make("td");
      const word = column.limit === "max" ? "at most" : "at least";
      const input = make("input", {
        type: "number", step: "any", placeholder: column.limit === "max" ? "≤" : "≥",
        ariaLabel: `${column.title} ${word}`, title: `Show only ${word} this`, value: limits[column.key] ?? "",
      });
      input.addEventListener("input", () => {
        if (input.value === "") delete limits[column.key];
        else limits[column.key] = Number(input.value);
        drawSoon();
      });
      return make("td", {}, input);
    }));
  }
  for (const cell of $("batch-titles").children) {
    cell.ariaSort = cell.dataset.key !== sorting.key ? "none" : sorting.down ? "descending" : "ascending";
  }
}

function makeRow(row) {
  const radio = make("input", { type: "radio", name: "batch-row", value: row.number, disabled: Boolean(row.error) });
  radio.addEventListener("change", () => view(row));
  const cells = columns().map((column) => {
    const value = shownValue(column, row);
    return make("td", { textContent: value === null ? "" : value.toFixed(column.digits) + (column.unit ?? "") });
  });
  const element = make(
    "tr",
    { title: row.title },
    make("td", {}, make("label", {}, radio, row.name)),
    ...cells,
    make("td", { className: "problem", textContent: row.problem }),
  );
  element.addEventListener("click", (event) => { if (!event.target.closest("label")) radio.click(); });
  return element;
}

const view = (row) => reportTo("batch-message", async () => {
  const { id, order, places } = batch;
  const result = await requestJson(`/api/batches/${id}/${row.number}`);
  page.view(result, orderOf(order, places, row.references));
});

const chosenNumbers = () => shownRows().map((row) => row.number);

export function connectBatch(callbacks) {
  page = callbacks;
  $("batch-filter").addEventListener("input", drawSoon);
  $("batch-usable").addEventListener("change", drawBatch);
  $("batch-stop").addEventListener("click", () => reportTo("batch-message", () => (
    requestJson(`/api/batches/${batch.id}/stop`, { body: {} })
  )));
  $("batch-files").addEventListener("click", () => reportTo("batch-message", async () => {
    const body = { numbers: chosenNumbers() };
    const response = await request(`/api/batches/${batch.id}/files`, { body });
    saveFile("structures.zip", await response.blob(), "application/zip");
  }));
  $("batch-csv").addEventListener("click", () => reportTo("batch-message", async () => {
    const { csv } = await requestJson(`/api/batches/${batch.id}/table`, { body: { numbers: chosenNumbers() } });
    saveFile("structures.csv", csv, "text/csv");
  }));
}

