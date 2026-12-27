// The list of blocks that may take the place of a unit of a crystal, and the
// search for those that suit it.

import { capitalize, make, readLines, request } from "./common.js";

const isBuilt = (fit) => fit.is_built;
// What is known of the blocks, the best first. Each one is in one of these.
const GROUPS = [
  ["Fit in the crystal", (fit) => isBuilt(fit) && !fit.doubts.length],
  ["Were built, with doubts", (fit) => isBuilt(fit) && fit.doubts.length],
  ["Not built", (fit) => !isBuilt(fit) && !fit.refusal],
  ["Cannot be built", (fit) => fit.refusal],
];

// Adds to a unit the list, the button that sorts it, and a note about both.
//
// `blocks` returns the blocks that are connected like the unit, `order` what the
// server has to know besides their names, and `chosen` is called with the block that is
// taken, or "".
export function addExchange(unit, title, { blocks, order, chosen }) {
  const list = make("select", { ariaLabel: `Replace ${title}` });
  const search = make("button", { type: "button" });
  const note = make("span", { className: "detail" });
  note.setAttribute("role", "status");
  const exchange = { unit, title, blocks, order, list, search, note, fits: null, running: null };
  list.addEventListener("change", () => {
    list.classList.toggle("changed", Boolean(list.value));
    describeChosen(exchange);
    chosen(list.value);
  });
  search.addEventListener("click", () => (exchange.running ? exchange.running.abort() : rank(exchange)));
  labelSearch(exchange);
  fillExchange(exchange);
  return exchange;
}

// Own files may have been added since the list was made.
export function fillExchange(exchange) {
  const { list, search, fits } = exchange;
  const blocks = new Map(exchange.blocks().map((block) => [block.name, block]));
  const { value } = list;
  const known = (fits ?? []).filter(({ name }) => blocks.has(name));
  const compared = new Set(known.map(({ name }) => name));
  const rest = [...blocks.values()].filter(({ name }) => !compared.has(name)).map((block) => makeOption(block));
  list.replaceChildren(
    make("option", { value: "", textContent: blocks.size ? "Replace with…" : "No other block fits here" }),
    ...GROUPS.map(([label, belongs]) => makeGroup(label, known.filter(belongs).map((fit) => makeOption(blocks.get(fit.name), tell(fit))))),
    ...(compared.size ? [makeGroup("Not compared", rest)] : rest),
  );
  list.disabled = search.disabled = !blocks.size;
  list.value = value;
}

// What was found holds only with the other exchanges as they were.
export function forgetFits(exchange) {
  exchange.running?.abort();
  if (!exchange.fits) return;
  exchange.fits = null;
  exchange.note.textContent = "";
  fillExchange(exchange);
}

const makeOption = ({ name, formula }, more = "") => make("option", {
  value: name, textContent: (formula ? `${name} (${formula})` : name) + more,
});

const makeGroup = (label, options) => (options.length ? make("optgroup", { label }, ...options) : "");

// A few words behind the name of a block.
function tell({ strain, bend, has_same_ends: hasSameEnds, refusal, is_built: wasBuilt }) {
  if (refusal) return "";
  const ends = hasSameEnds ? "" : ", ends in other elements";
  if (wasBuilt) return (strain === null ? ", does not fit" : `, strain ${strain.toFixed(2)}`) + ends;
  return `, bonds ${Math.round(bend)}° off${ends}`;
}

// Says of the chosen block all that is known.
function describeChosen({ list, note, fits, title }) {
  const fit = fits?.find(({ name }) => name === list.value);
  if (!fit) return;
  const { name, bend, size, doubts, refusal } = fit;
  const shape = bend === undefined ? []
    : [`${name} is ${size.toFixed(2)} times as large as ${title}, and its bonds deviate from those by up to ${Math.round(bend)}°.`];
  note.textContent = [...shape, ...doubts, refusal ? capitalize(refusal) : ""].filter(Boolean).join(" ");
}

function labelSearch({ search, running, title }) {
  search.textContent = running ? "Stop" : "Find the best";
  search.ariaLabel = running ? `Stop the search for ${title}` : `Find the best blocks for ${title}`;
}

async function rank(exchange) {
  const running = new AbortController();
  exchange.running = running;
  labelSearch(exchange);
  const candidates = exchange.blocks().map(({ name }) => name);
  exchange.note.textContent = `Comparing ${candidates.length} blocks…`;
  let fits = null;
  let reason = "The server did not answer.";
  try {
    const body = { ...exchange.order(candidates), unit: exchange.unit.name, candidates };
    for await (const line of readLines(await request("/api/decompositions/ranking", { body, signal: running.signal }))) {
      if (line.error) reason = line.error;
      if (!line.fits) continue;
      fits = line.fits;
      reason = "";
      exchange.note.textContent = `Building the best in the crystal, ${tried(fits).length} so far…`;
    }
  } catch (error) {
    reason = error.name === "AbortError" ? "Stopped." : error.message;
  }
  if (exchange.running !== running) return;
  exchange.running = null;
  labelSearch(exchange);
  if (fits) {
    exchange.fits = fits;
    fillExchange(exchange);
  }
  const good = fits ? tried(fits).filter(GROUPS[0][1]).length : 0;
  exchange.note.textContent = [
    reason, fits ? `${good} of the ${tried(fits).length} that were tried fit. The list has the best first.` : "",
  ].filter(Boolean).join(" ");
}

const tried = (fits) => fits.filter((fit) => isBuilt(fit) || (fit.refusal && fit.bend !== undefined));
