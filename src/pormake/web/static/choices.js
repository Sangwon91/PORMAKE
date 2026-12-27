// What the user has chosen and what goes together. Nothing here draws.
//
// A place is where a block goes: a type of nodes or edges, a class of edges
// that are equal by symmetry, or, with an `index`, a single slot of these.

import { capitalize, plural } from "./common.js";

// The defaults of the builder, which nobody has to hear about.
export const OPTIONS = { accuracy: 6, optimize_orientation: true, settle: true, gap: 3.4, max_enlarged_atoms: 5000, symmetrize: false };
// The same for the packing: layers as built, and a single net.
export const PACKING = { stacking: "", slip: 1.7, direction: null, spacing: null, nets: 1, inverted: false };
export const SLIPPED = ["inclined", "serrated"]; // stackings with a slip of a certain length
export const MAX_NETS = 20;
export const MIRRORED = " (mirror image)";

export const state = {
  spec: null, // how the open net was asked for, see netSpec()
  net: null, // description of the open net
  slotInfo: new Map(), // slot -> the types it has
  netFiles: new Map(), // file name -> text of an own net
  blocks: new Map(), // name -> facts about a bundled building block, rod or sheet
  uploads: new Map(), // file name -> facts, atoms and text of an own block
  nodes: {}, // node type -> block
  edges: {}, // edge type, or class if the type is divided -> block
  divided: new Set(), // edge types shown by their classes
  along: {}, // node type -> strand that a rod on it is to take, see wantedStrand()
  slots: {}, // slot -> block, where it is another than that of the type
  area: "one", // "one" structure, "many" of them, or taking a "crystal" apart
  extra: new Map(), // "node 0" or "edge 0-1" -> further blocks, for "many"
  turns: {}, // slot -> fixed order of the connection points
  removed: new Set(), // slots that somebody has taken out
  // Edge type or class -> how many linkers chance takes out, "3" or "10%". A
  // class that is listed here no longer counts for its type.
  drawn: {},
  seed: 1, // another one draws other linkers
  cap: "H", // element or block that closes the open ends
  metalCap: "", // the same for metal atoms, empty if they get what all get
  elements: [], // those that can be a cap or a single atom
  geometries: new Map(), // geometry of a single atom -> its connection points
  missing: null, // what the server says about all that is out, see updateCode()
  options: { ...OPTIONS },
  packing: { ...PACKING }, // what happens to the finished structure
  mirror: "auto", // whether blocks may be placed as their mirror images
  canMirror: false, // whether that is a choice for ordinary blocks, too
  arrangement: 1, // which way to join the chosen rods or sheets
  place: null, // the place being filled
  fits: new Map(), // node type -> Map of block, or shape of a single atom, -> RMSD
  block: null, // block shown in the 3D view
  result: null,
  titles: new Map(), // title of a result -> what it was built from
  view: "net",
  actions: 0, // counts what the user did, see build()
};

// ------------------------------------------------------------- references

export const isNetFile = (name) => name.endsWith(".cgd");
export const nameOf = (reference) => (reference.endsWith(MIRRORED) ? reference.slice(0, -MIRRORED.length) : reference);
export const isMirrored = (reference) => reference.endsWith(MIRRORED);
export const isFile = (reference) => nameOf(reference).endsWith(".xyz");
export function factsOf(reference) {
  const name = nameOf(reference);
  return isFile(name) ? state.uploads.get(name) : state.blocks.get(name) ?? describeAtom(name);
}
// Rods and sheets repeat by themselves, ordinary building blocks do not.
export const kindOf = (reference) => factsOf(reference)?.kind;
export const repeats = (reference) => ["rod", "sheet"].includes(kindOf(reference));
// The kind on some of the nodes now: "rod", "sheet" or undefined.
export const repeatingKind = () => kindIn(state);
export const kindIn = ({ nodes, slots = {} }) => [nodes, slots].flatMap(Object.values).filter(repeats).map(kindOf)[0];

// ----------------------------------------------------------- single atoms
//
// The server makes N_octahedral_Fe and the like by their names, for which no
// list would be short enough. N_octahedral_* is the shape of all of them.

function describeAtom(name) {
  const [, geometry, element] = /^N_([a-z_]+)_([A-Z][a-z]?)$/.exec(name) ?? [];
  if (!state.geometries.has(geometry) || !state.elements.includes(element)) return undefined;
  return { name, connection_points: state.geometries.get(geometry), formula: element };
}

// On an edge a single atom joins two neighbours. Only nodes have fits.
export function shapesFor(place) {
  const measure = (shape) => fitOf(place, shape) ?? Infinity;
  const allowed = place.kind === "node" ? takesShapes(place) : !repeatingKind();
  return [...state.geometries].filter(([, n]) => allowed && n === place.connections)
    .map(([geometry]) => `N_${geometry}_*`).sort((a, b) => measure(a) - measure(b) || 0);
}

// Those that somebody has chosen and that are not among the blocks.
export function atomsInUse() {
  const { nodes, edges, slots, extra } = state;
  const used = [...[nodes, edges, slots].flatMap(Object.values), ...[...extra.values()].flat()];
  return [...new Set(used.map(nameOf))].filter((name) => !state.blocks.has(name) && describeAtom(name));
}

// ----------------------------------------------------------------- places

export function setNet(net) {
  state.net = net;
  state.slotInfo = new Map([
    ...net.nodes.map((node) => [node.slot, { kind: "node", type: String(node.type) }]),
    ...net.edges.map((edge) => [edge.slot, { kind: "edge", type: edge.type, symmetryType: String(edge.symmetry_type) }]),
  ]);
}

// Every type, or class where a type of edges is divided, with its slots. Kept
// until the net or the division changes, as nets can have thousands of types.
let known = {};

function knownPlaces() {
  const { net, divided } = state;
  const division = [...divided].sort().join();
  if (known.net === net && known.division === division) return known;
  const list = !net ? [] : [
    ...net.node_types.map((t) => ({ kind: "node", ...t, type: String(t.type) })),
    ...net.edge_types.flatMap(({ type, count, classes }) => {
      const edge = { kind: "edge", type, pair: type, count, connections: 2, classes: classes.length };
      return divided.has(type) ? classes.map((each) => ({ ...edge, ...each })) : [edge];
    }),
  ];
  const byKey = new Map(list.map((place) => [`${place.kind} ${place.type}`, { place, slots: [] }]));
  const bySlot = new Map([...state.slotInfo].map(([slot, info]) => [
    slot, byKey.get(`${info.kind} ${info.type}`) ?? byKey.get(`${info.kind} ${info.symmetryType}`),
  ]));
  for (const [slot, { slots }] of bySlot) slots.push(slot);
  known = { net, division, list, byKey, bySlot };
  return known;
}

export const places = () => knownPlaces().list;
export const slotsOf = (place) => knownPlaces().byKey.get(`${place.kind} ${place.type}`).slots;
export const typeOfSlot = (index) => knownPlaces().bySlot.get(index)?.place;
export const placeOfSlot = (index) => ({ ...typeOfSlot(index), index });

export const isSamePlace = (a, b) => a?.kind === b?.kind && a?.type === b?.type && a?.index === b?.index;
export const placeName = ({ kind, type, pair, index }) => {
  if (index !== undefined) return `slot ${index}`;
  return kind === "edge" && type !== pair ? `edge type ${pair}, class ${type}` : `${kind} type ${type}`;
};

const groupOf = ({ kind }) => (kind === "node" ? state.nodes : state.edges);
export const blockOfType = (place) => groupOf(place)[place.type];
// The block at a place. An empty text means that a slot has no linker,
// although its type has one.
export const chosen = (place) => state.slots[place.index] ?? blockOfType(place);

// Slots of a type that have another block than it, or a fixed turn.
export const exceptions = (place) => slotsOf(place).filter((slot) => slot in state.slots || slot in state.turns);

// Puts a block on a place, or takes it away. In a net that repeats in three
// directions, a rod or sheet takes all of its strand.
export function put(place, block) {
  if (place.kind !== "node" || place.index !== undefined || !state.net.strands?.length) {
    putAlone(place, block);
    return;
  }
  const strand = block && repeats(block) ? wantedStrand(place) : undefined;
  for (const type of strand?.node_types ?? [place.type]) release(strandOf(nodePlace(type)));
  if (strand) lay(strand, block);
  else putAlone(place, block);
}

function putAlone(place, block) {
  if (place.index === undefined) {
    if (block) groupOf(place)[place.type] = block;
    else delete groupOf(place)[place.type];
    // An order of connection points means nothing for another block.
    for (const slot of slotsOf(place)) if (!(slot in state.slots)) delete state.turns[slot];
  } else {
    delete state.turns[place.index];
    if (block === undefined || block === (blockOfType(place) ?? "")) delete state.slots[place.index];
    else state.slots[place.index] = block;
  }
}

export function divide(pair) {
  const { classes } = state.net.edge_types.find(({ type }) => type === pair);
  const block = state.edges[pair];
  delete state.edges[pair];
  state.divided.add(pair);
  if (block) for (const { type } of classes) state.edges[type] = block;
  for (const { type } of classes) state.extra.set(`edge ${type}`, state.extra.get(`edge ${pair}`) ?? []);
  state.extra.delete(`edge ${pair}`);
}

export function join(pair) {
  const { classes } = state.net.edge_types.find(({ type }) => type === pair);
  const block = classes.map(({ type }) => state.edges[type]).find(Boolean);
  for (const { type } of classes) {
    delete state.edges[type];
    state.extra.delete(`edge ${type}`);
  }
  state.divided.delete(pair);
  if (block) state.edges[pair] = block;
}

// ---------------------------------------------------- strands of the net
//
// In a net that repeats in three directions, a rod lies on nodes and on the
// edges between them that go on without end. The server lists the choices.
// Both have the same block here, so nothing else tells where a rod lies.

const nodePlace = (type) => knownPlaces().byKey.get(`node ${type}`).place;
const edgeTypeOf = (type) => state.net.edge_types.find((each) => each.type === type
  || each.classes.some((one) => one.type === type));
const blockOfClass = (type) => state.edges[type] ?? state.edges[edgeTypeOf(type).type];
const classesOf = ({ type }) => {
  const { type: pair, classes } = edgeTypeOf(type);
  return pair === type ? classes.map((each) => each.type) : [type];
};
const isPartOf = (strand, place) => (place.kind === "node" ? strand.node_types.includes(Number(place.type))
  : classesOf(place).some((type) => strand.classes.includes(type)));

export const strandKey = (strand) => strand.classes.join();
export const strandsAt = (place) => (state.net.strands ?? []).filter((strand) => isPartOf(strand, place));

function isTaken({ kind, node_types: [first, ...others], classes }) {
  const block = state.nodes[first];
  return Boolean(block) && kindOf(block) === kind && others.every((type) => state.nodes[type] === block)
    && classes.every((type) => blockOfClass(type) === block);
}

// The strands that a rod takes together with a place now, if any.
export const strandOf = (place) => strandsAt(place).filter(isTaken)
  .reduce((best, each) => (each.classes.length > (best?.classes.length ?? 0) ? each : best), undefined);

// Those that a rod on a type of nodes takes, or would take.
export const wantedStrand = (place) => strandOf(place)
  ?? strandsAt(place).find((each) => strandKey(each) === state.along[place.type]) ?? strandsAt(place)[0];

// The places on a strand. Edge types are divided if only some of their classes
// are on it.
function placesOn(strand) {
  for (const type of strand.classes) {
    const { type: pair, classes } = edgeTypeOf(type);
    if (!state.divided.has(pair) && !classes.every((each) => strand.classes.includes(each.type))) divide(pair);
  }
  return places().filter((place) => isPartOf(strand, place));
}

function lay(strand, block) {
  for (const place of placesOn(strand)) {
    for (const slot of slotsOf(place)) {
      delete state.slots[slot];
      delete state.turns[slot];
    }
    putAlone(place, block);
    state.extra.delete(keyOf(place));
  }
}

function release(strand) {
  if (strand) for (const place of placesOn(strand)) putAlone(place, undefined);
}

// Moves the rod of a place to other strands, or remembers them for a rod.
export function chooseStrand(place, key) {
  const block = chosen(place);
  const others = state.extra.get(keyOf(place));
  if (block && repeats(block)) put(place, undefined);
  state.along[place.type] = key;
  if (block && repeats(block) && suits(place, block)) {
    put(place, block);
    if (others) state.extra.set(keyOf(place), others);
  }
}

export function describeStrand(strand) {
  const names = strand.classes.map((type) => {
    const { type: pair, classes } = edgeTypeOf(type);
    return classes.length === 1 ? pair : `${pair} class ${type}`;
  });
  return `edge${names.length > 1 ? "s" : ""} ${names.join(", ")}`;
}

// ------------------------------------------------------- what is taken out

export const hasDefects = () => state.removed.size > 0 || Object.keys(state.drawn).length > 0;

// Nodes have types such as "0", edges such as "0-0", and classes of them "-2".
export const isNodeType = (type) => /^\d+$/.test(type);

// The slots of a type or class, none if the net does not have it.
const slotsOfType = (net, type) => (isNodeType(type)
  ? net.nodes.filter((node) => String(node.type) === type)
  : net.edges.filter((edge) => edge.type === type || String(edge.symmetry_type) === type)).map(({ slot }) => slot);

// A part of a rod is no linker.
const isLinker = (block) => Boolean(block) && !repeats(block);

function hasLinker(slot) {
  if (slot in state.slots) return isLinker(state.slots[slot]);
  const place = typeOfSlot(slot);
  return state.area === "many" ? allChosen(place).some(isLinker) : isLinker(blockOfType(place));
}

// Nothing is left of an edge without a linker, but nodes are always there.
const canLose = (slot) => state.slotInfo.get(slot).kind === "node" || hasLinker(slot);

// Types of which linkers or nodes can be drawn, linkers first.
export const drawableTypes = () => places().filter((place) => slotsOf(place).some(canLose))
  .sort((a, b) => (a.kind === "node") - (b.kind === "node")).map(({ type }) => type);

// A block with one connection point, or an element.
export function isCap(reference) {
  if (state.elements.includes(reference)) return true;
  const facts = factsOf(reference);
  return facts?.connection_points === 1 && !facts.open_ends && !facts.kind;
}

export function takeOut(slot) {
  state.removed.add(slot);
  delete state.turns[slot];
}

// Forgets what is out where nothing is to take out any more.
export function pruneDefects() {
  for (const slot of state.removed) {
    if (!canLose(slot)) state.removed.delete(slot);
  }
  for (const type of Object.keys(state.drawn)) {
    if (!slotsOfType(state.net, type).some(canLose)) delete state.drawn[type];
  }
}

// Takes over what is to be out. Returns what the net has no place for.
export function setDefects({ removed = [], drawn = {}, seed, cap, metal_cap: metalCap }) {
  const { net, slotInfo } = state;
  const refused = [
    ...removed.filter((slot) => !slotInfo.has(slot)).map((slot) => `slot ${slot} (to be taken out)`),
    ...Object.keys(drawn).filter((type) => !slotsOfType(net, type).length)
      .map((type) => `${isNodeType(type) ? "node" : "edge"} type ${type} (to be taken out)`),
  ];
  state.removed = new Set(removed.filter((slot) => slotInfo.has(slot)));
  state.drawn = Object.fromEntries(Object.entries(drawn).filter(([type]) => slotsOfType(net, type).length));
  state.seed = seed ?? 1;
  state.cap = cap && isCap(cap) ? cap : "H";
  if (cap && !isCap(cap)) refused.push(`${cap} (cap)`);
  state.metalCap = metalCap && isCap(metalCap) ? metalCap : "";
  if (metalCap && !isCap(metalCap)) refused.push(`${metalCap} (cap at metal atoms)`);
  pruneDefects();
  return refused;
}

function defects() {
  if (!hasDefects()) return {};
  const { drawn, seed, cap, metalCap } = state;
  const order = { removed: [...state.removed].sort((a, b) => a - b), cap, ...(metalCap && { metal_cap: metalCap }) };
  return Object.keys(drawn).length ? { ...order, drawn, seed } : order;
}

// ---------------------------------------------------------------- packing

// What can be packed: "layers", or "nets" that repeat in all directions. Rods
// and sheets repeat by themselves where the net does not.
export function packable() {
  const own = { rod: 1, sheet: 2 }[repeatingKind()] ?? 0;
  return { 2: "layers", 3: "nets" }[Math.min(3, state.net.periodicity + own)];
}

// Only what applies and differs from the usual.
function packing() {
  const { stacking, slip, direction, spacing, nets, inverted } = state.packing;
  if (packable() === "nets") return nets > 1 ? { nets, ...(inverted && { inverted }) } : {};
  if (packable() !== "layers" || (!stacking && spacing === null)) return {};
  const order = { stacking: stacking || "eclipsed" };
  if (SLIPPED.includes(stacking) && slip !== PACKING.slip) order.slip = slip;
  if (SLIPPED.includes(stacking) && direction !== null) order.direction = direction;
  return spacing === null ? order : { ...order, spacing };
}

const packingIn = (order) => Object.fromEntries(Object.keys(PACKING).filter((name) => name in order)
  .map((name) => [name, order[name]]));

export function setPacking(wanted = {}) {
  state.packing = { ...PACKING, ...wanted };
  // Layers are built like that.
  if (state.packing.stacking === "eclipsed") state.packing.stacking = "";
}

export const withoutPacking = (order) => Object.fromEntries(Object.entries(order).filter(([name]) => !(name in PACKING)));

// ------------------------------------------- several blocks at a place
//
// The first one is the block of the single structure, so that nothing gets
// lost between both. An empty text stands for an edge without a linker.

const keyOf = ({ kind, type }) => `${kind} ${type}`;

export function allChosen(place) {
  const first = blockOfType(place) ?? (place.kind === "edge" ? "" : undefined);
  return [first, ...(state.extra.get(keyOf(place)) ?? [])].filter((block) => block !== undefined);
}

export function chooseAll(place, blocks) {
  const [first, ...rest] = new Set(blocks);
  put(place, first);
  if (rest.length) state.extra.set(keyOf(place), rest);
  else state.extra.delete(keyOf(place));
}

// Takes away what does not go with the first blocks any more.
export function pruneExtra() {
  const all = new Map(places().map((place) => [keyOf(place), place]));
  for (const [key, blocks] of state.extra) {
    const place = all.get(key);
    const first = place && allChosen(place)[0];
    const kept = !place ? [] : blocks.filter((block) => block !== first && (block === "" ? place.kind === "edge"
      : suits(place, block) && (place.kind === "edge" || repeats(block) === repeats(first))));
    if (kept.length) state.extra.set(key, kept);
    else state.extra.delete(key);
  }
}

// What remains ticked besides the blocks of a single structure.
export function othersThan({ nodes, edges }) {
  return new Map(places().map((place) => {
    const single = (place.kind === "node" ? nodes : edges)[place.type] ?? "";
    return [keyOf(place), allChosen(place).filter((block) => block !== single)];
  }));
}

export const countCombinations = () => places().reduce((product, place) => product * allChosen(place).length, 1);

// --------------------------------------------------- what fits where

// The kind of block that repeats where a net does not, by its periodicity.
const REPEATING = { 1: "sheet", 2: "rod" };
const HOME = {
  rod: "a layer net, such as hcb or sql, or edges that go on in one direction, as in etb",
  sheet: "the net stack, or edges that go on in two directions",
};
// Periods of a rod that the builder takes together until all numbers are whole.
const MAX_PERIODS = 4;

// The edges at every node, twice if both of their ends are there.
let wiring = {};

function edgesAt(slot) {
  if (wiring.net !== state.net) {
    wiring = { net: state.net, at: new Map(state.net.nodes.map((node) => [node.slot, []])) };
    for (const { slot: edge, symmetry_type: type, ends } of state.net.edges) {
      const [a, b] = ends.map((end) => end.slot);
      wiring.at.get(a).push({ edge, type: String(type), to: b });
      wiring.at.get(b).push({ edge, type: String(type), to: a });
      wiring.at.set(edge, [a, b]);
    }
  }
  return wiring.at.get(slot);
}

// What is asked for every block in a list is worked out once.
let answers = {};

function once(question, place, answer) {
  const key = JSON.stringify([state.nodes, state.edges, state.slots, state.along, [...state.divided]]);
  if (answers.key !== key || answers.net !== state.net) answers = { key, net: state.net, known: new Map() };
  const name = `${question} ${place.kind} ${place.type} ${place.index}`;
  if (!answers.known.has(name)) answers.known.set(name, answer());
  return answers.known.get(name);
}

const distinct = (values) => [...new Map(values.map((value) => [JSON.stringify(value), value])).values()];
const blockOn = (slot) => chosen(placeOfSlot(slot)) || undefined;
const pointsAt = (slot) => factsOf(blockOn(slot)).connection_points;
const repeatsAt = (slot) => Boolean(blockOn(slot)) && repeats(blockOn(slot));
// The slots that get the block of a place.
const slotsFor = (place) => (place.index === undefined ? slotsOf(place).filter((slot) => !(slot in state.slots)) : [place.index]);

// Whether rods or sheets are left when something else goes on a place.
const areOthersRepeating = (place) => once("others", place, () => {
  const own = new Set(slotsFor(place));
  for (const each of strandOf(place) && place.index === undefined ? strandOf(place).strands.flat() : []) own.add(each);
  return state.net.nodes.some(({ slot }) => !own.has(slot) && repeatsAt(slot));
});

// The connection points of a rod for each neighbor, if all get the same.
function shareAt(slot) {
  if (!repeatsAt(slot)) return undefined;
  const share = pointsAt(slot) / typeOfSlot(slot).connections;
  return Number.isInteger(share) ? share : undefined;
}

// How many bonds some edges may have together. Those without a linker have one
// each, or two with a linker that is still to come. `sums` are the numbers.
function addUp(bonds) {
  const known = bonds.filter((n) => n !== undefined);
  const sum = known.reduce((a, b) => a + b, 0);
  const open = bonds.length - known.length;
  return { sums: open ? [sum + open, sum + 2 * open] : [sum], open, known: known.length };
}

// The bonds of the edges beside each strand, by what is known of every edge.
const besideStrands = ({ classes, strands }, bondsOf) => distinct(strands.map((slots) => addUp(slots.flatMap(edgesAt)
  .filter(({ type }) => !classes.includes(type)).map(({ edge }) => bondsOf(edge)))));

const bondsOn = (edge) => (blockOn(edge) && !repeatsAt(edge) ? pointsAt(edge) / 2 : undefined);

const takesAll = (n, kind) => ({ sums, open, known }) => sums.some((sum) => sum > 0 && (kind === "sheet" ? sum === n : sum % n === 0))
  || (open > 0 && !known && n % open === 0);

const listed = (numbers) => [...new Set(numbers)].sort((a, b) => a - b).join(" or ");

function misfitOfRepeating(place, reference) {
  const { kind, connection_points: n } = factsOf(reference);
  const isIn3D = state.net.periodicity === 3;
  if (place.kind === "edge") {
    if (isIn3D && strandOf(place) && blockOfType(place) === reference) return "";
    return `${reference} is a ${kind}, which goes on nodes and not on edges`;
  }
  const points = `${reference} has ${plural(n, "connection point")} per period`;
  if (!isIn3D) {
    if (kind !== REPEATING[state.net.periodicity]) return `${reference} is a ${kind}, which needs ${HOME[kind]}`;
    return n >= place.connections ? "" : `${points}, too few for the ${place.connections} neighbors of ${placeName(place)}`;
  }
  if (!strandsAt(place).some((strand) => strand.kind === kind)) {
    return `${reference} is a ${kind}, which needs ${HOME[kind]}. A lower symmetry can set such edges apart`;
  }
  if (place.index !== undefined) return `${reference} is a ${kind}, which takes more than one slot. Choose it for the whole type`;
  const strand = wantedStrand(place);
  if (strand.kind !== kind) return `${reference} is a ${kind}, but ${describeStrand(strand)} would hold a ${strand.kind}`;
  // Linkers that are there already may have to go, as on a layer.
  const [now, beside] = once("beside", place, () => [bondsOn, () => undefined].map((each) => besideStrands(strand, each)));
  if ([now, beside].some((each) => each.every(takesAll(n, kind)))) return "";
  return `${points}, but a ${kind} along ${describeStrand(strand)} needs ${listed(beside.flatMap(({ sums }) => sums))}`;
}

// How a linker next to rods or sheets shares their connection points: "" if as
// they are, "uneven" if only over several periods, undefined if not at all.
const matchOfLinker = (place, n) => once(`linker ${n}`, place, () => (
  state.net.periodicity === 3 ? matchBesideStrands : matchBetweenRods)(place, n));

function matchBesideStrands(place, n) {
  const size = n / 2;
  if (!Number.isInteger(size)) return undefined;
  const edges = new Set(slotsFor(place));
  const bondsOf = (edge) => (edges.has(edge) ? size : bondsOn(edge));
  const nodes = [...new Set([...edges].flatMap(edgesAt))];
  const strands = new Set([...new Set(nodes.map(typeOfSlot))].map(strandOf).filter(Boolean));
  const fitsRods = [...strands].every((strand) => besideStrands(strand, bondsOf)
    .every(takesAll(factsOf(state.nodes[strand.node_types[0]]).connection_points, strand.kind)));
  const fitsNodes = nodes.filter((slot) => blockOn(slot) && !repeatsAt(slot)).every((slot) => {
    const { sums, open } = addUp(edgesAt(slot).map(({ edge }) => bondsOf(edge)));
    return open ? sums[0] <= pointsAt(slot) : sums[0] === pointsAt(slot);
  });
  return fitsRods && fitsNodes ? "" : undefined;
}

function matchBetweenRods(place, n) {
  const size = n / 2;
  const periods = repeatingKind() === "sheet" ? 1 : MAX_PERIODS;
  // The connection points of each rod at an edge for this neighbor.
  const shares = once("shares", place, () => distinct(slotsFor(place).map((edge) => edgesAt(edge).filter(repeatsAt)
    .map((slot) => pointsAt(slot) / typeOfSlot(slot).connections))));
  const levels = shares.map((rods) => {
    // Half of the points go to each side, and every point needs a partner.
    const serves = (share) => (Number.isInteger(share) ? share % size === 0 : size < share);
    if (Number.isInteger(size) && rods.every(serves)) return "";
    if (Number.isInteger(size) && rods.length === 2) return undefined;
    const whole = rods.filter(Number.isInteger);
    if (whole.length < rods.length) return undefined;
    const bonds = whole.length ? whole.reduce((a, b) => a + b, 0) * (2 / whole.length) : 1;
    for (let t = 1; t <= periods; t += 1) if ((t * bonds) % n === 0) return "uneven";
    return undefined;
  });
  return levels.includes(undefined) ? undefined : levels.find(Boolean) ?? "";
}

// The bonds that a finite node next to rods or sheets has on its edges.
const bondsAround = (place) => once("around", place, () => {
  const own = new Set(slotsFor(place));
  return distinct([...own].map((slot) => addUp(edgesAt(slot).map(({ edge, to }) => (
    state.net.periodicity === 3 ? bondsOn(edge) : own.has(to) ? undefined : shareAt(to))))));
});

// The same as for a linker.
function matchOfNode(place, n) {
  const around = bondsAround(place);
  if (state.net.periodicity === 3) return around.every(({ sums }) => sums.includes(n)) ? "" : undefined;
  const periods = repeatingKind() === "sheet" ? 1 : MAX_PERIODS;
  const levels = around.map(({ sums }) => {
    if (sums.some((sum) => sum % n === 0)) return "";
    if (sums.some((sum) => n % sum === 0 && n / sum <= periods)) return "";
    for (let t = 2; t <= periods; t += 1) if (sums.some((sum) => (t * sum) % n === 0)) return "uneven";
    return undefined;
  });
  return levels.includes(undefined) ? undefined : levels.find(Boolean) ?? "";
}

// Whether a single slot belongs to a rod or sheet, which is chosen for its type.
export const isPartOfStrand = (place) => place.index !== undefined && Boolean(strandOf(typeOfSlot(place.index)));

// Whether a block with a point for every neighbor can go on a node.
const takesShapes = (place) => !isPartOfStrand(place)
  && (!areOthersRepeating(place) || matchOfNode(place, place.connections) !== undefined);

// Says why a block cannot go somewhere; an empty text if it can.
export function misfit(place, reference) {
  if (repeats(reference)) return misfitOfRepeating(place, reference);
  const { connection_points: n } = factsOf(reference);
  const points = plural(n, "connection point");
  if (place.kind === "edge" && repeatingKind()) {
    return n > 1 && matchOfLinker(place, n) !== undefined ? ""
      : `${reference} has ${points}, which do not match those of the ${repeatingKind()}s in pairs`;
  }
  if (n === 1) return `${reference} has only 1 connection point, so it can only be a cap`;
  if (isPartOfStrand(place)) {
    return `${capitalize(placeName(place))} is a part of a ${repeatingKind()}, which has one block for all of its slots`;
  }
  if (place.kind === "node" && areOthersRepeating(place)) {
    return matchOfNode(place, n) !== undefined ? ""
      : `${reference} has ${points}, which do not match those of the ${repeatingKind()}s around ${placeName(place)}`;
  }
  return n === place.connections ? "" : `${reference} has ${points}, but ${placeName(place)} needs ${place.connections}`;
}

// Tells whether a block that suits a place shares the connection points of its
// neighbors, or gives them its own, unequally.
export function isUneven(place, reference) {
  const { connection_points: n } = factsOf(reference);
  if (repeats(reference)) return state.net.periodicity !== 3 && !sharesEqually(place, reference);
  if (place.kind === "edge") return Boolean(repeatingKind() && matchOfLinker(place, n));
  return areOthersRepeating(place) && Boolean(matchOfNode(place, n));
}

// Whether the nodes at an edge can do without a linker.
export const canBeEmpty = (place) => {
  if (state.net.periodicity !== 3 || !repeatingKind()) return true;
  return matchOfLinker(place, 2) !== undefined;
};

export const suits = (place, reference) => Boolean(factsOf(reference)) && !misfit(place, reference);

// Bundled linkers for rods and sheets would only repeat what the others offer.
export const isOffered = (place, reference) => suits(place, reference)
  && (kindOf(reference) !== "linker"
    || (place.kind === "edge" && (repeatingKind() || nameOf(chosen(place) ?? "") === reference)));

export const fitOf = (place, reference) => {
  if (isMirrored(reference)) return undefined;
  if (isFile(reference)) return state.uploads.get(reference)?.fits[place.type];
  const fits = state.fits.get(place.type);
  return fits?.get(fits.has(reference) ? reference : reference.replace(/[A-Z][a-z]?$/, "*"));
};

const sharesEqually = (place, reference) => factsOf(reference).connection_points % place.connections === 0;

// Takes away what cannot stay after a block was put on a node. Returns a
// sentence for each. Linkers come first, as nodes have to match them.
export function removeMisfits(place) {
  const notes = [];
  const all = [...places(), ...Object.keys(state.slots).map(Number).map(placeOfSlot)]
    .sort((a, b) => (a.kind === "node") - (b.kind === "node"));
  for (const other of all) {
    const block = chosen(other);
    if (!block || isSamePlace(other, place) || suits(other, block)) continue;
    put(other, undefined);
    notes.push(`${block} was removed from ${placeName(other)}, as its connection points do not match those of the `
      + `${other.kind === "edge" ? "nodes" : `${repeatingKind() ?? "node"}s`}.`);
  }
  return notes.join(" ");
}

// Takes over blocks for the types and slots of the open net. Returns those
// that it has no place for.
export function takeBlocks(wanted) {
  const refused = [];
  const taken = [];
  for (const [kind, group] of Object.entries(LISTS)) {
    for (const [type, block] of Object.entries(wanted[group] ?? {})) {
      const place = kind === "slot" ? placeAt(Number(type)) : places().find((p) => p.kind === kind && p.type === type);
      const isEmpty = block === "" && place?.kind === "edge";
      const name = `${block || "no linker"} (${kind === "slot" ? "slot" : `${kind} type`} ${type})`;
      if (!place || !(isEmpty || factsOf(block))) refused.push(name);
      else if (!isEmpty || kind === "slot") {
        state[group][type] = block;
        if (!isEmpty) taken.push({ place, block, name });
      }
    }
  }
  // What else fits depends on the rods, and the nodes on the linkers.
  const isLaid = (place, block) => place.kind === "edge" || !repeats(block) || !strandsAt(place).length
    || place.index !== undefined || strandOf(place);
  const rank = ({ place, block }) => (place.kind === "edge" ? 1 : repeats(block) ? 0 : 2);
  for (const { place, block, name } of taken.sort((a, b) => rank(a) - rank(b))) {
    if (chosen(place) !== block) continue; // gone with a rod
    if (isLaid(place, block) ? suits(place, block) : layAsWanted(place, block)) continue;
    refused.push(name);
    put(place, undefined);
  }
  return refused;
}

const placeAt = (slot) => (state.slotInfo.has(slot) ? placeOfSlot(slot) : undefined);

// Lays a rod for which no edges were given on the first strand that it fits.
function layAsWanted(place, block) {
  const isFree = ({ classes }) => classes.every((type) => [undefined, block].includes(blockOfClass(type)));
  for (const strand of strandsAt(place).filter(isFree)) {
    state.along[place.type] = strandKey(strand);
    if (suits(place, block)) {
      lay(strand, block);
      return true;
    }
  }
  delete state.along[place.type];
  return false;
}

// ------------------------------------------- the same blocks on a new net

// The block of every slot, with the slot it has in a single cell.
function blockAt(slot) {
  const block = chosen(placeOfSlot(slot));
  return { block: block ?? "", turn: state.turns[slot] };
}

// Finds for the slots of a net, which differs from the open one in its cells
// or its symmetry, the slot of the open one that they repeat.
function originOf(newCells) {
  const [a, b, c] = state.spec.cells;
  const [, newB, newC] = newCells;
  const n = state.slotInfo.size / (a * b * c);
  return (slot) => {
    const cell = Math.floor(slot / n);
    const [x, y, z] = [Math.floor(cell / (newB * newC)), Math.floor(cell / newC) % newB, cell % newC];
    return (((x % a) * b + (y % b)) * c + (z % c)) * n + (slot % n);
  };
}

// The amounts for the types that one type falls into. The server draws the same
// share of several types as if they were one, so a number becomes the share
// that it is.
function amountsFor(types, amount, type) {
  if (types.length > 1 && !amount.endsWith("%")) {
    const all = state.missing?.drawn[type]?.[1]
      ?? slotsOfType(state.net, type).filter((slot) => canLose(slot) && !state.removed.has(slot)).length;
    if (all) return types.map((each) => [each, `${Number((100 * Math.min(1, amount / all)).toFixed(3))}%`]);
  }
  return types.map((each) => [each, amount]);
}

const mostFrequent = (values) => {
  const counts = new Map();
  for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
  return [...counts].reduce((best, each) => (each[1] > best[1] ? each : best))[0];
};

// What is out repeats with the cells, like the blocks. But if that is every
// node, somebody asks for more cells to have others left.
function carryDefects(net, origin) {
  const slots = [...net.nodes, ...net.edges].map(({ slot }) => slot);
  // The other periods of a rod or sheet are out as well, but nobody clicked them.
  const out = new Set([...state.removed, ...(state.missing?.slots ?? [])]);
  const isAll = state.net.nodes.every(({ slot }) => out.has(slot));
  const seen = new Set();
  const removed = slots.filter((slot) => {
    const old = origin(slot);
    if (!state.removed.has(old) || (isAll && seen.has(old))) return false;
    seen.add(old);
    return true;
  });
  const drawn = {};
  for (const [type, amount] of Object.entries(state.drawn)) {
    const old = new Set(slotsOfType(state.net, type));
    const key = type.startsWith("-") ? "symmetry_type" : "type";
    const places = isNodeType(type) ? net.nodes : net.edges;
    const types = [...new Set(places.filter(({ slot }) => old.has(origin(slot))).map((place) => String(place[key])))];
    Object.assign(drawn, Object.fromEntries(amountsFor(types, amount, type)));
  }
  return { removed, drawn };
}

// Describes the chosen blocks in terms of the types of such a net.
export function carryOver(net, cells) {
  const origin = originOf(cells);
  const memory = new Map();
  const at = (slot) => {
    const old = origin(slot);
    if (!memory.has(old)) memory.set(old, blockAt(old));
    return memory.get(old);
  };
  const wanted = { nodes: {}, edges: {}, slots: {}, turns: {}, extra: new Map() };
  const settle = (group, type, slots) => {
    const old = typeOfSlot(origin(slots[0]));
    wanted.extra.set(`${old.kind} ${type}`, state.extra.get(keyOf(old)) ?? []);
    const block = mostFrequent(slots.map((slot) => at(slot).block));
    if (block) group[type] = block;
    for (const slot of slots) if (at(slot).block !== block) wanted.slots[slot] = at(slot).block;
  };
  const isUniform = (slots) => new Set(slots.map((slot) => at(slot).block)).size < 2;
  const collect = (items, key) => {
    const groups = new Map();
    for (const item of items) groups.set(item[key], [...(groups.get(item[key]) ?? []), item.slot]);
    return groups;
  };
  for (const [type, slots] of collect(net.nodes, "type")) settle(wanted.nodes, type, slots);
  for (const [type, slots] of collect(net.edges, "type")) {
    const classes = collect(net.edges.filter((edge) => edge.type === type), "symmetry_type");
    if (!isUniform(slots) && [...classes.values()].every(isUniform)) {
      for (const [each, own] of classes) settle(wanted.edges, each, own);
    } else {
      settle(wanted.edges, type, slots);
    }
  }
  for (const { slot } of [...net.nodes, ...net.edges]) if (at(slot).turn) wanted.turns[slot] = at(slot).turn;
  Object.assign(wanted, carryDefects(net, origin), { seed: state.seed, cap: state.cap, metal_cap: state.metalCap });
  // What was compared holds for the slots, whatever their types are called.
  wanted.fits = new Map(net.nodes.map(({ slot, type }) => [
    String(type), state.fits.get(state.slotInfo.get(origin(slot)).type),
  ]).filter(([, fits]) => fits));
  return wanted;
}

export const mayMirror = () => Boolean(repeatingKind()) || state.canMirror;

// ------------------------------------------------- what the server is sent

export const newSpec = (name) => ({ name, cells: [1, 1, 1], symmetry: [], copies: null, sheets: 1, entry: null });

// How to open a net, with the text of the file it comes from.
export function netOrder(spec = state.spec) {
  const order = { topology: spec.name, supercell: spec.cells.join("x") };
  if (spec.symmetry.length) order.symmetry = spec.symmetry.join(".");
  if (spec.copies) order.copies = spec.copies;
  if (spec.sheets !== 1) order.sheets = spec.sheets;
  if (spec.entry !== null) order.entry = spec.entry;
  if (state.netFiles.has(spec.name)) order.uploads = { [spec.name]: state.netFiles.get(spec.name) };
  return order;
}

export const changedOptions = () => Object.fromEntries(
  Object.entries(state.options).filter(([name, value]) => value !== OPTIONS[name]),
);

export function selection() {
  const { nodes, edges, slots, turns, mirror } = state;
  return { ...netOrder(), nodes, edges, slots, turns, mirror, ...defects(), ...packing(), ...changedOptions() };
}

// The files that a request about some blocks needs.
export function filesOf(references) {
  const names = new Set(references.filter(Boolean).filter(isFile).map(nameOf));
  return Object.fromEntries([...names].map((name) => [name, state.uploads.get(name).text]));
}

// Everything a build depends on.
export function buildOrder() {
  const order = selection();
  const used = [...[order.nodes, order.edges, order.slots].flatMap(Object.values), order.cap, order.metal_cap];
  return { ...order, uploads: { ...order.uploads, ...filesOf(used) } };
}

// The same for all combinations of the chosen blocks.
export function batchOrder() {
  const order = buildOrder();
  const groups = { nodes: {}, edges: {} };
  const follows = { nodes: {}, edges: {} };
  for (const place of places()) {
    const blocks = allChosen(place);
    const leader = leaderOf(place);
    if (leader) follows[`${place.kind}s`][place.type] = Number(leader.type);
    else if (blocks.join() !== "") groups[`${place.kind}s`][place.type] = blocks;
  }
  const used = Object.values(groups).flatMap(Object.values).flat();
  const slots = Object.fromEntries(Object.entries(order.slots).map(([slot, block]) => [slot, [block]]));
  const hasFollowers = Object.values(follows).some((group) => Object.keys(group).length);
  return { ...order, ...groups, slots, ...(hasFollowers && { follows }), uploads: { ...order.uploads, ...filesOf(used) } };
}

// The type of nodes that has the choice of rods for a place on their strand.
function leaderOf(place) {
  const nodes = strandOf(place)?.node_types.map(nodePlace) ?? [];
  const leader = nodes.find((node) => state.extra.has(keyOf(node))) ?? nodes[0];
  return leader && !isSamePlace(leader, place) ? leader : undefined;
}

// The files among some blocks that hold a rod or sheet. The server is not
// always sent the files themselves.
export const endlessFiles = () => {
  const used = [...[state.nodes, state.edges, state.slots].flatMap(Object.values), ...[...state.extra.values()].flat()];
  return [...new Set(used.filter((block) => isFile(block) && repeats(block)).map(nameOf))];
};

// The order for one combination, equal to that of the single structure.
export function orderOf(order, places, references) {
  const { endless, follows = {}, ...single } = { ...order, nodes: {}, edges: {}, slots: {} };
  places.forEach(([group, key], i) => {
    // An edge without a linker is one that nobody has chosen anything for.
    if (references[i] || group === "slots") single[group][key] = references[i];
  });
  for (const [group, types] of Object.entries(follows)) {
    for (const [type, leader] of Object.entries(types)) single[group][type] = single.nodes[leader];
  }
  const used = new Set([single.topology, nameOf(single.cap ?? ""), nameOf(single.metal_cap ?? ""), ...["nodes", "edges", "slots"].flatMap(
    (group) => Object.values(single[group]).map(nameOf),
  )]);
  single.uploads = Object.fromEntries(Object.entries(order.uploads ?? {}).filter(([name]) => used.has(name)));
  return single;
}

// The net and the choices that an order came from.
export function readOrder(order) {
  const { nodes = {}, edges = {}, slots = {}, turns = {}, mirror, removed, drawn, seed, cap, metal_cap, uploads = {} } = order;
  const spec = {
    ...newSpec(order.topology),
    cells: order.supercell.split("x").map(Number),
    symmetry: order.symmetry?.split(".") ?? [],
    copies: order.copies ?? null,
    sheets: order.sheets ?? 1,
    entry: order.entry ?? null,
  };
  const options = Object.fromEntries(Object.keys(OPTIONS).filter((name) => name in order).map((name) => [name, order[name]]));
  return { spec, wanted: { nodes, edges, slots, turns, mirror, removed, drawn, seed, cap, metal_cap, options, packing: packingIn(order) }, uploads };
}

// Text that is equal for equal orders, in whichever sequence they were chosen.
export function fingerprint(order) {
  const sorted = (value) => (value && typeof value === "object" && !Array.isArray(value)
    ? Object.entries(value).sort(([a], [b]) => (a < b ? -1 : 1)).map(([key, each]) => [key, sorted(each)]) : value);
  return JSON.stringify(sorted(order));
}

// Names of results that a selection must not have, as they are of others.
export function takenTitles() {
  const own = fingerprint(buildOrder());
  return [...state.titles].filter(([, order]) => order !== own).map(([title]) => title);
}

// ----------------------------------------------- address and stored files

const LISTS = { node: "nodes", edge: "edges", slot: "slots" };

export function writeAddress({ push = false } = {}) {
  const { spec, options } = state;
  if (!spec) {
    // Only the part of the page is known, not a net.
    history.replaceState(null, "", state.area === "one" ? "/" : `?area=${state.area}`);
    return;
  }
  const query = new URLSearchParams({ net: spec.name });
  for (const name of ["copies", "entry"]) if (spec[name] !== null) query.set(name, spec[name]);
  if (spec.sheets !== 1) query.set("sheets", spec.sheets);
  if (spec.cells.some((n) => n !== 1)) query.set("cells", spec.cells.join("x"));
  if (spec.symmetry.length) query.set("symmetry", spec.symmetry.join("."));
  if (state.area !== "one") query.set("area", state.area);
  for (const [prefix, group] of Object.entries(LISTS)) {
    for (const [type, block] of Object.entries(state[group])) query.set(`${prefix}.${type}`, block);
  }
  for (const [key, blocks] of state.extra) {
    const name = key.replace(" ", ".");
    if (!query.has(name)) query.set(name, ""); // the first one is no linker
    for (const block of blocks) query.append(name, block);
  }
  for (const [slot, turn] of Object.entries(state.turns)) query.set(`turn.${slot}`, turn.join("."));
  const { removed = [], drawn = {}, seed = 1, cap = "H", metal_cap: metalCap } = defects();
  if (removed.length) query.set("removed", removed.join("."));
  for (const [type, amount] of Object.entries(drawn)) query.set(`drawn.${type}`, amount);
  if (seed !== 1) query.set("seed", seed);
  if (cap !== "H") query.set("cap", cap);
  if (metalCap) query.set("metal_cap", metalCap);
  for (const [name, value] of Object.entries(packing())) query.set(name, value);
  for (const name of Object.keys(changedOptions())) query.set(name, options[name]);
  if (state.mirror !== "auto") query.set("mirror", state.mirror);
  if (state.arrangement !== 1) query.set("arrangement", state.arrangement);
  const address = `?${query}`;
  if (address === location.search) return;
  history[push ? "pushState" : "replaceState"](null, "", address);
}

// A number of linkers or nodes, or a share of them, as the server takes it.
export const isAmount = (text) => /^([1-9]\d{0,4}|(\d{1,2}(\.\d{1,3})?|100)%)$/.test(text) && parseFloat(text) > 0;

export function readAddress(address = location.search) {
  const query = new URLSearchParams(address);
  const matching = (name, pattern) => (pattern.test(query.get(name) ?? "") ? query.get(name) : null);
  const number = (name, pattern) => (matching(name, pattern) === null ? null : Number(query.get(name)));
  const spec = {
    ...newSpec(query.get("net")),
    copies: number("copies", /^[1-9]\d{0,2}$/),
    entry: number("entry", /^\d{1,5}$/),
    sheets: number("sheets", /^[1-9]$/) ?? 1,
    symmetry: matching("symmetry", /^(\d{1,3}|P1)(\.(\d{1,3}|P1))*$/)?.split(".") ?? [],
    cells: matching("cells", /^[1-9]x[1-9]x[1-9]$/)?.split("x").map(Number) ?? [1, 1, 1],
  };
  const wanted = { nodes: {}, edges: {}, slots: {}, turns: {}, drawn: {}, options: {}, extra: new Map() };
  for (const [key, value] of query) {
    const [, prefix, type] = /^(node|edge|slot|turn|drawn)\.(.+)$/.exec(key) ?? [];
    if (prefix === "turn" && /^\d+(\.\d+)*$/.test(value)) wanted.turns[type] = value.split(".").map(Number);
    else if (prefix === "drawn" && isAmount(value)) wanted.drawn[type] = value;
    else if (LISTS[prefix] && !(type in wanted[LISTS[prefix]])) wanted[LISTS[prefix]][type] = value;
    else if (LISTS[prefix]) wanted.extra.set(`${prefix} ${type}`, [...(wanted.extra.get(`${prefix} ${type}`) ?? []), value]);
  }
  const accuracy = number("accuracy", /^([1-9]|1[0-2])$/);
  const gap = number("gap", /^\d{1,2}(\.\d{1,4})?$/);
  if (accuracy) wanted.options.accuracy = accuracy;
  if (gap >= 0.1) wanted.options.gap = gap;
  const most = number("max_enlarged_atoms", /^\d{1,5}$/);
  if (most !== null) wanted.options.max_enlarged_atoms = most;
  for (const name of ["optimize_orientation", "settle"]) {
    if (query.get(name) === "false") wanted.options[name] = false;
  }
  if (query.get("symmetrize") === "true") wanted.options.symmetrize = true;
  wanted.removed = matching("removed", /^\d{1,6}(\.\d{1,6})*$/)?.split(".").map(Number) ?? [];
  wanted.seed = number("seed", /^\d{1,6}$/) ?? 1;
  wanted.cap = query.get("cap");
  wanted.metal_cap = query.get("metal_cap");
  wanted.packing = readPacking(matching, number);
  wanted.mirror = matching("mirror", /^(allow|forbid)$/);
  wanted.arrangement = number("arrangement", /^[1-9]\d?$/);
  const area = matching("area", /^(many|crystal)$/) ?? "one";
  return { spec: spec.name ? spec : null, wanted, area };
}

function readPacking(matching, number) {
  const length = /^\d{1,3}(\.\d{1,6})?$/;
  const found = {
    stacking: matching("stacking", /^(eclipsed|inclined|serrated|staggered|abc)$/),
    slip: number("slip", length),
    direction: number("direction", /^-?\d{1,3}(\.\d{1,6})?$/),
    spacing: number("spacing", length) || null,
    nets: number("nets", /^([1-9]|1\d|20)$/),
    inverted: matching("inverted", /^true$/) && true,
  };
  return Object.fromEntries(Object.entries(found).filter(([, value]) => value !== null));
}

// Own files stay in this browser tab, so that reloading the page keeps them.
export function storeFiles() {
  try {
    sessionStorage.setItem("uploads", JSON.stringify([...state.uploads].map(([name, { text }]) => [name, text])));
    sessionStorage.setItem("nets", JSON.stringify([...state.netFiles]));
  } catch {
    // Without storage they last until the page is reloaded.
  }
}

export function storedFiles(key) {
  try {
    return JSON.parse(sessionStorage.getItem(key)) ?? [];
  } catch {
    return [];
  }
}
