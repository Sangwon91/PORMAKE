// Saves everything that somebody has chosen in one file, and opens it again.
//
// The address of the page holds all choices, so only the files are missing.
// Opening puts these where a reload finds them and then loads the page, so
// that a saved file is checked as strictly as any other one.

import { crystalToSave, isCrystal } from "./crystal.js";
import { isFile, isNetFile, state } from "./choices.js";
import { saveFile } from "./common.js";

const FORMAT = "pormake-web-1";
const MAX_BYTES = 4 * 1024 * 1024; // what browsers keep for a tab

export function saveWork() {
  const crystal = crystalToSave();
  const files = [...state.netFiles, ...[...state.uploads].map(([name, { text }]) => [name, text])];
  const work = { format: FORMAT, address: location.search, files: Object.fromEntries(files), crystal };
  const name = state.spec?.name ?? crystal?.filename ?? "work";
  saveFile(`${name.replace(/\.\w+$/, "")}.pormake.json`, JSON.stringify(work, null, 1), "application/json");
}

export async function openWork(file) {
  if (file.size > MAX_BYTES) throw new Error(`${file.name} is too large for a file that this page has saved.`);
  const { address, files, crystal } = read(file.name, await file.text());
  const entries = Object.entries(files);
  try {
    sessionStorage.setItem("uploads", JSON.stringify(entries.filter(([name]) => isFile(name))));
    sessionStorage.setItem("nets", JSON.stringify(entries.filter(([name]) => isNetFile(name))));
    sessionStorage.setItem("crystal", JSON.stringify(crystal));
  } catch {
    throw new Error("The browser has no room for the files of this work, or keeps nothing for this page.");
  }
  location.assign(`/${address}`);
}

function read(filename, text) {
  let work;
  try {
    work = JSON.parse(text);
  } catch { /* no work, see below */ }
  const { format, address, files, crystal } = work ?? {};
  const isWork = format === FORMAT && typeof address === "string" && /^(\?|$)/.test(address)
    && files && typeof files === "object" && Object.values(files).every((each) => typeof each === "string")
    && (crystal === null || isCrystal(crystal));
  if (!isWork) throw new Error(`${filename} was not saved by this page, or by another version of it.`);
  return work;
}
