// Small helpers that know nothing about nets and blocks.
//
// Text from the server or from files is only ever set as textContent.

export const $ = (id) => document.getElementById(id);

export function make(tag, properties = {}, ...children) {
  const element = Object.assign(document.createElement(tag), properties);
  element.append(...children);
  return element;
}

export function makeSvg(tag, attributes, ...children) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.append(...children);
  return element;
}

export async function request(path, { body, signal } = {}) {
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
    throw Object.assign(new Error(answer.error ?? `The server answered ${response.status}.`), {
      choices: answer.choices ?? {},
    });
  }
  return response;
}

export const requestJson = async (path, options) => (await request(path, options)).json();

// Yields the JSON lines of an answer as they arrive.
export async function* readLines(response) {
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
export async function reportTo(id, task) {
  $(id).textContent = "";
  try {
    return await task();
  } catch (error) {
    if (error.name !== "AbortError") $(id).textContent = error.message;
    return undefined;
  }
}

export const plural = (n, word, suffix = "s") => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : suffix}`;
export const capitalize = (text) => text[0].toUpperCase() + text.slice(1);
// Lets the numbers in a formula stand below the line.
export const formula = (text) => text.split(/(\d+)/)
  .map((part) => (/^\d/.test(part) ? make("sub", { textContent: part }) : part));

// Gives text to the browser as a file to keep.
export function saveFile(name, text, type = "text/plain") {
  const href = URL.createObjectURL(new Blob([text], { type }));
  make("a", { href, download: name }).click();
  // The browser has to read it first.
  setTimeout(() => URL.revokeObjectURL(href), 60000);
}

// In the narrow layout the next step may be below the fold.
export function revealIfNarrow(id) {
  if (window.matchMedia("(max-width: 1023px)").matches) $(id).scrollIntoView();
}
