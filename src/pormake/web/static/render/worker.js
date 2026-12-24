// Does long calculations beside the page, so that it never stops.

import { packPrimitives } from "./bvh.js";
import { findPassage, findPores } from "./pores.js";

const TASKS = {
  tree: packPrimitives,
  pores: findPores,
  passage: findPassage,
};

self.addEventListener("message", ({ data: { id, task, input } }) => {
  try {
    const result = TASKS[task](input);
    const buffers = Object.values(result ?? {}).filter(ArrayBuffer.isView).map((view) => view.buffer);
    self.postMessage({ id, result }, buffers);
  } catch (error) {
    self.postMessage({ id, error: error.message });
  }
});
