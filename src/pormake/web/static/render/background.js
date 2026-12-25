// Calls the functions of worker.js, beside the page if the browser allows it.

export class Background {
  #worker = null;
  #count = 0;
  #waiting = new Map();

  // The worker starts with the first task.
  compute(task, input) {
    this.#worker ??= this.#start();
    this.#count += 1;
    const id = this.#count;
    return new Promise((resolve, reject) => {
      this.#waiting.set(id, { resolve, reject });
      this.#worker.postMessage({ id, task, input });
    });
  }

  // Ends the worker. What still waits for a result gets the error.
  stop(error) {
    this.#worker?.terminate();
    this.#fail(error);
  }

  #start() {
    const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    worker.addEventListener("message", ({ data: { id, result, error } }) => {
      const { resolve, reject } = this.#waiting.get(id);
      this.#waiting.delete(id);
      if (error) reject(new Error(error));
      else resolve(result);
    });
    worker.addEventListener("error", (event) => this.#fail(new Error(event.message || "The worker of the 3D view stopped.")));
    return worker;
  }

  #fail(error) {
    const waiting = [...this.#waiting.values()];
    this.#waiting.clear();
    this.#worker = null;
    for (const { reject } of waiting) reject(error);
  }
}
