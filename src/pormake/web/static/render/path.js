// The picture at rest: path tracing in small steps, so that the computer
// stays usable, and stopping when nothing gets better any more.

import { PATH, PREPARE, REST, RESTORE, SMOOTH } from "./glsl-path.js";
import { Program } from "./gl.js";

const ROUNDS = 5; // of the denoiser
const FIRST_CHECK = 64; // samples before the noise is judged

export class PathTracer {
  constructor(gpu, { budget = 13, tile = 128 } = {}) {
    Object.assign(this, { gpu, budget, tileSize: tile });
    const make = (name, fragment) => new Program(gpu, { name, fragment });
    this.programs = {
      path: make("path", PATH), prepare: make("prepare", PREPARE), smooth: make("smooth", SMOOTH),
      restore: make("restore", RESTORE), rest: make("rest", REST),
    };
    this.costOfPixel = 2e-5; // milliseconds, corrected by measuring
    this.isRunning = false;
  }

  get isReady() {
    return Object.values(this.programs).every((program) => program.isReady) && Boolean(this.nodes);
  }

  setTree(tree) {
    const { gpu } = this;
    gpu.release(this.nodes, this.solids);
    this.nodes = tree && gpu.table(tree.nodes);
    this.solids = tree && gpu.table(tree.solids);
    this.isRunning = false;
  }

  // Starts a new picture. `uniforms` holds camera, studio and scene.
  // `noise` is what may be left at the end, relative to the brightness.
  begin(uniforms, { width, height, samples = 1024, noise = 0.012 }) {
    this.#resize(width, height);
    Object.assign(this, { uniforms, nSamples: samples, noise, isRunning: true, isDone: false, pass: 0 });
    this.passStarted = performance.now();
    const { tiles } = this;
    for (const tile of tiles) Object.assign(tile, { samples: 0, isDone: false });
    this.next = 0;
    this.check = null;
    this.generation = (this.generation ?? 0) + 1;
  }

  stop() {
    this.isRunning = false;
  }

  #resize(width, height) {
    if (this.width === width && this.height === height && this.sums) return;
    const { gpu } = this;
    this.dispose();
    Object.assign(this, { width, height });
    this.columns = Math.ceil(width / this.tileSize);
    this.rows = Math.ceil(height / this.tileSize);
    this.sums = [0, 1, 2].map(() => gpu.texture({ width, height, format: "RGBA32F" }));
    const scratch = Math.min(this.tileSize, Math.max(width, height));
    this.scratch = gpu.target({ width: scratch, height: scratch, formats: ["RGBA32F", "RGBA32F", "RGBA32F"] });
    this.counts = gpu.texture({ width: this.columns, height: this.rows, format: "R32F" });
    this.rest = gpu.target({ width: this.columns, height: this.rows, formats: ["RGBA32F"] });
    const light = { width, height, formats: ["RGBA16F"], linear: true };
    this.smoothed = [0, 1, 2].map(() => gpu.target(light));
    this.tiles = [];
    for (let y = 0; y < this.rows; y += 1) {
      for (let x = 0; x < this.columns; x += 1) {
        const corner = [x * this.tileSize, y * this.tileSize];
        const size = [Math.min(this.tileSize, width - corner[0]), Math.min(this.tileSize, height - corner[1])];
        this.tiles.push({ index: y * this.columns + x, corner, size });
      }
    }
    // What is in the middle comes first.
    const away = ({ corner, size }) => Math.hypot(corner[0] + size[0] / 2 - width / 2, corner[1] + size[1] / 2 - height / 2);
    this.tiles.sort((a, b) => away(a) - away(b));
  }

  dispose() {
    this.gpu.release(...(this.sums ?? []), this.scratch, this.counts, this.rest, ...(this.smoothed ?? []));
    this.sums = null;
  }

  // The number of samples that every pixel has at least.
  get samples() {
    return this.isDone ? this.pass : Math.max(0, this.pass);
  }

  #trace({ corner, size, samples }) {
    const { gpu, sums, scratch } = this;
    const { gl } = gpu;
    gl.viewport(0, 0, size[0], size[1]);
    this.programs.path.set({ uCorner: corner, uSample: samples });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, scratch.framebuffer);
    sums.forEach(({ texture }, i) => {
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + i);
      gl.activeTexture(gl.TEXTURE0 + 15);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, corner[0], corner[1], 0, 0, size[0], size[1]);
    });
  }

  // Works for about as long as the budget allows. Returns whether a further
  // pass over the whole picture is complete.
  step(budget = this.budget) {
    const { gpu, tiles } = this;
    const { gl, timer } = gpu;
    if (!this.isRunning || this.isDone || timer.running.length > 1) return false;
    const chosen = [];
    let pixels = 0;
    let isComplete = false;
    while (this.next < tiles.length) {
      const tile = tiles[this.next];
      const more = tile.size[0] * tile.size[1];
      if (chosen.length && (pixels + more) * this.costOfPixel > budget) break;
      this.next += 1;
      if (tile.isDone) continue;
      chosen.push(tile);
      pixels += more;
    }
    if (chosen.length) {
      gl.disable(gl.BLEND);
      gl.disable(gl.DEPTH_TEST);
      timer.measure(() => {
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.scratch.framebuffer);
        this.programs.path.use({
          ...this.uniforms, uNodes: this.nodes, uSolids: this.solids, uSum0: this.sums[0], uSum1: this.sums[1],
          uSum2: this.sums[2], uSize: [this.width, this.height],
        });
        for (const tile of chosen) this.#trace(tile);
      }, (time) => {
        if (time === null || time <= 0) return;
        const cost = time / pixels;
        // Quick to become careful, slow to become bold.
        this.costOfPixel = cost > this.costOfPixel ? cost : 0.8 * this.costOfPixel + 0.2 * cost;
      });
      for (const tile of chosen) tile.samples += 1;
    }
    if (this.next >= tiles.length) {
      this.next = 0;
      this.pass += 1;
      isComplete = true;
      if (this.pass >= this.nSamples || tiles.every((tile) => tile.isDone)) this.isDone = true;
      else if (this.pass >= FIRST_CHECK && this.pass % 16 === 0) this.#judge();
    }
    this.#readRest();
    return isComplete;
  }

  #writeCounts() {
    const counts = new Float32Array(this.columns * this.rows);
    // In the middle of a pass, some tiles have one sample more.
    for (const { index, samples } of this.tiles) counts[index] = samples;
    this.gpu.write(this.counts, counts);
  }

  // Asks how much noise is left in every tile, without waiting for it.
  #judge() {
    if (this.check) return;
    const { gpu } = this;
    const { gl } = gpu;
    this.#writeCounts();
    gpu.fill(this.rest, this.programs.rest, {
      uSum0: this.sums[0], uSum1: this.sums[1], uCounts: this.counts, uTile: this.tileSize,
    });
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buffer);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, 16 * this.columns * this.rows, gl.STREAM_READ);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    gl.readPixels(0, 0, this.columns, this.rows, gl.RGBA, gl.FLOAT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this.check = { buffer, fence: gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0), generation: this.generation };
    gl.flush();
  }

  #readRest() {
    if (!this.check) return;
    const { gl } = this.gpu;
    const { buffer, fence, generation } = this.check;
    if (gl.clientWaitSync(fence, 0, 0) === gl.TIMEOUT_EXPIRED) return;
    if (generation === this.generation) {
      const rest = new Float32Array(4 * this.columns * this.rows);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buffer);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, rest);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      for (const tile of this.tiles) tile.isDone ||= rest[4 * tile.index] < this.noise;
    }
    gl.deleteSync(fence);
    gl.deleteBuffer(buffer);
    this.check = null;
  }

  // The picture so far, with less noise than the samples have.
  develop({ isPlain = false } = {}) {
    const { gpu, programs, sums, smoothed } = this;
    this.#writeCounts();
    gpu.gl.disable(gpu.gl.BLEND);
    const shared = { uSum0: sums[0], uSum1: sums[1], uSum2: sums[2], uCounts: this.counts, uTile: this.tileSize };
    let light = smoothed[0];
    if (!isPlain) {
      gpu.fill(smoothed[0], programs.prepare, shared);
      for (let round = 0; round < ROUNDS; round += 1) {
        const other = smoothed[(round + 1) % 2];
        gpu.fill(other, programs.smooth, { ...shared, uLight: light.texture, uStep: 1 << round });
        light = other;
      }
    }
    gpu.fill(smoothed[2], programs.restore, { ...shared, uLight: light.texture, uIsPlain: isPlain });
    return smoothed[2].texture;
  }
}
