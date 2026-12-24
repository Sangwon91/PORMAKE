// The last steps for both kinds of pictures: glare of the lens, film, and
// marks around what is chosen.

import { BLOOM_DOWN, BLOOM_UP, FILM } from "./glsl-finish.js";
import { Program } from "./gl.js";

const GLARE = 0.045;

export class Finish {
  constructor(gpu) {
    this.gpu = gpu;
    this.programs = {
      down: new Program(gpu, { name: "bloom down", fragment: BLOOM_DOWN }),
      up: new Program(gpu, { name: "bloom up", fragment: BLOOM_UP }),
      film: new Program(gpu, { name: "film", fragment: FILM }),
    };
    // Stand-ins, because every sampler of a program needs a texture of its type.
    this.noGeometry = gpu.texture({ width: 1, height: 1, format: "RGBA32UI" });
    this.noPrimitives = gpu.texture({ width: 1, height: 1, format: "RGBA32F" });
  }

  #resize(width, height) {
    if (this.width === width && this.height === height) return;
    const { gpu } = this;
    gpu.release(...(this.levels ?? []).flat());
    Object.assign(this, { width, height, levels: [] });
    let [w, h] = [width, height];
    // The glare is as wide as the same share of every picture.
    const count = Math.round(Math.log2(Math.min(w, h) / 25));
    for (let i = 0; i < count; i += 1) {
      [w, h] = [Math.ceil(w / 2), Math.ceil(h / 2)];
      const options = { width: w, height: h, formats: ["RGBA16F"], linear: true };
      this.levels.push([gpu.target(options), gpu.target(options)]);
    }
  }

  // Writes `color`, or a mixture of it and `from`, to a target or the canvas.
  // `marks` holds what is seen in each pixel, and the primitives with their marks.
  // Files begin with the upper row, and their colors do not contain the alpha.
  develop(target, color, { from = color, share = 1, exposure = 1, marks = null, isForFile = false } = {}) {
    const { gpu, programs } = this;
    this.#resize(color.width, color.height);
    gpu.gl.disable(gpu.gl.BLEND);
    let source = share > 0.5 ? color : from;
    for (const [down] of this.levels) {
      gpu.fill(down, programs.down, { uColor: source });
      source = down.texture;
    }
    for (let i = this.levels.length - 2; i >= 0; i -= 1) {
      const [down, up] = this.levels[i];
      gpu.fill(up, programs.up, { uColor: source, uFiner: down.texture, uSize: [up.width, up.height] });
      source = up.texture;
    }
    const { width, height } = target ?? gpu.canvas;
    gpu.fill(target, programs.film, {
      uColor: color, uFrom: from, uMix: share, uBloom: source, uGlare: this.levels.length ? GLARE : 0,
      uExposure: exposure, uSize: [width, height], uIsForFile: isForFile, uIsLinear: false,
      uHasMarks: Boolean(marks), uGeometry: marks?.geometry ?? this.noGeometry, uPrimitives: marks?.primitives ?? this.noPrimitives,
      uMark: marks?.color ?? [0, 0, 0], uMarkWidth: marks?.width ?? 0, uMarkShift: marks?.shift ?? [0, 0],
    });
  }
}
