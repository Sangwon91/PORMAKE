// Pictures to keep: larger than the screen if wanted, and without what is
// around the model.

import { clamp, quasiRandom } from "./math.js";
import { PROBE_DIRECTIONS } from "./raster.js";

export const LARGEST = 4096; // pixels along each side
// Large pictures are traced in strips, because the sums of all samples would
// need too much memory. The denoiser looks this far beyond the edge of a strip.
const STRIP_PIXELS = 1.6e6;
const OVERLAP = 64;
// Samples for each pixel: fewer in large pictures, where noise is finer.
const samplesFor = (nPixels) => Math.round(clamp(1.28e8 / nPixels, 32, 128));
const FIRST_CHECK = 16;
const BUDGET = 20; // milliseconds of each frame, more than usual, as someone waits
const FRAMES = 32; // of the picture for motion, where path tracing is not possible
const PIXELS_AT_ONCE = 1.5e6; // of these, so that small pictures do not wait for the screen
const PROBE_FRAMES = 3;

// Waits for the next frame, and ends the work if it can no longer succeed.
export async function nextFrame({ gl }, signal) {
  await new Promise((resolve) => { requestAnimationFrame(resolve); });
  signal?.throwIfAborted();
  if (gl.isContextLost()) throw new Error("The graphics processor was reset. Please try again.");
}

// Path tracing of `scene` as seen by `view`. `uniforms` holds light and lens.
async function trace({ gpu, path }, uniforms, view, options) {
  const { width, height, noise, report, signal, strip = STRIP_PIXELS, samples = samplesFor(width * height) } = options;
  const { gl } = gpu;
  const whole = gpu.target({ width, height, formats: ["RGBA16F"], linear: true });
  const rows = Math.max(16, Math.floor(strip / width) - 2 * OVERLAP);
  try {
    for (let bottom = 0; bottom < height; bottom += rows) {
      const low = Math.max(0, bottom - OVERLAP);
      const high = Math.min(height, bottom + rows + OVERLAP);
      const part = (high - low) / height;
      path.begin({
        ...uniforms, uTan: [view.tan[0], view.tan[1] * part], uShift: [0, (1 - 2 * low / height - part) / part],
        uWindow: [0, low / height, 1, part],
      }, { width, height: high - low, samples, noise, check: FIRST_CHECK });
      while (!path.isDone) {
        await nextFrame(gpu, signal);
        gpu.timer.poll();
        path.step(BUDGET);
        report(Math.min(1, (bottom + rows * Math.min(1, path.pass / samples)) / height));
      }
      path.develop();
      const count = Math.min(rows, height - bottom);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, path.smoothed[2].framebuffer);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, whole.framebuffer);
      gl.blitFramebuffer(0, bottom - low, width, bottom - low + count, 0, bottom, width, bottom + count, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    }
  } catch (error) {
    gpu.release(whole);
    throw error;
  } finally {
    path.stop();
  }
  return whole;
}

// The same from the picture for motion.
async function draw({ gpu, raster }, viewOf, lens, { width, height, report, signal }) {
  raster.resize(width, height);
  while (!raster.probe(Math.ceil(PROBE_DIRECTIONS / PROBE_FRAMES))) await nextFrame(gpu, signal);
  const atOnce = Math.max(1, Math.floor(PIXELS_AT_ONCE / (width * height)));
  let view;
  for (let i = 0; i < FRAMES; i += 1) {
    const [x, y] = quasiRandom(i);
    view = viewOf([(2 * x - 1) / width, (2 * y - 1) / height]);
    raster.render(view, { isStill: i > 0, share: 1 / (i + 1) });
    report((i + 1) / FRAMES);
    if ((i + 1) % atOnce === 0) await nextFrame(gpu, signal);
  }
  return { texture: raster.focus(view, lens), isBorrowed: true };
}

// Returns a canvas with the picture. `stage` holds what draws: gpu, raster, path, finish, scene,
// camera, studio and lens. `report` is told which share is done.
export async function drawPicture(stage, options) {
  const { gpu, raster, path, finish, scene, camera, studio, lens } = stage;
  const { width, height } = options;
  const viewOf = (shift) => camera.view(scene, { hasTable: studio.hasTable, shift });
  const view = viewOf();
  const light = path
    ? await trace(stage, {
      ...raster.lightUniforms(view), uEye: view.eye, uRight: view.right, uUp: view.up, uBack: view.back,
      uParallel: false, uAperture: lens.aperture, uFocus: lens.focus,
    }, view, options)
    : await draw(stage, viewOf, lens, options);
  const { gl } = gpu;
  const shown = gpu.target({ width, height, formats: ["RGBA8"] });
  const data = new Uint8ClampedArray(4 * width * height);
  finish.develop(shown, light.texture, { exposure: studio.exposure, isForFile: true });
  gl.bindFramebuffer(gl.FRAMEBUFFER, shown.framebuffer);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gpu.release(shown, light.isBorrowed ? null : light);
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  canvas.getContext("2d").putImageData(new ImageData(data, width, height), 0, 0);
  return canvas;
}

// The same as a PNG.
export async function takePicture(stage, options) {
  const canvas = await drawPicture(stage, options);
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("The browser could not write the picture."))), "image/png");
  });
}
