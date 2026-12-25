// Pictures of scenes that are not on the screen, for example many small ones.

import { ALONG_B, Camera, readPlace } from "./camera.js";
import { Background } from "./background.js";
import { readNumber } from "./check.js";
import { Finish } from "./finish.js";
import { Gpu } from "./gl.js";
import { OwnScene } from "./own.js";
import { PathTracer } from "./path.js";
import { LARGEST, drawPicture } from "./picture.js";
import { Raster } from "./raster.js";
import { makeStudio, readStudio } from "./studio.js";

/**
 * Draws pictures of parts without showing them. One painter is enough for any
 * number of pictures, and browsers allow only few views and painters at a time.
 */
export class Painter {
  stage = null; // what draws
  #background = new Background();
  #last = Promise.resolve();
  #end = new AbortController();

  /**
   * One picture. Those that are asked for at the same time are drawn one after
   * the other, and not as long as the page is hidden.
   *
   * @param {Part[]} parts as for `Viewer.showParts`
   * @param {object} options
   * @param {number} options.width in pixels, like `height`
   * @param {number} options.height
   * @param {string|object} [options.studio] "bright", "dark", "transparent" or
   *   an object like those in `STUDIOS`
   * @param {boolean} [options.isTraced] by path tracing, which takes much longer
   * @param {number[]} [options.turn] of the camera, like `target`, `distance` and
   *   `elevation` in `Viewer.look`; without the target or the distance, the parts
   *   fill the picture
   * @param {AbortSignal} [options.signal] can end the work
   * @returns {Promise<HTMLCanvasElement>}
   */
  paint(parts, { width, height, studio = "bright", isTraced = false, signal = null, ...place } = {}) {
    const work = async () => {
      this.#end.signal.throwIfAborted();
      signal?.throwIfAborted();
      for (const [name, size] of Object.entries({ width, height })) readNumber(size, `The ${name}`, { low: 16, high: LARGEST });
      const both = signal ? AbortSignal.any([signal, this.#end.signal]) : this.#end.signal;
      return this.#paint(new OwnScene(parts), { width: Math.round(width), height: Math.round(height), signal: both }, {
        studio: makeStudio(readStudio(studio, ["bright", "dark", "transparent"])), isTraced, place: readPlace(place),
      });
    };
    const picture = this.#last.then(work);
    this.#last = picture.catch(() => {});
    return picture;
  }

  /** Gives back what the painter holds. What is not finished fails. */
  destroy() {
    const error = new DOMException("The painter was destroyed.", "AbortError");
    this.#end.abort(error);
    this.#background.stop(error);
    this.stage?.gpu.destroy();
    this.stage = null;
  }

  // Made with the first picture, and again if the browser took it away.
  #prepare() {
    if (this.stage && !this.stage.gpu.gl.isContextLost()) return this.stage;
    const gpu = new Gpu(Object.assign(document.createElement("canvas"), { width: 1, height: 1 }));
    this.stage = { gpu, raster: new Raster(gpu), finish: new Finish(gpu), path: null };
    return this.stage;
  }

  async #paint(scene, size, { studio, isTraced, place }) {
    const stage = this.#prepare();
    const { gpu, raster } = stage;
    const camera = Object.assign(new Camera(), { aspect: size.width / size.height, elevation: place.elevation ?? new Camera().elevation });
    Object.assign(camera, camera.fit(scene, { turn: place.turn ?? ALONG_B }), place);
    raster.setStudio(studio);
    raster.setScene(scene);
    // The noise of a picture does not depend on the pictures before it.
    Object.assign(raster, { lastView: null, nFrames: 0 });
    const canTrace = isTraced && gpu.hasFloatTargets;
    if (canTrace || scene.hasGlass) raster.setTree(await this.#background.compute("tree", scene.solids()));
    size.signal.throwIfAborted();
    if (canTrace) {
      stage.path ??= new PathTracer(gpu);
      raster.resize(size.width, size.height);
      // It learns where the light comes from.
      raster.render(camera.view(scene, { hasTable: studio.hasTable }), { isStill: true });
    }
    return drawPicture({
      ...stage, path: canTrace ? stage.path : null, scene, camera, studio, lens: { focus: 1, aperture: 0 },
    }, { noise: 0.02, report: () => {}, ...size });
  }
}
