// Frames of a view, from the first movement to the last ray.

import { quasiRandom } from "./math.js";
import { PathTracer } from "./path.js";

// Frames without a change until the full number of pixels is drawn, and until
// the picture for motion is smooth.
const PAUSE_FRAMES = 3;
const STILL_FRAMES = 24;
// As many as these take, with those in which the atoms learn what light they get.
export const FRAMES_AT_ONCE = 48;
// Samples of path tracing before they are shown, more of them for glass, and
// seconds to blend over.
const FIRST_SAMPLES = 8;
const FIRST_GLASS_SAMPLES = 24;
const BLEND = 0.5;
// Milliseconds between frames in motion that are still smooth, and how many frames
// are looked at together: fewer if they have taken so long already, but always
// enough that a single late one does not count.
const SMOOTH = 21;
const WATCHED_FRAMES = 6;
const WATCHED_TIME = 300;
const LEAST_FRAMES = 3;
// In motion there are at least as many pixels as an ordinary screen has. Only if
// frames take more milliseconds than this, there are fewer, down to a share of all.
const STANDSTILL = 60;
const LEAST_SCALE = 0.4;
// How much more pixels are tried when frames are smooth, and after how many times
// that they were, at the very most.
const GROWTH = 1.2;
const MOST_PATIENCE = 64;

// Share of a new frame in the picture in motion. Of 0.12, 0.2, 0.34 and 0.5, this
// one comes closest to the finished picture: more of the older frames blur it, and
// fewer leave rough edges.
const SHARE = 0.34;
// Frames without a change until parts that moved are taken to rest.
const SETTLE_FRAMES = 10;
// Frames that a sharp picture in motion consists of, if there is time for them.
const SHARP_FRAMES = 4;

// How much work a picture is worth. `scale` limits the pixels in motion
// relative to those of the screen, `rest` those at rest. After 256 samples, one
// pixel in 700 still changes by more than 8 of 255 steps. Sharp pictures have
// all pixels in motion, too, and nothing in them is left from earlier frames.
export const QUALITIES = {
  auto: { isTraced: true, scale: 1, rest: 1, samples: 256, noise: 0.03 },
  fast: { isTraced: false, scale: 0.7, rest: 0.7, samples: 0, noise: 0 },
  best: { isTraced: true, scale: 1, rest: 1, samples: 8192, noise: 0.004 },
  sharp: { isTraced: false, isSharp: true, scale: 1, rest: 1, samples: 0, noise: 0 },
};

export class Frames {
  constructor(viewer, settle) {
    this.viewer = viewer;
    this.settle = settle;
    viewer.still = 0; // frames since the last change
    viewer.scale = 1; // of the picture in motion, as measured
    viewer.paces = []; // milliseconds between the last frames in motion
    viewer.patience = 1; // how often these have to be smooth until there are more pixels
    viewer.nSmooth = 0; // how often they were
  }

  // Its programs are large, so they are only made for those who need them. It is
  // null where path tracing is not possible.
  preparePath() {
    const { viewer } = this;
    if (viewer.path === undefined) viewer.path = viewer.gpu.hasFloatTargets ? new PathTracer(viewer.gpu) : null;
  }

  // Whether rays can be traced, as far as the programs for it tell. If a browser
  // cannot run them, the picture for motion has to do.
  canTrace() {
    const { viewer } = this;
    try {
      viewer.path?.link();
    } catch (error) {
      console.warn(error.message);
      viewer.path = null;
      viewer.toolbar?.update();
    }
    return Boolean(viewer.path);
  }

  resize() {
    const { viewer } = this;
    const ratio = window.devicePixelRatio || 1;
    const { clientWidth, clientHeight } = viewer.element;
    if (!clientWidth || !clientHeight || viewer.isLost || viewer.exposure) return;
    const width = Math.round(clientWidth * ratio);
    const height = Math.round(clientHeight * ratio);
    if (viewer.canvas.width === width && viewer.canvas.height === height) return;
    Object.assign(viewer.canvas, { width, height });
    viewer.camera.aspect = width / height;
    this.wake();
  }

  get isTraced() {
    const { viewer } = this;
    return Boolean(viewer.path) && !viewer.isFlying && QUALITIES[viewer.choices.quality].isTraced;
  }

  drawNow(count) {
    const { viewer } = this;
    this.resize();
    cancelAnimationFrame(viewer.request);
    viewer.request = null;
    viewer.lastTime = performance.now();
    for (let i = 0; i < count && (i === 0 || viewer.request); i += 1) {
      cancelAnimationFrame(viewer.request);
      this.#frame(performance.now(), { isAtOnce: true, isLast: i === count - 1 });
    }
  }

  // To be called after every change: draws frames until nothing changes.
  wake() {
    const { viewer } = this;
    if (viewer.exposure) return;
    if (viewer.path?.isRunning || viewer.traced) this.#leaveRest();
    viewer.still = 0;
    this.go();
  }

  // The picture for motion goes on from the traced one, so nothing jumps.
  #leaveRest() {
    const { viewer } = this;
    viewer.path.stop();
    if (viewer.traced && viewer.share >= 1) {
      viewer.raster.continueFrom(viewer.traced);
      viewer.trust = 2;
    }
    viewer.traced = null;
  }

  go() {
    const { viewer } = this;
    if (viewer.request || document.hidden || viewer.isLost || viewer.exposure || viewer.isDestroyed) return;
    if (viewer.isDrawing) {
      viewer.isWanted = true;
      return;
    }
    viewer.lastTime = performance.now();
    viewer.request = requestAnimationFrame((time) => this.#frame(time));
  }

  #frame(time, { isAtOnce = false, isLast = true } = {}) {
    const { viewer } = this;
    viewer.request = null;
    const canDraw = () => viewer.scene && !document.hidden && !viewer.isLost && !viewer.exposure && viewer.canvas.width;
    if (!canDraw()) return;
    viewer.gpu.timer.poll();
    const seconds = Math.min(0.1, Math.max(0, time - viewer.lastTime) / 1000);
    if (!isAtOnce) this.#watch(time - viewer.lastTime);
    viewer.lastTime = time;
    if (viewer.camera.advance(seconds)) {
      if (viewer.path?.isRunning || viewer.traced) this.#leaveRest();
      viewer.still = 0;
      if (viewer.camera.jumped) viewer.raster.shiftHistory(viewer.camera.jumped);
    }
    // What the page changes now is drawn at once.
    viewer.isWanted = false;
    viewer.isDrawing = true;
    let isUnfinished = true;
    try {
      viewer.onFrame?.(seconds);
      if (!canDraw()) return;
      viewer.ruler.draw(viewer.camera);
      try {
        isUnfinished = this.#draw(time);
      } catch (error) {
        viewer.trouble = error.message;
        viewer.toolbar?.update();
        throw error;
      }
      if (viewer.isNew && (isLast || !(isUnfinished || viewer.isWanted))) {
        viewer.isNew = false;
        viewer.onDraw?.();
        if (!canDraw()) return;
      }
    } finally {
      viewer.isDrawing = false;
    }
    if (isUnfinished || viewer.isWanted) viewer.request = requestAnimationFrame((t) => this.#frame(t));
    else if (!viewer.planting) viewer.onRest?.(); // or it goes on when the tree is there
  }

  // Draws one frame. Returns whether there is more to do.
  #draw(time) {
    const { viewer } = this;
    if (viewer.isOld) {
      viewer.raster.updateScene();
      viewer.isOld = false;
    }
    if (viewer.still >= SETTLE_FRAMES && viewer.scene.isRough) {
      this.settle();
      viewer.still = PAUSE_FRAMES;
    }
    if (viewer.still < STILL_FRAMES) {
      this.#drawMoving();
      return true;
    }
    if (viewer.isStale && !viewer.traced) this.#develop(viewer.moving);
    const quality = QUALITIES[viewer.choices.quality];
    if (!this.isTraced || !viewer.raster.tree) return false;
    if (!viewer.path.isReady) return true;
    if (!this.canTrace()) return false;
    if (viewer.path.isDone && viewer.share >= 1 && viewer.traced) {
      if (viewer.isStale) this.#develop(viewer.traced);
      return false;
    }
    this.#drawResting(time, quality);
    return true;
  }

  // Light to the picture on the screen.
  #develop(light, options = {}) {
    const { viewer } = this;
    viewer.isStale = false;
    viewer.isNew = true; // for the page
    viewer.finish.develop(null, light, { exposure: viewer.studio.exposure, marks: viewer.marksOnPicture(), ...options });
  }

  // One frame of the picture for motion.
  #drawMoving() {
    const { viewer } = this;
    const { raster, canvas } = viewer;
    const quality = QUALITIES[viewer.choices.quality];
    const isFull = viewer.still >= PAUSE_FRAMES;
    const measured = viewer.scale;
    const scale = isFull ? quality.rest : quality.isSharp ? 1 : Math.min(quality.scale, measured);
    raster.resize(Math.round(scale * canvas.width), Math.round(scale * canvas.height));
    const isStill = viewer.still > 0;
    viewer.trust = Math.max(1, (viewer.trust ?? 1) * 0.93);
    // A sharp picture gets fewer frames where others get fewer pixels.
    const nFrames = quality.isSharp && !isStill ? Math.max(1, Math.round(SHARP_FRAMES * measured ** 2)) : 1;
    const isProbed = raster.probe(isStill ? 8 : 4, !isStill);
    let view;
    for (let k = 0; k < nFrames; k += 1) {
      const [jx, jy] = quasiRandom(raster.nFrames % 1024);
      const { width, height } = raster.screens;
      view = this.view([(2 * jx - 1) / width, (2 * jy - 1) / height]);
      const share = isStill ? Math.max(1 / (viewer.still + 1), 1 / 32) : nFrames > 1 ? 1 / (k + 1) : SHARE;
      raster.render(view, { isStill: isStill || k > 0, share, trust: viewer.trust });
    }
    viewer.moving = raster.focus(view, this.lens());
    this.#develop(viewer.moving);
    viewer.still = isProbed || !isStill ? viewer.still + 1 : viewer.still;
  }

  // Fewer pixels when frames come too late, and more again when they are smooth.
  // The clock of the graphics processor does not help: it runs slower when there is
  // little to do, and told 60 ms of frames that came every 17 ms.
  #watch(interval) {
    const { viewer } = this;
    if (viewer.still > 1) {
      viewer.paces = [];
      return;
    }
    viewer.paces.push(interval);
    const isLong = viewer.paces.length >= LEAST_FRAMES && viewer.paces.reduce((a, b) => a + b) > WATCHED_TIME;
    if (viewer.paces.length < WATCHED_FRAMES && !isLong) return;
    const middle = viewer.paces.sort((a, b) => a - b)[viewer.paces.length >> 1];
    viewer.paces = [];
    if (middle > SMOOTH) {
      this.#shrink(middle);
      return;
    }
    viewer.nSmooth += 1;
    if (viewer.scale === 1 || viewer.nSmooth < viewer.patience) return;
    viewer.nSmooth = 0;
    viewer.scale = Math.min(1, GROWTH * viewer.scale);
  }

  // `time` is what a frame takes, in milliseconds. After each time that there were
  // too many pixels, it takes longer until more are tried, or the picture would
  // change between sharp and blurred all the time.
  #shrink(time) {
    const { viewer } = this;
    // A sharp picture has fewer frames instead, which costs no pixels.
    const isEnough = time < STANDSTILL && !QUALITIES[viewer.choices.quality].isSharp;
    const least = isEnough ? Math.max(LEAST_SCALE, 1 / (window.devicePixelRatio || 1)) : LEAST_SCALE;
    const scale = Math.max(least, viewer.scale * Math.max(0.6, Math.sqrt(SMOOTH / 1.3 / time)));
    viewer.nSmooth = 0;
    if (scale >= viewer.scale) return;
    viewer.scale = scale;
    viewer.patience = Math.min(MOST_PATIENCE, 2 * viewer.patience);
  }

  view(shift = [0, 0]) {
    const { viewer } = this;
    return viewer.camera.view(viewer.scene, { hasTable: viewer.studio.hasTable, shift });
  }

  // Some more samples of path tracing, blended over the picture for motion.
  #drawResting(time, { samples, noise }) {
    const { viewer } = this;
    const { path } = viewer;
    if (!path.isRunning) {
      path.begin(this.#traceUniforms(), { width: viewer.canvas.width, height: viewer.canvas.height, samples, noise });
      viewer.share = 0;
      viewer.shownSamples = 0;
    }
    const isComplete = path.step();
    if (path.pass < (viewer.scene.hasGlass || viewer.scene.nFaces ? FIRST_GLASS_SAMPLES : FIRST_SAMPLES)) return;
    if (!viewer.shownSamples) viewer.blendStart = time;
    const share = Math.min(1, (time - viewer.blendStart) / 1000 / BLEND);
    // The picture changes less and less, so it is shown less and less often.
    const isNews = isComplete && (path.isDone || path.pass >= 1.2 * viewer.shownSamples);
    if (!isNews && share === viewer.share && !viewer.isStale) return;
    if (isNews) {
      viewer.shownSamples = path.pass;
      viewer.traced = path.develop();
    }
    viewer.share = share;
    this.#develop(viewer.traced, { from: viewer.moving, share });
  }

  #traceUniforms() {
    const { viewer } = this;
    const view = this.view();
    const lens = this.lens();
    return {
      ...viewer.raster.lightUniforms(view), uEye: view.eye, uRight: view.right, uUp: view.up, uBack: view.back,
      uTan: view.tan, uShift: [0, 0], uParallel: false, uAperture: lens.aperture, uFocus: lens.focus,
    };
  }

  lens() {
    const { viewer } = this;
    if (viewer.isFlying) return { focus: 1, aperture: 0 };
    const { distance } = viewer.camera;
    const { radius } = viewer.scene;
    // Sharp in the front third, and a little soft at the far end.
    const focus = Math.max(0.3 * distance, distance - 0.35 * radius);
    return { focus, aperture: viewer.choices.depthOfField ? 0.0055 * focus : 0 };
  }
}
