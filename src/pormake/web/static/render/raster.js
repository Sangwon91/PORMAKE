// The picture while something moves: light, shadows and lens of a whole frame.

import { ALBEDO_SIZE, albedoTable } from "./albedo.js";
import { COPY, LENS, TEMPORAL } from "./glsl-finish.js";
import {
  GEOMETRY, GLASS_SHADE, LIGHT, OCCLUSION, PANE_FRAGMENT, PANE_SHADE, PANE_VERTEX, PANES_OVER, PRIMITIVE_FRAGMENT,
  PRIMITIVE_VERTEX, PROBES, SMALLER, SMOOTH_OCCLUSION, STUDIO_LAYERS, STUDIO_MAP, TABLE_SHADE, UNDERSIDE,
} from "./glsl-raster.js";
import { Program } from "./gl.js";
import {
  add, basis, conjugate, cross, dot, luminance, multiplyMatrices, orthographic, quasiRandom, rotate, scale, viewMatrix,
} from "./math.js";

export const PROBE_DIRECTIONS = 96;
const PROBE_PIXELS = 512;
const UNDERSIDE_CELLS = 48;

export class Raster {
  constructor(gpu, { isSmall = gpu.isSlow } = {}) {
    this.gpu = gpu;
    const make = (name, fragment, options = {}) => new Program(gpu, { name, fragment, ...options });
    this.make = make;
    const drawn = { vertex: PRIMITIVE_VERTEX };
    this.programs = {
      ids: make("ids", PRIMITIVE_FRAGMENT, drawn),
      depths: make("depths", PRIMITIVE_FRAGMENT, { ...drawn, defines: { OUTPUT_NOTHING: 1 } }),
      middles: make("middles", PRIMITIVE_FRAGMENT, { ...drawn, defines: { OUTPUT_NOTHING: 1, MIDDLE: 1 } }),
      colors: make("colors", PRIMITIVE_FRAGMENT, { ...drawn, defines: { OUTPUT_COLOR: 1 } }),
      geometry: make("geometry", GEOMETRY),
      occlusion: make("occlusion", OCCLUSION),
      smoothOcclusion: make("smooth occlusion", SMOOTH_OCCLUSION),
      studio: make("studio", STUDIO_MAP),
      probes: make("probes", PROBES),
      underside: make("underside", UNDERSIDE),
      tableShade: make("table shade", TABLE_SHADE),
      panes: make("panes", PANE_FRAGMENT, { vertex: PANE_VERTEX }),
      paneShade: make("shade of panes", PANE_SHADE, { vertex: PANE_VERTEX }),
      glassShade: make("shade of glass", GLASS_SHADE, drawn),
      panesOver: make("panes over", PANES_OVER),
      temporal: make("temporal", TEMPORAL),
      lens: make("lens", LENS),
      copy: make("copy", COPY),
    };
    // The software renderer of the tests has to get along with less.
    this.shadowSize = isSmall ? 256 : 1024;
    this.cells = isSmall ? 24 : UNDERSIDE_CELLS;
    this.shadeSize = isSmall ? 32 : 64;
    this.albedo = gpu.texture({
      width: ALBEDO_SIZE, height: ALBEDO_SIZE, format: "RG16F", linear: true, data: albedoTable(),
    });
    const studioSize = isSmall ? 64 : 128;
    this.studioMap = gpu.texture({
      width: studioSize, height: studioSize, layers: STUDIO_LAYERS, format: "RGBA16F", linear: true,
    });
    this.studioLayers = gpu.layerTargets(this.studioMap);
    this.lightPrograms = new Map();
    this.underDepth = gpu.target({ width: 4 * this.cells, height: 4 * this.cells, depth: true });
    this.underside = gpu.target({ width: this.cells, height: this.cells, formats: ["RG16F"] });
    this.tableShade = gpu.target({ width: this.shadeSize, height: this.shadeSize, formats: ["R16F"], linear: true });
    this.#makeShadows();
    this.nFrames = 0;
    this.screens = null;
  }

  // A layer for the highest parts that each box sees, and one with smaller maps
  // of the same, with the lowest parts under the main light beside them.
  #makeShadows() {
    this.gpu.release(this.shadows, ...(this.shadowLayers ?? []));
    this.shadows = this.gpu.texture({
      width: this.shadowSize, height: this.shadowSize, layers: 4, format: "DEPTH_COMPONENT32F",
    });
    this.shadowLayers = this.gpu.layerTargets(this.shadows, { isDepth: true });
  }

  // The program for the light, with no more than a scene needs.
  #lightProgram(defines) {
    const key = Object.keys(defines).filter((name) => defines[name]).join();
    if (!this.lightPrograms.has(key)) {
      const chosen = Object.fromEntries(Object.entries(defines).filter(([, isOn]) => isOn).map(([name]) => [name, 1]));
      this.lightPrograms.set(key, this.make(`light ${key}`, LIGHT, { defines: chosen }));
    }
    return this.lightPrograms.get(key);
  }

  // The tree of bvh.js, with which rays go through glass.
  setTree(tree) {
    this.#dropTree();
    this.tree = { nodes: this.gpu.table(tree.nodes), solids: this.gpu.table(tree.solids) };
  }

  #dropTree() {
    this.gpu.release(this.tree?.nodes, this.tree?.solids);
    this.tree = null;
  }

  setScene(scene, light = null) {
    this.light = light;
    const { gpu } = this;
    gpu.release(this.primitives, this.palette, this.probes, this.faces);
    this.scene = scene;
    this.#dropTree();
    this.faces = gpu.table(scene.faces);
    if (scene.hasGlass || scene.nFaces) this.#makeTints();
    this.primitives = gpu.table(scene.primitives);
    this.palette = gpu.table(scene.palette);
    this.sent = { faces: scene.faces, palette: scene.palette };
    this.shadowAxes = null; // the shadows are those of another scene
    // One pixel for each sphere: what it sees of the sky, and what else.
    this.probes = gpu.target({
      width: 2048, height: Math.max(1, Math.ceil(scene.nSpheres / 2048)), formats: ["RGBA16F", "RGBA16F"],
    });
    this.#clearProbes();
  }

  #clearProbes() {
    const { gpu } = this;
    this.probedLight = this.light;
    gpu.bind(this.probes);
    gpu.gl.clearColor(0, 0, 0, 0);
    gpu.gl.clear(gpu.gl.COLOR_BUFFER_BIT);
    this.nProbed = 0;
  }

  // Choose the resolution on the first frame and at rest. Crossing the size
  // limit back and forth during a drag must not allocate a texture per frame.
  #sizeShadows() {
    if (this.shadowSize < 1024) return;
    const wanted = (this.light ?? this.scene).radius > 40 ? 2048 : 1024;
    if (wanted !== this.shadowSize) {
      this.shadowAxes = null;
      this.shadowSize = wanted;
      this.#makeShadows();
    }
  }

  // Sends changed primitives, and faces and palette if the scene has new ones. If
  // more than marks changed, a new tree is needed.
  updateScene({ isMarkOnly = false } = {}) {
    if (!isMarkOnly) this.#dropTree();
    for (const name of ["faces", "palette"]) {
      if (this.scene[name] === this.sent[name]) continue;
      this.gpu.release(this[name]);
      this[name] = this.gpu.table(this.scene[name]);
      this.sent[name] = this.scene[name];
    }
    if (this.hasTint) this.#makeTints();
    this.gpu.write(this.primitives, padded(this.scene.primitives, this.primitives));
  }

  setStudio(studio) {
    this.studio = studio;
    this.roomTint = scale(studio.room.mean, 1 / luminance(studio.room.mean));
    // The mean over all directions; a quarter of it arrives on a surface.
    const mean = [...studio.room.mean];
    for (const { size, color } of studio.lights) {
      const share = (0.78 * 4 * size[0] * size[1]) / (4 * Math.PI);
      for (let k = 0; k < 3; k += 1) mean[k] += share * color[k];
    }
    this.meanLight = mean;
    const { gpu } = this;
    gpu.gl.disable(gpu.gl.BLEND);
    this.studioLayers.forEach((layer, i) => {
      gpu.fill(layer, this.programs.studio, { ...studio.uniforms(), uAlbedo: this.albedo, uLayer: i, uSize: [layer.width, layer.height] });
    });
    this.#lightProgram({ MIRROR: this.hasMirror }); // the compiler can start with it
  }

  // What glass keeps from the light of each box.
  #makeTints() {
    if (this.tints) return;
    const size = this.shadowSize < 1024 ? 128 : 512;
    this.tints = this.gpu.texture({ width: size, height: size, layers: 3, format: "RGBA16F", linear: true });
    this.tintLayers = this.gpu.layerTargets(this.tints);
  }

  resize(width, height) {
    if (this.screens?.width === width && this.screens?.height === height) return;
    const { gpu } = this;
    const old = this.screens;
    const half = [Math.ceil(width / 2), Math.ceil(height / 2)];
    const light = { width, height, formats: ["RGBA16F"], linear: true };
    this.screens = {
      width,
      height,
      ids: gpu.target({ width, height, formats: ["R32UI"], depth: true }),
      geometry: gpu.target({ width, height, formats: ["RGBA32UI"] }),
      occlusion: [0, 1].map(() => gpu.target({ width: half[0], height: half[1], formats: ["R8"] })),
      light: gpu.target(light),
      panes: null, // made when there are some
      panesOver: null,
      history: [0, 1].map(() => gpu.target(light)),
      lens: gpu.target(light),
      mirrorIds: gpu.target({ width: half[0], height: half[1], formats: ["R32UI"], depth: true }),
      mirrorGeometry: gpu.target({ width: half[0], height: half[1], formats: ["RGBA32UI"] }),
      mirror: gpu.target({ width: half[0], height: half[1], formats: ["RGBA16F"], linear: true }),
    };
    if (old) {
      // The last picture goes on in the new size.
      gpu.release(this.screens.history[0]);
      this.screens.history[0] = { ...old.history[0], isBorrowed: true };
      this.#release(old, old.history[0]);
    }
  }

  #release(screens, kept = null) {
    const targets = Object.values(screens).flat().filter((one) => one?.framebuffer && one !== kept);
    this.gpu.release(...targets);
  }

  // `kept` is 1 to draw what is not of glass, 2 for glass, and 3 for both.
  #draw(program, values, { isMirrored = false, kept = 1, isLayered = false } = {}) {
    const { gl } = this.gpu;
    const { nSpheres, nCylinders } = this.scene;
    if (!isLayered) {
      gl.enable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
    }
    program.use({ uPrimitives: this.primitives, uPalette: this.palette, uSpheres: nSpheres, uKept: kept, ...values });
    program.set({ uFirst: 0 });
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, nSpheres);
    if (!nCylinders) return;
    program.set({ uFirst: nSpheres });
    gl.enable(gl.CULL_FACE);
    gl.cullFace(isMirrored ? gl.BACK : gl.FRONT);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 14, nCylinders);
    gl.disable(gl.CULL_FACE);
  }

  // A camera without perspective that sees the lit part from a direction.
  #from(toward, right = null, pixels = this.shadowSize / SMALLER, light = this.light) {
    let { center, radius } = light ?? this.scene;
    const [x, y] = right ? [right, null] : basis(toward);
    const up = y ?? cross(toward, x);
    // The small and large maps must both move by whole texels. Keep the
    // snapped center with each map, since the weaker lamps take turns.
    if (light) {
      const step = 2 * radius / pixels;
      for (const axis of [x, up]) {
        const at = dot(center, axis);
        center = add(center, scale(axis, Math.round(at / step) * step - at));
      }
    }
    const matrix = viewMatrix(center, x, up, toward);
    return {
      center, radius, toward,
      right: x,
      up,
      projection: multiplyMatrices(orthographic(radius, radius, -radius, radius), matrix),
      uniforms(size) {
        return {
          uEye: add(center, scale(toward, radius)), uRight: x, uUp: up, uBack: toward, uTan: [radius, radius],
          uShift: [0, 0], uParallel: true, uSize: [size, size], uCorner: [0, 0], uProjection: this.projection,
        };
      },
    };
  }

  // Looks at the model from some more directions, to learn how much of the
  // sky each atom sees. Returns whether that is done.
  probe(count, isMoving = false) {
    if (!isMoving) this.#sizeShadows();
    // Reuse the sky seen by each atom through a drag. Take a fresh set of
    // directions only when the sphere stops, or before the very first one.
    if (!this.nProbed) this.probedLight = this.light;
    else if (!isMoving && this.probedLight !== this.light) this.#clearProbes();
    if (this.nProbed >= PROBE_DIRECTIONS || !this.scene.nSpheres || this.studio.isInside) return true;
    const { gpu } = this;
    const { gl } = gpu;
    const size = this.shadowSize < 1024 ? 128 : PROBE_PIXELS;
    this.probeView ??= gpu.target({ width: size, height: size, formats: ["RGBA8"], depth: true });
    for (let k = 0; k < count && this.nProbed < PROBE_DIRECTIONS; k += 1) {
      const [u, v] = quasiRandom(this.nProbed);
      const z = 1 - 2 * u;
      const s = Math.sqrt(1 - z * z);
      const view = this.#from([s * Math.cos(2 * Math.PI * v), s * Math.sin(2 * Math.PI * v), z], null, size, this.probedLight);
      gpu.bind(this.probeView);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      this.#draw(this.programs.colors, view.uniforms(size));
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gpu.fill(this.probes, this.programs.probes, {
        uPrimitives: this.primitives, uSpheres: this.scene.nSpheres, uDepth: this.probeView.depth,
        uColors: this.probeView.texture, uProjection: view.projection, uToward: view.toward, uRight: view.right,
        uUp: view.up, uBias: (3 * view.radius) / size,
      });
      gl.disable(gl.BLEND);
      this.nProbed += 1;
    }
    return this.nProbed >= PROBE_DIRECTIONS;
  }

  // Panes add up in both textures of the current target.
  #drawPanes(program, values) {
    const { gl } = this.gpu;
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    program.use({ uFaces: this.faces, uPalette: this.palette, ...values });
    gl.drawArrays(gl.TRIANGLES, 0, 3 * this.scene.nFaces);
    gl.disable(gl.BLEND);
  }

  // Shadow maps of the three boxes, and the shade below the model. In motion,
  // only the main light has a new one in every frame; the others take turns,
  // which nobody sees.
  #castShadows(view, isAll) {
    const { gpu, studio } = this;
    const { gl } = gpu;
    const inverse = conjugate(view.turn);
    const isDue = (k) => isAll || this.nFrames % 3 === k;
    this.shadowAxes ??= [];
    studio.lights.forEach((light, i) => {
      if (i > 0 && !isDue(i)) return;
      const from = this.#from(rotate(inverse, light.direction), rotate(inverse, light.right));
      gpu.bind(this.shadowLayers[i]);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      this.#draw(this.programs.middles, from.uniforms(this.shadowSize));
      this.#castSmaller(i, from);
      if (i === 0 && studio.hasTable) {
        gl.clearDepth(0);
        gl.depthFunc(gl.GREATER);
        this.#castSmaller(3, from);
        gl.depthFunc(gl.LESS);
        gl.clearDepth(1);
      }
      if (this.hasTint) this.#castTint(this.tintLayers[i], from);
      this.shadowAxes[i] = from;
    });
    if (!studio.hasTable || !isDue(0)) return;
    // In a moving sphere one pixel of the shade spans exactly two cells of
    // the underside. Both grids then stay put as the sphere moves.
    const below = this.#from(scale(view.skyward, -1), rotate(inverse, [1, 0, 0]), this.cells / 2);
    const { center, radius } = below;
    this.tableReach = this.light ? 2 * radius * this.shadeSize / this.cells : 3 * radius;
    this.tableCenter = center;
    gpu.bind(this.underDepth);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    this.#draw(this.programs.depths, below.uniforms(this.underDepth.width));
    const middle = dot(view.skyward, center);
    gpu.fill(this.underside, this.programs.underside, {
      uDepth: this.underDepth.depth, uCell: 4, uSpan: 2 * radius,
      uLowest: view.height - (middle - radius),
    });
    gpu.fill(this.tableShade, this.programs.tableShade, {
      uUnderside: this.underside.texture, uHalf: radius, uReach: this.tableReach,
      uSize: [this.shadeSize, this.shadeSize],
    });
  }

  #castSmaller(place, from) {
    const { gpu } = this;
    const { gl } = gpu;
    const small = this.shadowSize / SMALLER;
    gpu.bind(this.shadowLayers[3]);
    gl.viewport(place * small, 0, small, small);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(place * small, 0, small, small);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    this.#draw(this.programs.middles, { ...from.uniforms(small), uCorner: [place * small, 0] });
    gl.disable(gl.SCISSOR_TEST);
  }

  #castTint(target, from) {
    const { gpu, programs, studio } = this;
    const { gl } = gpu;
    gpu.bind(target);
    gl.disable(gl.DEPTH_TEST);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const values = from.uniforms(target.width);
    if (this.scene.nFaces) this.#drawPanes(programs.paneShade, values);
    if (!this.scene.hasGlass) return;
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    this.#draw(programs.glassShade, { ...studio.uniforms(), ...values }, { kept: 2, isLayered: true });
    gl.disable(gl.BLEND);
  }

  get hasMirror() {
    return this.studio.hasTable && this.studio.floor.index > 1;
  }

  get hasTint() {
    return this.scene.hasGlass || this.scene.nFaces > 0;
  }

  #cameraUniforms(view, { width, height }) {
    return {
      uEye: view.eye, uRight: view.right, uUp: view.up, uBack: view.back, uTan: view.tan, uShift: view.shift,
      uParallel: false, uSize: [width, height], uProjection: view.projection,
    };
  }

  // What each pixel of a view shows.
  #see(view, ids, geometry, options = {}) {
    const { gpu, studio } = this;
    const { gl } = gpu;
    gpu.bind(ids);
    gl.clearBufferuiv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    this.#draw(this.programs.ids, this.#cameraUniforms(view, ids), { ...options, kept: 3 });
    gpu.fill(geometry, this.programs.geometry, {
      ...this.#cameraUniforms(view, geometry), uPrimitives: this.primitives, uSpheres: this.scene.nSpheres,
      uIds: ids.texture, uTable: [...view.skyward, view.height], uHasTable: studio.hasTable && !options.isMirrored,
    });
  }

  lightUniforms(view) {
    const { scene, studio } = this;
    const { center, radius } = this.light ?? scene;
    const below = (p) => add(p, scale(view.skyward, view.height - dot(view.skyward, p)));
    return {
      ...studio.uniforms(),
      uStudio: view.studio,
      uPrimitives: this.primitives,
      uPalette: this.palette,
      uSpheres: scene.nSpheres,
      uAlbedo: this.albedo,
      uStudioMap: this.studioMap,
      uShadows: this.shadows,
      uShadowRight: this.shadowAxes.map((axes) => axes.right),
      uShadowUp: this.shadowAxes.map((axes) => axes.up),
      uShadowToward: this.shadowAxes.map((axes) => axes.toward),
      uShadowSphere: this.shadowAxes.map((axes) => [...axes.center, axes.radius]),
      uLocal: Boolean(this.light),
      uCenter: center,
      uRadius: radius,
      uOpen: this.probes.textures[0],
      uClosed: this.probes.textures[1],
      uProbeWeight: this.nProbed ? (4 * Math.PI) / this.nProbed : 0,
      uRoomTint: this.roomTint,
      uMeanLight: this.meanLight,
      uModelColor: scene.color,
      uFaces: this.faces,
      uFirstFace: scene.count,
      ...(this.tints ? { uTints: this.tints } : {}),
      ...(this.tree ? { uNodes: this.tree.nodes, uSolids: this.tree.solids } : {}),
      uTable: [...view.skyward, view.height],
      uTableShade: this.tableShade.texture,
      uTableReach: this.tableReach ?? 3 * radius,
      uShadePlace: below(this.tableCenter ?? center),
      uTablePlace: below(scene.center),
      uTableRadius: scene.radius,
    };
  }

  // Draws one frame. `share` is that of the new frame in the average, and
  // `isStill` tells that the view is that of the last frame.
  render(view, { share = 0.1, isStill = false, trust = 1 } = {}) {
    const { gpu, screens, programs, studio } = this;
    const frame = this.nFrames;
    this.nFrames += 1;
    this.shift = view.shift; // of what `screens` holds against the picture
    const isFirst = !this.shadowAxes;
    if (isFirst) this.#sizeShadows();
    if (isFirst || (!studio.isInside && (!isStill || this.isShadowOld))) this.#castShadows(view, isStill || isFirst);
    this.isShadowOld = !isStill && !isFirst;
    const light = this.lightUniforms(view);
    const { hasMirror } = this;
    if (hasMirror) {
      const mirrored = mirrorView(view);
      this.#see(mirrored, screens.mirrorIds, screens.mirrorGeometry, { isMirrored: true });
      gpu.fill(screens.mirror, this.#lightProgram({ TINT: this.hasTint }), {
        ...light, ...this.#cameraUniforms(mirrored, screens.mirror), uGeometry: screens.mirrorGeometry.texture,
        uOcclusion: this.#white(), uFrame: frame, uIsTransparent: true,
      });
    }
    this.#see(view, screens.ids, screens.geometry);
    const camera = this.#cameraUniforms(view, screens);
    gpu.fill(screens.occlusion[0], programs.occlusion, {
      ...camera, uGeometry: screens.geometry.texture, uReach: 1.8, uFrame: frame,
    });
    gpu.fill(screens.occlusion[1], programs.smoothOcclusion, {
      uGeometry: screens.geometry.texture, uOcclusion: screens.occlusion[0].texture, uFrame: frame,
    });
    const lightProgram = this.#lightProgram({
      TINT: this.hasTint, MIRROR: hasMirror, GLASS_SEEN: this.scene.hasGlass && Boolean(this.tree), INSIDE: studio.isInside,
    });
    gpu.fill(screens.light, lightProgram, {
      ...light, ...camera, uGeometry: screens.geometry.texture, uOcclusion: screens.occlusion[1].texture, uFrame: frame,
      ...(hasMirror ? { uMirror: screens.mirror.texture, uMirrorGeometry: screens.mirrorGeometry.texture } : {}),
    });
    const color = this.scene.nFaces ? this.#layPanes(view, camera) : screens.light.texture;
    const before = this.lastView ?? view;
    gpu.fill(screens.history[1], programs.temporal, {
      ...camera, uColor: color, uHistory: screens.history[0].texture,
      uGeometry: screens.geometry.texture, uBefore: before.steady, uTableBefore: tableMotion(before, view),
      uShare: this.lastView ? share : 1, uIsStill: isStill || !this.lastView, uTrust: trust,
    });
    if (screens.history[0].isBorrowed) {
      gpu.release(screens.history[0]);
      const { width, height } = screens;
      screens.history[0] = gpu.target({ width, height, formats: ["RGBA16F"], linear: true });
    }
    screens.history.reverse();
    this.lastView = view;
  }

  #layPanes(view, camera) {
    const { gpu, screens, programs, studio } = this;
    const { gl } = gpu;
    const { width, height, ids } = screens;
    screens.panes ??= gpu.target({ width, height, formats: ["RGBA16F", "RGBA16F"], depth: ids.depth });
    screens.panesOver ??= gpu.target({ width, height, formats: ["RGBA16F"], linear: true });
    gpu.bind(screens.panes);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(false);
    this.#drawPanes(programs.panes, { ...studio.uniforms(), ...camera, uStudio: view.studio });
    gl.depthMask(true);
    gpu.fill(screens.panesOver, programs.panesOver, {
      uColor: screens.light.texture, uHidden: screens.panes.textures[0], uAdded: screens.panes.textures[1],
    });
    return screens.panesOver.texture;
  }

  // The average of all frames through the lens.
  focus(view, { aperture, focus }) {
    const { gpu, screens, programs } = this;
    if (!aperture) return screens.history[0].texture;
    // No more than the blur of the furthest part, so that samples are dense.
    const { center, radius } = this.scene;
    const middle = dot(add(view.eye, scale(center, -1)), view.back);
    const blurAt = (z) => (0.5 * screens.height * aperture * Math.abs(z - focus)) / (z * focus * view.tan[1]);
    const widest = Math.max(1, ...[middle - radius, middle + radius].map((z) => blurAt(Math.max(z, view.near))));
    gpu.fill(screens.lens, programs.lens, {
      ...this.#cameraUniforms({ ...view, shift: [0, 0] }, screens), uColor: screens.history[0].texture,
      uGeometry: screens.geometry.texture, uAperture: aperture, uFocus: focus, uWidest: Math.min(widest, 0.012 * screens.height),
    });
    return screens.lens.texture;
  }

  // The model moved by a way that nobody shall see, because it looks the same.
  shiftHistory(way) {
    if (!this.lastView) return;
    const { steady } = this.lastView;
    this.lastView = { ...this.lastView, steady: multiplyMatrices(steady, translation(scale(way, -1))) };
  }

  // Takes another picture of the last view as the average so far.
  continueFrom(color) {
    const [target] = this.screens.history;
    this.gpu.gl.disable(this.gpu.gl.BLEND);
    this.gpu.fill(target, this.programs.copy, { uColor: color, uSize: [target.width, target.height] });
  }

  #white() {
    this.whitePixel ??= this.gpu.texture({
      width: 1, height: 1, format: "RGBA32F", data: new Float32Array([1, 1, 1, 1]),
    });
    return this.whitePixel;
  }
}

const translation = (way) => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...way, 1]);

const padded = (data, { width }) => {
  const rows = Math.ceil(data.length / 4 / width);
  const whole = new Float32Array(4 * width * rows);
  whole.set(data);
  return whole;
};

// The camera behind the table that sees what the table reflects.
function mirrorView(view) {
  const { skyward: n, height } = view;
  const flip = (v) => add(v, scale(n, -2 * dot(n, v)));
  const eye = add(view.eye, scale(n, 2 * (height - dot(n, view.eye))));
  const [right, up, back] = [flip(view.right), flip(view.up), flip(view.back)];
  // The projection is that of the real camera after the same reflection.
  const reflection = new Float32Array(16);
  for (let column = 0; column < 3; column += 1) {
    const axis = flip([0, 1, 2].map((k) => Number(k === column)));
    reflection.set(axis, 4 * column);
  }
  reflection.set([...scale(n, 2 * height), 1], 12);
  return { ...view, eye, right, up, back, projection: multiplyMatrices(view.projection, reflection) };
}

// The table does not turn with the model. This is where the last frame showed
// a point of the table that has the given coordinates now.
function tableMotion(before, now) {
  // now -> studio, relative to the middle of the picture -> model of the last frame
  const inverse = conjugate(before.turn);
  const matrix = new Float32Array(16);
  const move = (v) => rotate(inverse, rotate(now.turn, v));
  for (let column = 0; column < 3; column += 1) {
    matrix.set(move([0, 1, 2].map((k) => Number(k === column))), 4 * column);
  }
  matrix.set([...add(before.middle, scale(move(now.middle), -1)), 1], 12);
  return multiplyMatrices(before.steady, matrix);
}
