// Thin helpers for WebGL2: programs, textures, targets, and the time that the
// graphics processor takes.

const VERTEX_OF_SCREEN = `#version 300 es
void main() {
  gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0);
}`;

export class Program {
  // `defines` become preprocessor constants. Nothing waits for the compiler
  // here, so that several programs can be prepared at once.
  constructor(gpu, { vertex = VERTEX_OF_SCREEN, fragment, defines = {}, name = "" }) {
    this.gpu = gpu;
    this.name = name;
    const { gl } = gpu;
    const head = Object.entries(defines).map(([key, value]) => `#define ${key} ${value}\n`).join("");
    const compile = (type, text) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, text.replace("#version 300 es\n", `#version 300 es\n${head}`));
      gl.compileShader(shader);
      return shader;
    };
    this.shaders = [compile(gl.VERTEX_SHADER, vertex), compile(gl.FRAGMENT_SHADER, fragment)];
    this.program = gl.createProgram();
    for (const shader of this.shaders) gl.attachShader(this.program, shader);
    gl.linkProgram(this.program);
    this.uniforms = null;
  }

  // Whether the program can be used without waiting for the compiler.
  get isReady() {
    const { gl, parallel } = this.gpu;
    return Boolean(this.uniforms) || !parallel
      || gl.getProgramParameter(this.program, parallel.COMPLETION_STATUS_KHR);
  }

  // Waits for the compiler, and fails if the program cannot be used.
  link() {
    if (this.uniforms) return;
    const { gl } = this.gpu;
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS) && !gl.isContextLost()) {
      const logs = this.shaders.map((shader) => gl.getShaderInfoLog(shader)).join("\n");
      throw new Error(`Program ${this.name}: ${logs}\n${gl.getProgramInfoLog(this.program)}`);
    }
    for (const shader of this.shaders) gl.deleteShader(shader);
    this.uniforms = new Map();
    let unit = 0;
    const count = gl.getProgramParameter(this.program, gl.ACTIVE_UNIFORMS) ?? 0;
    for (let i = 0; i < count; i += 1) {
      const { name, type } = gl.getActiveUniform(this.program, i);
      const setter = makeSetter(gl, gl.getUniformLocation(this.program, name), type, unit);
      if (setter.isSampler) unit += 1;
      this.uniforms.set(name.replace("[0]", ""), setter);
    }
  }

  // Makes this the current program. Values for uniforms that the compiler has
  // removed are ignored.
  use(values = {}) {
    this.link();
    this.gpu.gl.useProgram(this.program);
    this.set(values);
    return this;
  }

  set(values) {
    for (const [name, value] of Object.entries(values)) {
      if (value === undefined) throw new Error(`No value for ${name} of program ${this.name}.`);
      this.uniforms.get(name)?.(value);
    }
  }

  dispose() {
    this.gpu.gl.deleteProgram(this.program);
  }
}

function makeSetter(gl, location, type, unit) {
  const samplers = [
    gl.SAMPLER_2D, gl.SAMPLER_2D_ARRAY, gl.SAMPLER_2D_SHADOW, gl.SAMPLER_2D_ARRAY_SHADOW,
    gl.UNSIGNED_INT_SAMPLER_2D,
  ];
  if (samplers.includes(type)) {
    const setter = (texture) => {
      gl.uniform1i(location, unit);
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(texture.target, texture.texture);
    };
    setter.isSampler = true;
    return setter;
  }
  const list = (value) => (typeof value === "number" || typeof value === "boolean" ? [Number(value)] : value.flat?.() ?? value);
  return {
    [gl.FLOAT]: (v) => gl.uniform1fv(location, list(v)),
    [gl.FLOAT_VEC2]: (v) => gl.uniform2fv(location, list(v)),
    [gl.FLOAT_VEC3]: (v) => gl.uniform3fv(location, list(v)),
    [gl.FLOAT_VEC4]: (v) => gl.uniform4fv(location, list(v)),
    [gl.INT]: (v) => gl.uniform1iv(location, list(v)),
    [gl.INT_VEC2]: (v) => gl.uniform2iv(location, list(v)),
    [gl.BOOL]: (v) => gl.uniform1iv(location, list(v)),
    [gl.UNSIGNED_INT]: (v) => gl.uniform1uiv(location, list(v)),
    [gl.FLOAT_MAT3]: (v) => gl.uniformMatrix3fv(location, false, list(v)),
    [gl.FLOAT_MAT4]: (v) => gl.uniformMatrix4fv(location, false, list(v)),
  }[type];
}

export class Gpu {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", {
      alpha: true, antialias: false, depth: false, stencil: false, powerPreference: "high-performance",
    });
    if (!gl) throw new Error("The browser cannot show 3D graphics (WebGL2 is off).");
    this.gl = gl;
    this.canvas = canvas;
    // Blending and filtering of half floats need no more than this.
    this.hasFloatTargets = Boolean(gl.getExtension("EXT_color_buffer_float"));
    if (!this.hasFloatTargets && !gl.getExtension("EXT_color_buffer_half_float")) {
      throw new Error("The graphics processor cannot compute with enough precision for the 3D view.");
    }
    // Without a graphics processor, less has to be enough. Firefox names it at
    // once, and warns of the extension that the others need.
    const name = gl.getParameter(gl.RENDERER);
    const info = /^webkit webgl$/i.test(name) && gl.getExtension("WEBGL_debug_renderer_info");
    this.isSlow = /swiftshader|llvmpipe|software|basic render/i.test(info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : name);
    this.parallel = gl.getExtension("KHR_parallel_shader_compile");
    this.maxSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.vertexArray = gl.createVertexArray();
    gl.bindVertexArray(this.vertexArray);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
    this.timer = new Timer(gl);
  }

  // `format` is the name of a sized format of WebGL2.
  texture({ width, height, layers = 0, format, linear = false, repeat = false, compare = false, data = null }) {
    const { gl } = this;
    const target = layers ? gl.TEXTURE_2D_ARRAY : gl.TEXTURE_2D;
    const texture = gl.createTexture();
    gl.bindTexture(target, texture);
    if (layers) gl.texStorage3D(target, 1, gl[format], width, height, layers);
    else gl.texStorage2D(target, 1, gl[format], width, height);
    const filter = linear || compare ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(target, gl.TEXTURE_WRAP_S, repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(target, gl.TEXTURE_WRAP_T, repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    if (compare) gl.texParameteri(target, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    const made = { texture, target, width, height, layers, format };
    if (data) this.write(made, data);
    return made;
  }

  // Replaces the first rows of a texture of floats.
  write({ texture, target, width, format }, data) {
    const { gl } = this;
    const channels = { RGBA32F: 4, RG16F: 2, R32F: 1 }[format];
    const rows = data.length / channels / width;
    gl.bindTexture(target, texture);
    gl.texSubImage2D(target, 0, 0, 0, width, rows, [0, gl.RED, gl.RG, 0, gl.RGBA][channels], gl.FLOAT, data);
  }

  // A texture whose rows hold a list of four numbers each, see `fetchRow` in
  // the shaders.
  table(data, { width = 2048 } = {}) {
    const height = Math.max(1, Math.ceil(data.length / 4 / width));
    const padded = new Float32Array(4 * width * height);
    padded.set(data);
    return this.texture({ width, height, format: "RGBA32F", data: padded });
  }

  // Something to draw into. `depth` is true for a depth buffer of its own.
  target({ width, height, formats = [], linear = false, depth = null }) {
    const { gl } = this;
    const textures = formats.map((format) => this.texture({ width, height, format, linear }));
    const framebuffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    textures.forEach(({ texture }, i) => {
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, texture, 0);
    });
    let depthTexture = null;
    if (depth) {
      depthTexture = depth === true ? this.texture({ width, height, format: "DEPTH_COMPONENT32F" }) : depth;
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depthTexture.texture, 0);
    }
    gl.drawBuffers(textures.length ? textures.map((_, i) => gl.COLOR_ATTACHMENT0 + i) : [gl.NONE]);
    const owned = depth === true ? [...textures, depthTexture] : textures;
    return { framebuffer, textures, texture: textures[0], depth: depthTexture, owned, width, height };
  }

  // One target for each layer of an array of textures.
  layerTargets(texture, { isDepth = false } = {}) {
    const { gl } = this;
    return Array.from({ length: texture.layers }, (_, layer) => {
      const framebuffer = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      const place = isDepth ? gl.DEPTH_ATTACHMENT : gl.COLOR_ATTACHMENT0;
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, place, texture.texture, 0, layer);
      gl.drawBuffers([isDepth ? gl.NONE : gl.COLOR_ATTACHMENT0]);
      return { framebuffer, textures: [texture], owned: [], width: texture.width, height: texture.height };
    });
  }

  bind(target) {
    const { gl } = this;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target?.framebuffer ?? null);
    gl.viewport(0, 0, target?.width ?? this.canvas.width, target?.height ?? this.canvas.height);
  }

  // Empties the canvas.
  clear() {
    const { gl } = this;
    this.bind(null);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  // Fills a target by one triangle that covers it.
  fill(target, program, values) {
    const { gl } = this;
    this.bind(target);
    gl.disable(gl.DEPTH_TEST);
    program.use(values);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // Gives everything back at once, instead of when the browser finds the time.
  // Browsers allow about 16 contexts and take the oldest away for a further one.
  destroy() {
    this.timer.stop();
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }

  release(...things) {
    const { gl } = this;
    for (const thing of things) {
      if (!thing) continue;
      if (thing.framebuffer) {
        gl.deleteFramebuffer(thing.framebuffer);
        for (const { texture } of thing.owned) gl.deleteTexture(texture);
      } else {
        gl.deleteTexture(thing.texture);
      }
    }
  }
}

const DELAYS = 5; // how often nothing is measured

// Measures how long the graphics processor works on something. Results come
// some frames later, so that nobody waits for them.
class Timer {
  constructor(gl) {
    this.gl = gl;
    this.delays = []; // milliseconds until a browser tells that nothing is done
    this.extension = gl.getExtension("EXT_disjoint_timer_query_webgl2");
    this.running = [];
  }

  get isBusy() {
    return this.running.length > 0;
  }

  // Calls `report` with the milliseconds that `work` took.
  measure(work, report) {
    const { gl, extension } = this;
    if (extension) {
      const query = gl.createQuery();
      gl.beginQuery(extension.TIME_ELAPSED_EXT, query);
      work();
      gl.endQuery(extension.TIME_ELAPSED_EXT);
      this.running.push({ query, report });
      return;
    }
    // Without the extension: until everything before the fence is done, without
    // the time that the browser takes to tell so. That is 6 ms in Firefox, more
    // than most of the work. The shortest of some is too short rather than too
    // long, so the work seems to take too long, which is the safe side.
    if (this.delays.length < DELAYS) this.#fence(() => {}, (time) => { if (time !== null) this.delays.push(time); });
    this.#fence(work, (time) => {
      const delay = this.delays.length ? Math.min(...this.delays) : 0;
      report(time === null ? null : Math.max(0.1 * time, time - delay));
    });
    this.#watch();
  }

  #fence(work, report) {
    const { gl } = this;
    const started = performance.now();
    work();
    const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    this.running.push({ fence, started, report });
  }

  // Looks at the fences more often than once in a frame, or everything would
  // seem to take a whole one.
  #watch() {
    clearTimeout(this.next);
    this.next = setTimeout(() => {
      this.poll();
      if (this.isBusy) this.#watch();
    }, 2);
  }

  stop() {
    clearTimeout(this.next);
    this.running = [];
  }

  poll() {
    const { gl, extension } = this;
    const isDisjoint = extension && gl.getParameter(extension.GPU_DISJOINT_EXT);
    this.running = this.running.filter(({ query, fence, started, report }) => {
      if (query) {
        if (!gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE)) return true;
        const time = gl.getQueryParameter(query, gl.QUERY_RESULT) / 1e6;
        gl.deleteQuery(query);
        if (!isDisjoint) report(time);
        else report(null);
        return false;
      }
      const status = gl.clientWaitSync(fence, 0, 0);
      if (status === gl.TIMEOUT_EXPIRED) return true;
      gl.deleteSync(fence);
      report(status === gl.WAIT_FAILED ? null : performance.now() - started);
      return false;
    });
  }
}
