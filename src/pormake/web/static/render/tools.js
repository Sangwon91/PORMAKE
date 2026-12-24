// The controls of the 3D view, below the picture.

const STYLES = [["ball", "Balls and sticks"], ["stick", "Sticks"], ["space", "Space filling"], ["polyhedra", "Polyhedra"]];
const MATERIALS = [["model", "Plastic and metal"], ["glass", "Glass"], ["matte", "Matte"]];
const SCENES = [["auto", "Like the page"], ["bright", "Bright studio"], ["dark", "Dark studio"], ["transparent", "No background"]];
const QUALITIES = [["auto", "Automatic"], ["fast", "Fast"], ["best", "Best"]];
const SIZES = [["view", "As shown"], ["1920", "1920 pixels"], ["3840", "3840 pixels (4K)"]];
const WIDEST_FILM = 1920;

function make(name, properties = {}, ...children) {
  const node = document.createElement(name);
  for (const [key, value] of Object.entries(properties)) {
    if (key.startsWith("aria") || key === "role") node.setAttribute(key.replace(/([A-Z])/, "-$1").toLowerCase(), value);
    else node[key] = value;
  }
  node.append(...children);
  return node;
}

function save(blob, name) {
  const link = make("a", { href: URL.createObjectURL(blob), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

export class Tools {
  constructor(element, viewer) {
    this.viewer = viewer;
    const choice = (key, label, options) => {
      const select = make("select", {}, ...options.map(([value, text]) => make("option", { value }, text)));
      select.addEventListener("change", () => viewer.choose({ [key]: select.value }));
      return { key, select, node: make("label", { className: "view-choice" }, `${label} `, select) };
    };
    const check = (key, label, title = "") => {
      const input = make("input", { type: "checkbox" });
      input.addEventListener("change", () => viewer.choose({ [key]: input.checked }));
      return { key, input, node: make("label", { className: "view-check", title }, input, ` ${label}`) };
    };
    const button = (text, act, properties = {}) => {
      const node = make("button", { type: "button", ...properties }, text);
      node.addEventListener("click", act);
      return node;
    };
    this.selects = [
      choice("style", "Style", STYLES), choice("material", "Material", MATERIALS),
      choice("scene", "Light", SCENES), choice("quality", "Quality", QUALITIES),
    ];
    this.checks = [
      check("depthOfField", "Depth of field", "What is far away gets a little soft, as in a photograph."),
      check("poreSurface", "Pore surface", "Where the middle of a probe of 1.4 Å radius can be, about the size of water."),
      check("largestSphere", "Largest sphere", "The largest sphere that fits between the atoms."),
    ];
    this.measure = button("Measure", () => viewer.measure(!viewer.isMeasuring), { title: "Distances and angles between atoms" });
    this.fly = button("Fly through", () => this.#try(() => viewer.fly(!viewer.isFlying)), { title: "Fly through the pores" });
    this.open = button("Save…", () => { this.panel.hidden = !this.panel.hidden; this.update(); });

    this.size = make("select", {}, ...SIZES.map(([value, text]) => make("option", { value }, text)));
    this.isTransparent = make("input", { type: "checkbox" });
    this.cancel = button("Cancel", () => this.work?.abort(), { hidden: true });
    this.actions = [
      button("Picture (PNG)", () => this.#savePicture()),
      button("Film (MP4)", () => this.#saveFilm(), { title: "The model turns round once, or the flight goes round once" }),
      button("3D model (GLB)", () => this.#try(() => save(viewer.model(), "pormake.glb")), {
        title: "For Blender, presentations and augmented reality on phones; 1 Å becomes 1 cm",
      }),
    ];
    this.panel = make(
      "div", { className: "view-bar", hidden: true },
      make("label", { className: "view-choice" }, "Size ", this.size),
      make("label", { className: "view-check" }, this.isTransparent, " Without background"),
      ...this.actions, this.cancel,
    );
    this.note = make("p", { className: "view-note", role: "status" });
    element.classList.add("view-tools");
    element.replaceChildren(
      make("div", { className: "view-bar" }, ...this.selects.map(({ node }) => node)),
      make("div", { className: "view-bar" }, ...this.checks.map(({ node }) => node), this.measure, this.fly, this.open),
      this.panel, this.note,
    );
    this.update();
  }

  // Shows the state of the view.
  update() {
    const { viewer } = this;
    const { choices, kind, isFlying } = viewer;
    const isNet = kind === "net";
    const isStructure = kind === "structure";
    for (const { key, select, node } of this.selects) {
      select.value = choices[key];
      node.hidden = isNet && (key === "style" || key === "material");
    }
    for (const { key, input, node } of this.checks) {
      input.checked = choices[key];
      node.hidden = !isStructure && key !== "depthOfField";
      input.disabled = isFlying;
    }
    this.measure.hidden = isNet || !kind;
    this.measure.disabled = isFlying;
    this.measure.setAttribute("aria-pressed", viewer.isMeasuring);
    this.fly.hidden = !isStructure;
    this.fly.setAttribute("aria-pressed", isFlying);
    this.open.disabled = !kind;
    if (!kind) this.panel.hidden = true;
    this.open.setAttribute("aria-expanded", !this.panel.hidden);
    for (const node of this.actions) node.disabled = Boolean(this.work);
    this.cancel.hidden = !this.work;
    if (!this.work) this.#say(viewer.message());
  }

  #say(text, isBad = false) {
    if (this.note.textContent !== text) this.note.textContent = text;
    this.note.classList.toggle("view-bad", isBad);
  }

  async #try(act) {
    try {
      await act();
    } catch (error) {
      this.#say(error.message, true);
    }
  }

  // Does something long that can be stopped. `act` gets a signal and a function
  // that shows how much is done.
  async #work(text, act) {
    this.work = new AbortController();
    this.update();
    const report = (share) => this.#say(`${text} ${Math.round(100 * share)} %`);
    report(0);
    let problem = null;
    try {
      await act({ signal: this.work.signal, report });
    } catch (error) {
      if (error.name !== "AbortError") problem = error.message;
    }
    this.work = null;
    this.update();
    if (problem) this.#say(problem, true);
  }

  #chosenSize(widest = Infinity) {
    const { width, height } = this.viewer.canvas;
    const wide = Math.min(widest, this.size.value === "view" ? width : Number(this.size.value));
    return { width: wide, height: Math.round((wide * height) / width) };
  }

  #saveFilm() {
    const size = this.#chosenSize(WIDEST_FILM);
    return this.#work("Making the film:", async (work) => save(await this.viewer.film({ ...size, ...work }), "pormake.mp4"));
  }

  #savePicture() {
    const options = { ...this.#chosenSize(), transparent: this.isTransparent.checked };
    return this.#work("Taking the picture:", async (work) => {
      save(await this.viewer.picture({ ...options, ...work }), "pormake.png");
    });
  }
}
