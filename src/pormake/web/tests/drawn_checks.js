// Runs in the page, before its own script, with a view that really draws and
// the real server: what the page and its 3D view ask of each other. The checks
// follow one another in one page, as a user would go through it.

import { Viewer } from "/static/viewer.js";

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

async function until(test, what) {
  const end = performance.now() + PATIENCE;
  while (!test()) {
    if (performance.now() > end) throw new Error(`${what} did not come`);
    await sleep(20);
  }
}
function equal(actual, expected, what) {
  if (actual !== expected) throw new Error(`${what}: ${actual}, not ${expected}`);
}

// The view of the page, small and without path tracing, because there may be
// no graphics processor here.
let viewer;
Object.assign($("viewer").style, { width: "180px", height: "120px" });
$("viewer").setPointerCapture = () => {}; // only real pointers can be captured
const { choose } = Viewer.prototype;
for (const name of ["showNet", "showBlock", "showStructure"]) {
  const show = Viewer.prototype[name];
  Viewer.prototype[name] = function showSmall(...content) {
    if (!viewer) choose.call(this, { quality: "fast" });
    viewer = this;
    return show.apply(this, content);
  };
}

const isShown = (view) => !$("build").disabled
  && document.querySelector(`#tabs [data-view="${view}"]`).getAttribute("aria-pressed") === "true";

// Clicks here and there in the picture until something came of it.
async function clickUntil(test, what) {
  for (let y = 0.5; y < 0.9; y += 0.04) {
    for (let x = 0.1; x < 0.9; x += 0.03) {
      // A click can change what is above the picture, which moves it.
      const { left, top, width, height } = $("viewer").getBoundingClientRect();
      const place = { clientX: left + x * width, clientY: top + y * height, pointerId: 1, bubbles: true };
      for (const type of ["pointerdown", "pointerup"]) $("viewer").dispatchEvent(new PointerEvent(type, place));
      if (test()) return;
    }
  }
  throw new Error(`no click ${what}`);
}

// The share of the pixels that change when a box is ticked.
async function changeBy(box) {
  const look = async () => {
    const image = await createImageBitmap(await viewer.picture({ width: 90, height: 60, samples: 4 }));
    const paper = new OffscreenCanvas(90, 60).getContext("2d");
    paper.drawImage(image, 0, 0);
    return paper.getImageData(0, 0, 90, 60).data;
  };
  const before = await look();
  box.click();
  const after = await look();
  let n = 0;
  for (let i = 0; i < before.length; i += 4) {
    n += Math.hypot(...[0, 1, 2].map((k) => before[i + k] - after[i + k])) > 40;
  }
  return n / (90 * 60);
}

let cif;

const CHECKS = {
  async click_in_the_net_selects_one_slot() {
    await until(() => viewer?.kind === "net" && isShown("net"), "the net");
    equal($("scope").value, "", "the choice before");
    await clickUntil(() => $("scope").value !== "", "met a slot");
  },

  async nets_of_a_built_structure_have_their_own_colors() {
    $("build").click();
    await until(() => isShown("framework"), "the structure");
    equal(viewer.kind, "structure", "what is drawn");
    equal($("structure-actions").hidden, false, "no choice of colors");
    const change = await changeBy($("color-copies"));
    if (change < 0.03) throw new Error(`only ${change} of the picture changed`);
  },

  // Safari ignores the least height of a list.
  async lists_of_the_view_are_as_high_as_its_buttons() {
    const [list] = [...document.querySelectorAll(".view-tools select")].filter((node) => node.offsetHeight);
    equal(list.offsetHeight, document.querySelector(".view-tools button").offsetHeight, "height");
  },

  async click_in_a_structure_selects_one_slot() {
    const before = $("scope").value;
    await clickUntil(() => !["", before].includes($("scope").value), "met another slot");
    equal(isShown("framework"), true, "the structure stays");
  },

  async nets_of_a_net_have_their_own_colors() {
    $("net").value = "eta-c"; // two nets in each other, as RCSR has them
    $("net-form").requestSubmit();
    await until(() => viewer.kind === "net" && viewer.nParts === 2, "the other net");
    equal($("color-nets-choice").hidden, false, "no choice of colors");
    const change = await changeBy($("color-nets"));
    if (change < 0.01) throw new Error(`only ${change} of the picture changed`);
  },

  async click_on_a_bond_of_a_crystal_cuts_it() {
    const files = new DataTransfer();
    files.items.add(new File([cif], "crystal.cif"));
    document.querySelector('[data-area="crystal"]').click();
    document.querySelector('#ways [data-way=hand]').click();
    $("crystal-file").files = files.files;
    $("crystal-file").dispatchEvent(new Event("change"));
    await until(() => $("bond-kinds").childElementCount, "the bonds");
    equal($("cut").disabled, true, "a cut before the click");
    await clickUntil(() => !$("cut").disabled, "met a bond");
  },
};

// Keeps the file of the structure, as the user would download it.
const { showStructure } = Viewer.prototype;
Viewer.prototype.showStructure = function keepFile(content) {
  cif = content.cif;
  return showStructure.call(this, content);
};

window.addEventListener("load", async () => {
  for (const [name, check] of Object.entries(CHECKS)) {
    let result = "ok";
    try {
      await check();
    } catch (error) {
      result = error.message;
    }
    await fetch("/results", { method: "POST", body: JSON.stringify([name, result]) });
  }
});
