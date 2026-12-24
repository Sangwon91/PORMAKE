# Design: everything in the web page, and a 3D view that looks real

Date: 2026-12-24. The owner asked for two things: what works in Python has to work in the
web page, and the 3D view has to look as if the structure really existed, with the advanced
techniques of 3D graphics.

## Part 1: everything in the web page

### Principle

A person who does not write Python loses nothing. Every public function and every option
that changes a result has a control on the page. What stays out is listed below with a
reason. A test compares the public interface with this list, so that a new option in Python
cannot be forgotten on the page.

The page stays easy for a first structure: net, blocks, Build. Everything else appears where
it belongs and only when it is asked for.

| In Python | On the page |
| --- | --- |
| `bbs[33] = block`, different linkers on slots of one type, empty edges | choose single slots by a click in the 3D net or from a list; "this slot" or "all of this type" |
| symmetry classes of edges as keys (`-1`, `-2`) | a type of edge can be divided into its symmetry classes |
| `pormake.subgroups`: `maximal_subgroups`, `lower_symmetry`, `to_p1` | "Lower the symmetry": lists the subgroups and the types they give, can be undone |
| `Topology(path)`, `Topology.from_net`, `read_cgd_nets` | add a `.cgd` file or paste its text; choose among several nets in one file |
| `copies=` | asked when the net needs it, with the numbers that fit |
| `stack(n)` with different sheets | number of sheets, one block for each |
| `permutations`, `accuracy`, `optimize_orientation`, `gap`, `mirror` | "More options"; the turn of a node block at its slot can be stepped through and fixed |
| `make_chiral_building_block` | mirror image of a block |
| `cut_blocks` | open a crystal (CIF), click the bonds to cut, get rods, sheets and blocks |
| partial charges in blocks | kept from an added file, shown, written to the CIF |
| `write_cif` of nets, blocks and structures, `PeriodicBlock.write` | download each |
| `Topology.describe(slot_info=True)`, `Locator.calculate_rmsd`, `Framework.info` | shown where they help: slots, fit of every block, all numbers of a result |
| `Database(topo_dir=, bb_dir=)`, `update_topologies`, offline | options of `pormake web`; "Update RCSR" on the page |
| a loop over many combinations | "Many structures": several blocks per type, number of combinations before the start, table of results that can be sorted, CIF files as ZIP and numbers as CSV |
| size and time without limits | limits stay by default; `pormake web --max-atoms --max-memory --max-seconds` change them |

Not on the page: own Python objects in place of `Locator` or `Scaler`, own code. The Python
code for the whole state, options and single slots included, is always shown.

The decomposer gets its place on the page ("Take apart") when its interface is finished. The
page for `cut_blocks` is built so that it becomes a part of it.

### Rules

- The server stays free of other packages, listens on this computer only, checks the origin
  and header of every request, and runs builds in separate processes with limits. Files from
  the user are untrusted.
- ZIP files are streamed, not collected in memory. A batch can be stopped, and what is
  finished stays available.
- The address of the page holds the selection, as today, if it fits; a file with the whole
  state (JSON) can be saved and opened.

## Part 2: a 3D view that looks real

### Approach

Own renderer in WebGL2 without other packages, instead of 3Dmol.js. Atoms and bonds are
spheres and cylinders, which a shader can intersect exactly. This makes real path tracing
possible in the browser, and it is less code than a general 3D engine with such an extension.

1. *While something moves*: rasterized at full frame rate. Spheres and cylinders are
   intersected per pixel, so there are no polygons to see. Physically based materials
   (GGX, clear coat, metals with measured colors), light from an HDR studio that is computed
   and not downloaded, soft shadows that widen with distance, ambient occlusion, depth of
   field, bloom, filmic tone mapping, temporal anti-aliasing.
2. *As soon as it rests*: path tracing in the same framing. Global illumination, area lights,
   real reflections and refraction, true depth of field. The picture gets better sample by
   sample, a denoiser makes the first ones presentable, and it stops when it is finished. The
   change between both modes must not jump in brightness, color or framing.

What the eye takes as real is mostly light, contact and small imperfections: a table on which
the model stands, soft contact shadows, slightly uneven roughness, joints where a bond enters
an atom, and no perfectly equal highlights.

### Choices for the user

- Style: ball and stick, sticks, space filling, coordination polyhedra (tinted glass).
- Material: model kit (satin plastic, polished metal), glass, matte.
- Scene: bright studio, dark studio, transparent; depth of field on or off.
- Pores: the surface that a probe can reach, as glass; the largest sphere that fits.
- Inside view: the camera flies through the pores.
- Quality: automatic, fast, best. Automatic measures the frame time and adapts.
- Picture as PNG up to 4K, transparent if wanted; a turn as video; `.glb` for Blender and for
  augmented reality on a phone.
- Assembly: net, nodes and linkers come together step by step.
- Distances and angles by clicking atoms.

Colors of elements stay the usual ones (Jmol) unless they are ambiguous, and nets keep the
colors for color-blind readers.

Left out: WebXR (headsets need a page from a secure address, this one is local; `.glb` covers
it) and hardware ray tracing (no browser offers it to pages).

### Interface between page and view

```js
const viewer = new Viewer(element, { tools });   // tools: element for the view's own controls
viewer.showNet(net);
viewer.markSlots({ selected: [3, 4], used: new Map([[3, "#0072b2"]]) });
viewer.showBlock(block);                          // as /api/building-blocks/<name> gives it
viewer.showStructure({ cif, kind, owners });      // returns the number of cells per axis
viewer.onPick = (hit) => {};                      // null, or one of
//   { kind: "node" | "edge", slot }
//   { kind: "atom", index, element, slot }       // index in the CIF; slot from owners
//   { kind: "bond", atoms: [i, j], image }
await viewer.picture({ width, height, transparent, samples });   // Blob
```

```js
net = {
  name, periodicity, cell,                        // three vectors
  nodes: [{ slot, type, position }],
  edges: [{ slot, type: "0-1", symmetry_type, ends: [{ slot, position }, { slot, position }] }],
}
owners = [slot, ...]                              // of every atom of the CIF, optional
```

The page owns `app.js`, `index.html`, `app.css` and all Python files. The view owns
`viewer.js`, `viewer.css` and `static/render/`. It draws its controls into `tools`.

### Limits and behavior

- No frame is computed when nothing changes, when the page is hidden, or when the picture is
  finished.
- One step of path tracing stays below about 20 ms of GPU time, measured and adapted, so that
  the computer stays usable and the driver does not stop the page. Pixels, samples and
  memory have upper limits.
- 30 000 atoms can be turned smoothly on an ordinary laptop; path tracing may start later.
- Loss of the graphics context is survived. Without WebGL2 the page says so and everything
  but the view works. Without float targets, path tracing is switched off.
- `prefers-reduced-motion` and the keyboard are respected; the canvas has a text description.
- The strict content policy stays: no inline scripts, no code from other places.

### How to know that it is right

- White furnace: a white object under even white light disappears against the background, for
  every material without absorption. This finds lost and invented energy.
- The rasterized picture is compared with the path-traced one of the same scene: mean
  brightness and color within a small tolerance, silhouettes the same.
- Known scenes: projected position and size of a sphere, order of depth, shadow on the side
  away from the light, refraction of a sphere against the formula.
- Picking gives the atom under the pointer in random scenes, compared with a calculation on
  the CPU.
- Browser tests run with a software renderer, as on GitHub, in small pictures and in seconds.
- People look at it: a fixed set of scenes is rendered and judged after each stage.
