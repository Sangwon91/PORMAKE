# Draw structures with a renderer of our own

| | |
| --- | --- |
| Number | 0007 |
| Status | Proposed. The owner accepts it by merging the pull request |
| Decision date | 2026-12-24 |
| Decider | The owner of the project |
| Source | [Design of the web page and the 3D view](../superpowers/specs/2026-12-24-web-complete-and-3d-design.md), part 2 |

## Context

The web page drew structures with 3Dmol.js: flat sticks without shadows, of which a copy
of 593 KB under another license was in the package. The owner asked for a view that looks as
if the structure really existed.

Atoms and bonds are spheres and cylinders. A shader can intersect these exactly, so
nothing has to be cut into triangles, and the same calculation serves the picture in
motion, path tracing, shadows and the pointer.

## Decision

`src/pormake/web/static/render/` is a renderer for WebGL2 that uses no library.

While something moves, spheres and cylinders are drawn as such with approximations for
light and shadow. As soon as the picture rests, path tracing replaces it step by step.
Both use the same materials, the same light and the same camera, and tests compare them.

## Trade-off

**For:** The picture shows depth, contact and material, which 3Dmol.js cannot do. The
view knows building blocks, so it draws whole ones. The package is under MIT alone, and
its JavaScript for the view is less than half as large.

**Against:** PORMAKE has to maintain about 6500 lines of JavaScript and shaders, and
somebody has to understand them. It has none of the many functions of 3Dmol.js that
PORMAKE does not use, such as proteins or volumes. Browsers without WebGL2 show no
picture.

## Alternatives

| Alternative | Why not |
| --- | --- |
| Keep 3Dmol.js | It has neither shadows nor reflections, and no way to add them |
| A general 3D engine with an extension for path tracing | It draws triangles, of which a structure with 30 000 atoms needs millions, and it is a much larger copy to ship |

## Consequences

- `src/pormake/web/static/vendor/` does not exist any more, and the license of the
  package is MIT.
- Formulas come from publications, which the code names where it uses them. No code was
  taken from other projects.
- What the view shows is checked by numbers in a real browser
  ([verification.md](../handbook/verification.md#check-the-3d-view)).
