# Decision records

Each record explains one decision that had real alternatives and would be hard to
take back: the situation, the decision, and what was not chosen. The
[Handbook](../handbook/index.md) describes the result; the records say why.

A record is not changed after it has been accepted. If a decision is replaced, a new
record says so and the last two columns of this table point to it. This table is
derived from the records; if they disagree, the record is right.

| Record | Title | Decision in one line | Status in the record | What it changes in an earlier record | Replaced by |
| --- | --- | --- | --- | --- | --- |
| [0001](0001-connectivity-from-symmetry.md) | Compute the edges of a net from its symmetry and check them | Expand edges with their ends by the space group and compare with the published coordination numbers, sequences and number of nets | Proposed | — | — |
| [0002](0002-rcsr-as-downloaded.md) | Download the RCSR files as they are and keep them | Fetch whole files on first use, cache them unchanged, update on request | Proposed | — | — |
| [0003](0003-orientation-as-discrete-choice.md) | Choose orientations from a finite list on the relaxed net | Combine the equally good fits so that neighbouring groups have the angle they prefer | Proposed | — | 0009, only that a larger cell is never chosen |
| [0004](0004-periodic-blocks-as-nodes.md) | Treat rods and sheets as nodes of a net that repeats in fewer directions | A rod is a node of a layer, a sheet a node of a chain | Proposed | — | 0012, for all but parallel rods or sheets alone |
| [0005](0005-python-api-first.md) | Put the Python API first and serve a local web page without dependencies | Command and page are thin clients; the server is the standard library | Proposed | — | — |
| [0006](0006-drop-jax.md) | Replace JAX with a gradient written by hand | NumPy gradient, checked against finite differences | Proposed | — | — |
| [0007](0007-own-3d-view.md) | Draw structures with a renderer of our own | WebGL2 without a library: ray-cast spheres and cylinders in motion, path tracing at rest | Proposed | — | — |
| [0008](0008-drop-pymatgen.md) | Keep the space groups in a table instead of asking pymatgen | A text file with the operations of every setting, in the order of pymatgen, checked against spglib | Proposed | [0006](0006-drop-jax.md): pymatgen is no longer needed | — |
| [0009](0009-larger-cells-without-asking.md) | Give a framework the cells that its blocks need | Build on a doubled cell as well where that promises a gain, and return the better structure | Proposed | 0003: a larger cell was only named | — |
| [0010](0010-folders-by-feature.md) | Sort the package by what it does, with the tests inside | A folder for each feature, stages inside of the assembly, and a test for the dependencies | Proposed | — | 0014, for the shared files at the top and for how the old addresses are kept |
| [0012](0012-net-of-blocks.md) | Build frameworks with rods in any direction from a net of blocks | A graph in which every block has its own directions of repetition, solved like settling with the period as a condition | Proposed | [0004](0004-periodic-blocks-as-nodes.md): only parallel rods or sheets alone take the way described there | — |
| [0013](0013-rods-from-public-crystals.md) | Bundle rods and sheets that a program cut from public crystals | All of CoRE MOF 2019 from which the crystal was built again, named by numbers and found with an index | Proposed | — | — |
| [0014](0014-nothing-loose-at-the-top.md) | Leave nothing loose at the top of the package | Shared modules go to the folder that owns them or to `platform`, the command line to `cli`, and the addresses of 0.2.3 to one table in `compat` | Proposed | [0010](0010-folders-by-feature.md): shared files stayed at the top, and every old address was a file | — |
| [0015](0015-larger-cells-for-rods.md) | Try larger cells where rods and sheets do not fit | Join them on doubled cells as well if a bond is bent by more than 10 degrees or nothing fits, and take what is clearly better | Proposed | — | — |
| [0016](0016-one-question-per-document.md) | Give each document one question, and each fact one owner | Six questions say why each function is there, the README keeps one example, and a test compares the list of functions with the code | Proposed | — | — |
| [0017](0017-fifth-sample.md) | Fix the fifth sample before measuring it | Use all eligible COFs up to 250 in one sealed 1.0.0 assessment and retain the zero-defect limit | Proposed | — | — |
| [0018](0018-sixth-sample.md) | Use new experimental structures for the sixth assessment | Match direct deposits to development and fix an independent COF count for one assessment | Accepted | — | [0019](0019-realistic-criteria.md) for future release criteria |
| [0019](0019-realistic-criteria.md) | Separate new crystals from regression checks | Measure serious defects on a fresh draw and compare accuracy on the same known crystals | Accepted | [0018](0018-sixth-sample.md) for future assessments only | — |

A proposed record takes effect when the owner merges it. The records list only
alternatives that the design notes, commit messages or research notes of the project
name.
