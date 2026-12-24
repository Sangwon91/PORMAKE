# Decomposer: take a crystal apart, prove it, change it

Status: accepted by the maintainer's request of 2026-12-24 ("extend the
decomposer, fix all its problems, and go beyond every decomposer that exists").

## Intent

Given the CIF file of a real framework, PORMAKE says which building blocks it is
made of, on which net, and what else is in the crystal. It then **proves** the answer
by building the structure again from those parts and comparing atom by atom. From
there a user changes a part and builds the new material.

## What exists, and what nobody does

Read from documentation and source on 2026-12-24.

| | moffragmentor | mofstructure | mofbb | AuToGraFS 3.2 | MOFid | CrystalNets |
|---|---|---|---|---|---|---|
| Fragments with connection points | requested | yes | yes | yes | no | no |
| Net identified | Systre | table | no | sequences | Systre | exact |
| Rods / sheets | partly | rods | cut up | rods / sheets analysed only | partly | split by heuristics |
| Interpenetration | no | counted | no | per net | one digit | per net |
| Disorder | no | no | no | opt-in | no | no |
| Counter-ions, missing H reported | no | no | no | no | no | no |
| Rebuilds | no | no | yes | yes | no | no |
| Compares the rebuilt atoms with the crystal | no | no | no | no | no | no |

A review of the field (Glasby et al., Chem. Mater. 2024) names the lack of
verifiability as the open problem and advises to run two programs and compare.

## Goals

1. **Proof.** `verify()` rebuilds the framework from the extracted blocks and the net,
   and reports the largest distance between matching atoms and the change of the cell.
   A result that was not verified says so.
2. **Nothing disappears silently.** Every atom of the file is accounted for: framework,
   coordinated solvent or terminal ligand, free guest, counter-ion, second position of a
   disordered atom, dropped duplicate. Missing hydrogen atoms and an unbalanced charge
   are reported.
3. **All building units.** Finite clusters, rods, sheets, and organic nodes, from one call.
   Rods and sheets come out as `PeriodicBlock`.
4. **Exact net.** The name is given only when the net is isomorphic to the named one, not
   when some invariants agree. Unnamed nets come out as a usable `Topology` and `.cgd`.
   Nets with colliding vertices, layers, chains and interpenetrating copies included.
5. **Every convention.** The same crystal is `rna`, `bpq` or `pcu` depending on where one
   cuts (MIL-53). The result states its convention and can list the net under each one.
6. **Recognition.** A unit that equals a bundled building block is named after it.
7. **Editing.** Replace a linker or a node by another block and build the new framework.
8. **Many files.** A folder of CIF files becomes a library of distinct blocks that
   remembers where each came from, with limits per file, and can be continued.

Non-goals: energies, relaxation, predicting whether a new material can be made, porosity.
No new required dependency. RDKit may be used for SMILES if it is installed.

Anti-goals: a plausible answer without a statement of its certainty; rules written for one
material; a guess where the file is ambiguous.

## Public interface

New package `pormake.decomposer`. `pormake.experimental.decomposer` keeps working: its
names stay importable, `MOFDecomposer` keeps its behaviour with the fixes of 0.3 and its
documentation points to the new package.

```python
import pormake as pm

parts = pm.decompose("HKUST-1.cif")          # or ase.Atoms, or a Framework
parts.net.name                                # "tbo", proven
parts.nodes, parts.linkers                    # distinct units: block, count, members
parts.nodes[0].block                          # BuildingBlock or PeriodicBlock
parts.nodes[0].known_as                       # "N409", or None
parts.contents                                # what else was in the file
parts.warnings                                # what is uncertain, in sentences
proof = parts.verify()                        # rebuilds and compares
proof.max_displacement, proof.cell_change
print(parts.summary())
parts.write("folder")                         # blocks, net, summary as JSON

new = parts.replace({"E14": db.get_bb("E34")}).build()
parts.nets()                                  # the net under every convention
```

Errors are `DecompositionError` (a `ValueError`) with a sentence that names the cause.

## Pipeline and modules

| Module | Task |
|---|---|
| `decomposer/crystal.py` | Read the file: occupancies, disorder groups, bonds from the CIF if given, otherwise from distances. One bond is `(i, j, image)`. |
| `decomposer/contents.py` | Split the periodic graph into frameworks, guests, ions, coordinated solvent; count interpenetrating frameworks; report charge and missing hydrogen. |
| `decomposer/cutting.py` | Decide which bonds to cut under a convention. Pure graph code. |
| `decomposer/units.py` | Turn atoms and cuts into blocks with connection points; group equal ones; recognise bundled ones. Uses `periodic_block.cut_blocks`. |
| `net_identity.py` | Periodic graphs: components, copies, exact isomorphism with known nets, a `Topology` for any graph. Knows nothing of chemistry. |
| `decomposer/rebuild.py` | Rebuild, compare, replace. |
| `decomposer/library.py` | Many files. |

`net_identity` depends on `topology`, `connectivity` and `rcsr` only. `cutting` sees
elements and bonds, never coordinates. `rebuild` uses `Builder` and `PeriodicBuilder`
as they are.

### Interface of `net_identity`

```python
@dataclass(frozen=True)
class PeriodicGraph:
    n_vertices: int
    ends: np.ndarray      # (m, 2)
    images: np.ndarray    # (m, 3): cell of the second end relative to the first
    # Parallel edges and edges from a vertex to its own image are allowed.

def components(graph) -> list[Component]      # vertices, periodicity, copies per cell
def identify(graph, nets=None) -> NetIdentity
#   names (all isomorphic known nets), periodicity, coordination sequences,
#   certainty, and for each name the vertex and edge slots of its Topology that the
#   vertices and edges of the graph correspond to, with cells
def topology_from_graph(graph, cell, positions, name) -> Topology
```

### Conventions for cutting

| Name | Vertices |
|---|---|
| `"blocks"` (default) | What the bundled blocks use: the cluster keeps the groups that hold the metal atoms (carboxylate, azolate, phosphonate); a cut goes through the single bond that joins such a group to the rest. Linkers with two ends are edges, others nodes. |
| `"single-node"` | Every inorganic and every organic unit is one vertex |
| `"all-node"` | Branch points inside organic units are vertices of their own |
| `"ligand"` | Cuts at the bonds to the metal atoms; whole ligands |

Principles instead of lists of materials: a group belongs to the cluster if it closes a
short ring with metal atoms or bridges them; a donor that holds one metal atom through a
ring of its own (pyridine) stays with the linker or the cluster as the bundled blocks have
it; a bond is cut only if it is covalent, acyclic after the groups are contracted, and
leads from a cluster to the rest or between branch points. Where the rule has a tie,
the result carries a warning and names both answers.

## Verification

- Every framework built by PORMAKE from random bundled blocks must decompose into the same
  blocks on the same net (round trip from the other side).
- Real crystals with known answers, collected independently of the code from the
  literature and the Crystallography Open Database: `tests/data/crystals/`.
- The result must not depend on the choice of cell (supercell, primitive, sheared), on the
  order of atoms, or on a shift of the origin.
- `verify()` on real crystals: displacement below 0.5 Å where the blocks are rigid; larger
  values must be explained in the report, not hidden.

## Limits

Every step has a bound on time and memory; a file that exceeds it is reported as such.
