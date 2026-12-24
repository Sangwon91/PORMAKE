# Numerical rules

> **At a glance**
>
> Thresholds are named constants at the top of the module that uses them. Lengths
> are in ångström and angles in degrees. Change a value only together with a test
> that shows why.

## Conventions

- Positions of a net are fractional, from 0 to 1. Positions of blocks and
  frameworks are Cartesian.
- `Topology` lengths have no physical unit until the scaler has run.
- All calculations use double precision.
- An RMSD of a node compares *directions* before scaling (no unit) and positions
  of connection points in ångström after it. `info["max_rmsd"]` is the second one.

## Nets and symmetry

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `_TOLERANCE` | 2e-3 | `src/pormake/connectivity.py` | Fractional coordinates closer than this are the same point. Sources print four or five decimals |
| `_RIVAL_MARGIN` | 1.2 | `src/pormake/connectivity.py` | Without coordination sequences, another net must need edges this much longer, or the record is refused as ambiguous |
| `_LENGTH_TOLERANCE` | 1.02 | `src/pormake/connectivity.py` | Allowance for rounding when edge lengths are compared |
| `_MAX_NEIGHBORS` | 200 | `src/pormake/connectivity.py` | Vertices looked at around each vertex when edges are missing. This and the next four values limit the time of the search, which gives up beyond them |
| `_MAX_OPTIONS` | 12 | `src/pormake/connectivity.py` | Candidates per edge centre |
| `_MAX_OPTIONS_BY_DISTANCE` | 60 | `src/pormake/connectivity.py` | Candidates when the source has no edge centres |
| `_MAX_PICKS` | 20_000 | `src/pormake/connectivity.py` | Combinations looked at per choice |
| `_MAX_CHOICES` | 100 | `src/pormake/connectivity.py` | Complete nets compared with the published sequences |
| `SPACING` | 10.0 | `src/pormake/net.py` | Cell length in the directions in which a layer or rod does not repeat. RCSR uses the same value for layers |
| `_TOLERANCE` | 2e-2 | `src/pormake/subgroups.py` | Largest mismatch of a symmetry operation, in units of the mean edge length |

`Topology.check_edge_zerosum` accepts an edge whose two half vectors cancel within
1e-3.

## Placing nodes and scaling

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `MAX_RMSD_INCREASE` | 1e-3 | `src/pormake/builder.py` | Better orientations may not cost more fit of the nodes than this |
| `MAX_MISFIT_INCREASE` | 5e-3 | `src/pormake/builder.py` | The same for the misfit of the scaled net, `relax_obj` |
| `BEND_WEIGHTS` | (10.0, 100.0) | `src/pormake/builder.py` | Weight of bent edges against twisted planes; the second is tried when the first gives a worse structure |
| `MIN_CELL_FILL` | 0.05 | `src/pormake/builder.py` | A cell with less volume than this, relative to its edge lengths, has collapsed. All bundled nets are above 0.8 |
| `MAX_RMSD_FOR_ADVICE` | 0.3 | `src/pormake/builder.py` | Blocks that fit worse get no hint about a supercell |

Three values have no name in the code. `Locator.locate` stops at an RMSD below
1e-4. `Builder._match_nodes` repeats the search with a finer grid when a slot is
more than 1 % worse than the best fit of the same block. `Scaler.scale` stops
after 1000 iterations of L-BFGS-B.

The scaler minimizes the difference between the wanted and the actual scalar
products of edge vectors, which contain lengths and angles together. Its gradient
is written out by hand in `src/pormake/scaler.py`. If you change the objective,
change the gradient too;
`tests/unit/test_scaler.py::test_gradient_agrees_with_finite_differences` compares
them.

## Orientation and twist

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `RELATIVE_RMSD_TOLERANCE` | 1e-2 | `src/pormake/orientation.py` | Two fits are equally good within 1 % |
| `ABSOLUTE_RMSD_TOLERANCE` | 1e-3 | `src/pormake/orientation.py` | The same for fits that are nearly perfect |
| `MAX_MIRROR_DISPLACEMENT` | 1.0 | `src/pormake/orientation.py` | A block equals its mirror image if no atom is farther than this from its partner. It is less than a bond length, so no two atoms can have changed places |
| `MIN_GAIN` | 0.01 | `src/pormake/orientation.py` | Smallest improvement worth turning a node for. Two planes 4 degrees apart count as 0.01 |
| `MIN_MISMATCH_FOR_SUPERCELL` | 0.1 | `src/pormake/orientation.py` | Average mismatch per edge above which a supercell is considered |
| `MAX_MISMATCH_IN_SUPERCELL` | 0.02 | `src/pormake/orientation.py` | The supercell must bring it below this, so that the hint is worth following |
| `MAX_SUPERCELL_NODES` | 2000 | `src/pormake/orientation.py` | Largest net for which this is tried; limits time |
| `MAX_OUT_OF_PLANE_SPREAD` | 0.25 | `src/pormake/twist.py` | A group is planar below this ratio. It separates sp2 atoms from sp3 atoms and metal centres in the bundled blocks |
| `MAX_CHAIN_BEND` | 15.0 | `src/pormake/twist.py` | Bonds bent by less continue a straight chain, for example an alkyne |
| `STRAIGHT_LINKER_RADIUS` | 0.5 | `src/pormake/twist.py` | A linker without an atom farther from its axis has no twist |
| `CLASH_WEIGHT` | 1000.0 | `src/pormake/twist.py` | Overlap of atoms always counts more than flat joints |
| `CLASH_SCAN_STEP` | 5 | `src/pormake/twist.py` | Step of the angle when a linker has to turn away from other atoms |
| `CLASH_FRACTION` | 0.75 | `src/pormake/contacts.py` | Atoms overlap when they are closer than this fraction of the sum of their van der Waals radii. Hydrogens of neighbouring flat rings, which do occur in crystals, stay just above it |
| `DEFAULT_RADIUS` | 2.0 | `src/pormake/contacts.py` | Radius of metals that have no tabulated value |

## Rods and sheets

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `MAX_STRAIN` | 0.02 | `src/pormake/periodic_builder.py` | Blocks with different periods are stretched by at most 2 % to a common one |
| `MAX_REPEATS` | 4 | `src/pormake/periodic_builder.py` | Most periods of a block in that common period |
| `MAX_GAP` | 0.5 | `src/pormake/periodic_builder.py` | A joint with a larger gap is not a bond any more, and the build is refused |
| `MAX_BEND` | 30.0 | `src/pormake/periodic_builder.py` | The same for the bend |
| `MIN_CONTACT` | 0.75 | `src/pormake/periodic_builder.py` | The same limit as `CLASH_FRACTION` |
| `BEAM_WIDTH` | 300 | `src/pormake/periodic_builder.py` | Partial arrangements kept during the search. In 60 builds, 58 found the best fit of a search several times wider |
| `N_REFINED` | 16 | `src/pormake/periodic_builder.py` | Arrangements that are refined afterwards |
| `MAX_JOINTS` | 4 | `src/pormake/periodic_builder.py` | Ways to pair up connection points, per edge and pair of orientations |
| `ROD_ROTATION_STEP` | 5 | `src/pormake/periodic_builder.py` | Start angles of a rod; the refinement finds the exact one |
| `TURN_STEP` | 15 | `src/pormake/periodic_builder.py` | Step in which linkers turn away from an overlap |
| `BEND_LENGTH` | 0.5 | `src/pormake/periodic_joints.py` | Converts a bend into a length: bending a bond by 0.1 rad costs about as much energy as stretching it by 0.05 ångström |
| `TWIST_WEIGHT` | 0.01 | `src/pormake/periodic_joints.py` | Decides between arrangements that fit equally well, and never outweighs a gap of 0.1 ångström |
| `PORT_TOLERANCE` | 0.3 | `src/pormake/periodic_joints.py` | How well the distances between connection points must agree when a linker has several at one end |

## Bonds and output

- Bonds guessed from distances use 1.2 times the sum of the covalent radii: the
  default of `covalent_neighbor_list` in `src/pormake/utils.py`, and `BOND_SCALE` in
  `src/pormake/periodic_block.py`.
- `MAX_BOND_LENGTH` is 3.5 in `src/pormake/framework.py`. When two atoms are listed
  as bonded once, further periodic images of the pair count as bonds only below this
  length.
- `Framework.wrap` moves fractional coordinates within 1e-3 of the cell boundary to
  0.0001 or 0.9999, because some CIF readers count atoms on the boundary twice. The
  effect is below 0.03 ångström in a cell of 25 ångström. Build with `wrap=False` if
  you need exact positions.

## Limits of the web page

They protect the computer that runs the page, and have no scientific meaning:
`MAX_CONCURRENT_BUILDS` is 2, `MAX_SLOTS` is 5000 and `MAX_ATOMS` is 30000 in
`src/pormake/web/builds.py`; `MAX_UPLOAD_ATOMS` is 1000 in
`src/pormake/web/catalog.py`.
