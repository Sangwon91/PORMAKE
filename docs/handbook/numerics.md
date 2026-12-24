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
| `_UNIT_TOLERANCE` | 2e-3 | `src/pormake/connectivity.py` | An edge whose length differs from 1 by less than this has unit length. RCSR scales its nets to such edges, so they are preferred when several edges share a centre |
| `_FAR` | 100 | `src/pormake/connectivity.py` | The end of an edge that lies more than this many cells away is a typing error and is refused |
| `_RIVAL_MARGIN` | 1.2 | `src/pormake/connectivity.py` | Applies when a source does not give both the coordination sequences and the number of copies. Another net that fits must then need edges this much longer, or the record is refused as ambiguous |
| `_LENGTH_TOLERANCE` | 1.02 | `src/pormake/connectivity.py` | Allowance for rounding when edge lengths are compared |
| `_MAX_NEIGHBORS` | 200 | `src/pormake/connectivity.py` | Vertices looked at around each vertex when edges are missing. This and the next five values limit the time of the search, which gives up beyond them |
| `_MAX_OPTIONS` | 12 | `src/pormake/connectivity.py` | Candidates per edge centre |
| `_MAX_OPTIONS_BY_DISTANCE` | 60 | `src/pormake/connectivity.py` | Candidates when the source has no edge centres |
| `_MAX_PICKS` | 20_000 | `src/pormake/connectivity.py` | Combinations looked at per choice |
| `_MAX_STEPS` | 100_000 | `src/pormake/connectivity.py` | Steps of one search. A record that needs more is refused. Without this limit, the search did not end for nets with low symmetry and many neighbours |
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
products of edge vectors, which contain lengths and angles together. It starts from
the shape of the net in the size that the blocks ask for, whatever the unit of its
lengths. Far from that size, the optimizer can overshoot into the mirror image, which
has the same scalar products. Its gradient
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
| `BEND_WEIGHT` | 15.0 | `src/pormake/twist.py` | Weight of the squared bend (radians) of a bond between two blocks against the loss of conjugation. Force fields have about this ratio |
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
| `LARGE_BEND` | 10.0 | `src/pormake/periodic_builder.py` | A smaller bend disappears when the structure is relaxed. A larger one gets a warning |
| `BEAM_WIDTH` | 300 | `src/pormake/periodic_builder.py` | Partial arrangements kept during the search. In 80 builds, 75 found the best fit of a search several times wider |
| `N_REFINED` | 16 | `src/pormake/periodic_builder.py` | Arrangements that are refined afterwards |
| `MAX_JOINTS` | 4 | `src/pormake/periodic_builder.py` | Ways to pair up connection points, per edge and pair of orientations |
| `LATTICE_TOLERANCE` | 5e-3 | `src/pormake/periodic_builder.py` | Two lattices are the same if their vectors agree this well (relative) |
| `SCORE_TOLERANCE` | 1e-4 | `src/pormake/periodic_builder.py` | Two arrangements fit equally well within this. Only then are their atoms compared, to find out if they are the same crystal |
| `VOLUME_TOLERANCE` | 1e-3 | `src/pormake/periodic_builder.py` | The same for their volumes (relative) |
| `SAME_PLACE` | 0.05 | `src/pormake/periodic_block.py` | Atoms closer than this are at the same place when blocks or crystals are compared |
| `ROD_ROTATION_STEP` | 5 | `src/pormake/periodic_builder.py` | Start angles of a rod; the refinement finds the exact one |
| `TURN_STEP` | 15 | `src/pormake/periodic_builder.py` | Step in which linkers turn away from an overlap |
| `BEND_LENGTH` | 0.5 | `src/pormake/periodic_joints.py` | Converts a bend into a length: bending a bond by 0.1 rad costs about as much energy as stretching it by 0.05 ångström |
| `TWIST_WEIGHT` | 0.01 | `src/pormake/periodic_joints.py` | Decides between arrangements that fit equally well, and never outweighs a gap of 0.1 ångström |
| `PORT_TOLERANCE` | 0.3 | `src/pormake/periodic_joints.py` | How well the distances between connection points must agree when a linker has several at one end |

## Taking crystals apart

Values that are not listed only limit the time of a search. They are at the top of
`src/pormake/decomposer/comparison.py`, `matching.py`, `disorder.py` and `valence.py`.

| Constant | Value | Place in `src/pormake/decomposer/` | Meaning and reason |
| --- | --- | --- | --- |
| `BOND_SCALE` | 1.2 | `bonding.py` | Atoms closer than this multiple of the sum of their covalent radii are bonded |
| `METAL_BOND_SCALE`, `MAX_METAL_BOND` | 1.1, 3.4 | `bonding.py` | The same between two metal atoms, and at most this long. The wide limit would join the metal atoms of an oxide cluster across its oxygen atoms |
| `DONOR_BOND_SCALE`, `MAX_LONG_BOND` | 1.28, 2.8 | `bonding.py` | The same between a metal atom and a donor such as N or O. These distances in the bundled blocks have a gap from 1.28 to 1.36 |
| `CONTACT_SCALE` | 1.35 | `bonding.py` | Contacts up to this are reported as doubtful, not bonded. For two carbon atoms it is 2.05 Å, closer than atoms of different molecules ever are |
| `MIN_BOND`, `_MIN_BOND_DISORDERED` | 0.6, 0.82 | `disorder.py` | Shorter distances are no bonds. The second value holds for atoms that are not always there: positions of a disordered ring can be as close as the shortest real bonds |
| `FULL` | 0.99 | `disorder.py` | An atom with this occupancy is always there |
| `_SAME_COPY`, `_SAME_FULL_COPY` | 0.1, 0.5 | `crystal.py` | Copies of an atom this close are one atom on a symmetry element. The second value holds for atoms with full occupancy |
| `MAX_CHELATE_RING` | 7 | `cutting.py` | Atoms in the largest ring that one metal atom closes with a ligand |
| `MAX_TIE_RING` | 8 | `cutting.py` | Atoms in the largest ring that ties two metal atoms together, that of two carboxylates |
| `MOLECULAR_RINGS` | 20 to 6 | `cutting.py` | Largest ring that belongs to a molecule. Larger ones are pores. An 18-crown-6 has 18 atoms. The next value counts when the rings do not separate into molecules with the one before |
| `MAX_LENGTH`, `MIN_ANGLE` | 3.1, 140 | `hydrogen_bonds.py` | Strong and medium hydrogen bonds between N and O |
| `SAME_SHAPE` | 1.0 | `units.py` | Copies whose atoms are farther apart have another shape and become a unit of their own |
| `_SAME_FORM` | 0.25 | `recognition.py` | Bundled blocks that fit a unit this equally well have the same form; then the one of the main collection is named |
| `_WORTH_MENTIONING` | 0.3 | `decomposition.py` | Copies that differ by more are mentioned in the warnings |
| `REPRODUCED` | 0.5 | `proof.py` | A framework is reproduced if no atom except hydrogen is farther from its place. It is a third of a bond length |
| `MAX_DISPLACEMENT` | 3.0 | `comparison.py` | Atoms farther apart are not partners |
| `MAX_STRAIN` | 0.12 | `comparison.py` | Largest difference of lengths between two cells that are compared |
| `CH_BOND` | 1.09 | `valence.py` | Length of the bonds to added hydrogen atoms |

The number of missing hydrogen atoms follows from the lengths and angles of the bonds of
a carbon atom. The limits are in `valence.py`.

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

## Limits of downloads and of the web page

They have no scientific meaning.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `CONNECT_SECONDS` | 5 | `src/pormake/rcsr.py` | Time to reach each address of a server. A server can have eight, and a firewall may answer for none of them |
| `READ_SECONDS` | 30 | `src/pormake/rcsr.py` | Longest pause during a download |
| `DOWNLOAD_SECONDS` | 600 | `src/pormake/rcsr.py` | Time for a whole file |
| `RETRY_SECONDS` | 300 | `src/pormake/rcsr.py` | A failed download is not repeated for this long, so that a script without network does not wait again for every name |
| `MAX_CONCURRENT_BUILDS` | 2 | `src/pormake/web/builds.py` | Builds at the same time |
| `MAX_SLOTS` | 5000 | `src/pormake/web/builds.py` | Largest net that is built |
| `MAX_ATOMS` | 30000 | `src/pormake/web/builds.py` | Largest framework |
| `MAX_BUILD_SECONDS` | 300 | `src/pormake/web/builds.py` | A build is stopped after this. The largest allowed ones take about 10 seconds |
| `MAX_UPLOAD_ATOMS` | 1000 | `src/pormake/web/catalog.py` | Largest block that can be uploaded |
| `MAX_CONNECTIONS` | 64 | `src/pormake/web/server.py` | Connections at the same time. A browser opens about six |

A build of the web page is also stopped when it uses more than 2 GB of memory
(`MAX_BUILD_BYTES` in `src/pormake/web/builds.py`). The largest allowed ones need about
0.5 GB.
