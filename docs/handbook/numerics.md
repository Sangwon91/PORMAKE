# Numerical rules

> **At a glance**
>
> Thresholds are named constants at the top of the module that uses them. Lengths
> are in ångström and angles in degrees. Change a value only together with a test
> that shows why, and in this document. `tests/test_handbook.py` compares the two.

## Conventions

- Positions of a net are fractional, from 0 to 1. Positions of blocks and
  frameworks are Cartesian.
- `Topology` lengths have no physical unit until the scaler has run.
- All calculations use double precision.
- Integers that number pairs or places are made with 64 bits, `np.int64`. The default integer
  of NumPy has 32 bits in web browsers (Pyodide), where the number of a pair of atoms
  overflowed without an error. Overlaps went unnoticed, and blocks settled elsewhere.
  The same goes for a number that shall be larger than all others: take
  `np.iinfo(array.dtype).max`. In a browser, `1 << 60` is 0 in an array of default integers, and
  a search for the smallest entry never ended. `tests/test_small_integers.py` finds such numbers.
  Products can be too large as well: in the lattice basis of a very skewed cell,
  `src/pormake/nets/periodic_graph.py` needs more than 32 bits, and turns what it is given into
  `np.int64` first.
- NumPy has no fast linear algebra in web browsers, but SciPy has: a product of two full
  matrices takes ten times as long there with `@` as with `scipy.linalg.blas`.
- No result depends on `hash()`. Python has other hashes in a browser, in another order, so
  that a choice among equal atoms by their hashes was another one there. Name what is equal
  by its content or by a number from a dictionary.
- The order of the lines in a file decides nothing. `read_cif` sorts the atoms by label, and
  groups of similar things are made so that each member is compared with all others.
- Computers differ by up to about 1e-5 ångström in the scaled net. So a choice takes the first
  one of those that are nearly as good, and what can change by small steps is not left on a
  grid: the scan only finds the valley, and its bottom is calculated. A sharp limit is
  replaced by a cost that rises, because in a crowded structure a thousand choices are made, and
  one of them is always close to a limit.
- An RMSD of a node compares *directions* before scaling (no unit) and positions
  of connection points in ångström after it. `info["max_rmsd"]` is the second one.

## Nets and symmetry

When no edges are listed, the first neighbor in a symmetry orbit sets
the order and direction of its edges. In `missing_edges.py`, lengths within
`_SAME_LENGTH` (1e-10 in the units of the net) of the shortest remaining
length tie. This covers the last bits lost converting angles to vectors
and is far below the precision of the printed coordinates. Use vertex
order, then the order of the cell translations (y, x, z). In the triangular
layer `hxl` this keeps all six neighbors together. Choosing a different
first one could exchange linker slots and change which fits were tried.
Edges given by endpoints or centers keep their own numbering.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `SAME_POINT` | 2e-3 | `src/pormake/nets/unit_cell.py` | Fractional coordinates closer than this are the same point. Sources print four or five decimals |
| `_UNIT_TOLERANCE` | 2e-3 | `src/pormake/nets/missing_edges.py` | An edge whose length differs from 1 by less than this has unit length. RCSR scales its nets to such edges, so they are preferred when several edges share a center |
| `_FAR` | 100 | `src/pormake/nets/unit_cell.py` | The end of an edge that lies more than this many cells away is a typing error and is refused |
| `_RIVAL_MARGIN` | 1.2 | `src/pormake/nets/missing_edges.py` | Applies when a source does not give both the coordination sequences and the number of copies. Another net that fits must then need edges this much longer, or the record is refused as ambiguous |
| `_LENGTH_TOLERANCE` | 1.02 | `src/pormake/nets/missing_edges.py` | Allowance for rounding when edge lengths are compared |
| `_MAX_SHELLS` | 10 | `src/pormake/nets/expanded_net.py` | Shells of a coordination sequence that are compared. RCSR publishes ten, and Systre compares as many |
| `_REACH` | 2 | `src/pormake/nets/missing_edges.py` | Neighbors are looked for in this many cells in every direction |
| `_MAX_NEIGHBORS` | 200 | `src/pormake/nets/missing_edges.py` | Vertices looked at around each vertex when edges are missing. This and the next five values limit the time of the search, which gives up beyond them |
| `_MAX_OPTIONS` | 12 | `src/pormake/nets/missing_edges.py` | Candidates per edge center |
| `_MAX_OPTIONS_BY_DISTANCE` | 60 | `src/pormake/nets/missing_edges.py` | Candidates when the source has no edge centers |
| `_MAX_PICKS` | 20_000 | `src/pormake/nets/missing_edges.py` | Combinations looked at per choice |
| `_MAX_STEPS` | 100_000 | `src/pormake/nets/missing_edges.py` | Steps of one search. A record that needs more is refused. Without this limit, the search did not end for nets with low symmetry and many neighbors |
| `_MAX_CHOICES` | 100 | `src/pormake/nets/missing_edges.py` | Complete nets compared with the published sequences |
| `SPACING` | 10.0 | `src/pormake/nets/net.py` | Cell length in the directions in which a layer or rod does not repeat. RCSR uses the same value for layers |
| `USUAL_SLIP` | 1.7 Å | `src/pormake/packing/packing.py` | How far `stack_layers` moves a layer in the stackings `inclined` and `serrated` if no `slip` is given. A typical value and no prediction |
| `_TOLERANCE` | 2e-2 | `src/pormake/nets/operations.py` | Largest mismatch of a symmetry operation, in units of the mean edge length. In a cell that is almost more symmetric than it is, products of such operations can be beyond it. Those with the largest errors are then left out until the others are a group |
| `_SAME_ERROR` | 1e-6 | `src/pormake/nets/operations.py` | Operations whose errors (ångström) differ by less than this are left out together, so that rounding does not choose between them |
| `_LARGEST_ERROR` | 0.25 | `src/pormake/nets/group_names.py` | How far the product of two operations may be from a third one and a lattice vector, in edges of the primitive cell. The vector is then clear, and everything after it is exact, so this value cannot choose between two names |

`Topology.check_edge_zerosum` accepts an edge whose two half vectors cancel within
1e-3 per component (`_VECTOR_TOLERANCE` in `src/pormake/nets/net_slots.py`). For an
edge to a node's own image, `Topology.update_properties` uses the same tolerance
for the displacement from each end back to the midpoint. Even on a very short
edge the two connections must point in opposite directions along the edge.

## Placing nodes and scaling

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `SMALL_STRAIN` | 1.0 | `src/pormake/assembly/arranging.py` | Below this strain per edge, no further arrangement is built. If as much per bond is left after the blocks settled, other arrangements settle as well |
| `MAX_LISTED` | 16 | `src/pormake/assembly/arranging.py` | In that case, all arrangements are built if there are no more than this. DUT-148 has 8, which cost the same in the models of the net. Two were built, and the better one settled at a strain of 8.6; another one settles at 1.0. Random ones among many helped only where the blocks do not suit the net at all |
| `MAX_OTHERS` | 3 | `src/pormake/assembly/cells.py` | So many of them settle, those with least strain first, if no node deviates from its slot by more than `GOOD_FIT`. One is taken if it fits better by more than [errors in the shapes of the blocks](#which-of-two-arrangements-is-taken) can explain. Each takes as long as the first one did |
| `MAX_OTHER_SLOTS` | 1000 | `src/pormake/assembly/cells.py` | Once the first arrangement has settled, share this many slots among the alternatives, always trying at least one if available. On `ntv-a` (696 slots) each extra search took 22 to 45 CPU seconds. None improved on the first structure. When a trial reduces strain by more than `SAME_STRAIN`, keep the full list of up to `MAX_OTHERS`. On `gwe-a` and `ttu-a` the first alternative gained over 10 % and a later one won. Above this many slots, if no orientation fits within `GOOD_FIT` and no bond partners were given, skip settling the mirrored draft when it starts with more strain by over `SAME_STRAIN` and no better contact within `SAME_CONTACT`. On `urm-a` and `ntt-a` those drafts took another 114 and 70 CPU seconds and neither won. On `tei` the extra relaxation took 232 CPU seconds and left strain of 5.47 per joint against 5.20 for the first. |
| `MAX_ROUNDS` | 3 | `src/pormake/assembly/arranging.py` | How often orientations are chosen anew for the net that the last choice gave. It ends earlier when a round finds nothing better |
| `SAME_STRAIN` | 0.02 | `src/pormake/assembly/draft.py` | Structures whose strain differs by less than this fraction are equally good. The one whose nodes and net fit best is taken |
| `SAME_FIT` | 1e-3 | `src/pormake/assembly/draft.py` | If the sum of `max_rmsd` and `relax_obj` differs by less than this too, the first one is taken, and not the one that rounding errors prefer |
| `MIN_CONTACT_GAIN` | 0.05 | `src/pormake/assembly/cells.py` | If atoms overlap, mirror images are used when they remove the overlap or raise the closest contact by this fraction of the van der Waals distance |
| `MIN_GAIN` | 0.1 | `src/pormake/assembly/cells.py` | A larger cell is tried when it promises to save this much strain per edge, and this fraction of all strain. It is also tried when this much is left and a bent linker (`MIN_BEND`) joins a node to its own image: zinc formate has a strain of 3.0 on one cell of `pcu`, and none on eight. It is taken when the finished structure saves this much per bond between blocks (this fraction, if the strain is above 1) and has no new overlap. Mirror images of node blocks are used by the same rule if this much strain is left. The crystal of DUT-64 has four amines of each hand, and one hand alone leaves a strain of 0.9 instead of 0.0. The nodes of 205 random structures have two hands that they may take. In 64 of them mirror images were used, and the strain fell from 2.7 to 1.4 in the median; in none did it rise. The search takes twice as long for such blocks |
| `SAME_CONTACT` | 0.01 | `src/pormake/assembly/cells.py` | If atoms overlap in the cell of the net already, a larger cell may bring them closer by this fraction of the van der Waals distance |
| `MAX_ENLARGED_ATOMS` | 5000 | `src/pormake/assembly/builder.py` | Up to this many atoms, a larger cell is tried without asking. It limits time, and the size of what a user has to simulate. `max_enlarged_atoms` of `Builder.build` and `PeriodicBuilder.build` changes it |
| `MAX_SOUND_STRAIN` | 4.0 | `src/pormake/assembly/report.py` | A warning follows if this much strain per bond is left after the blocks settled. It is that of bonds that are all bent by 30 degrees. Without it, blocks that do not suit a net could go unnoticed, because settling removes most overlaps |
| `GOOD_FIT` | 0.3 | `src/pormake/assembly/fits.py` | For a node block with a larger RMSD, a warning follows and no larger cell is considered. A triangular prism on an octahedral node has 0.42. The web page and `pormake topology` use the same limit |
| `MAX_EXCESS_RMSD` | 0.1 | `src/pormake/assembly/build_input.py` | Permutations given by the user are reported when their RMSD exceeds the best one by this and by the next value |
| `MAX_EXCESS_RATIO` | 2.0 | `src/pormake/assembly/build_input.py` | The factor that belongs to it |
| `MIN_VOLUME_FRACTION` | 0.3 | `src/pormake/assembly/scaler.py` | A net that shrinks below this fraction of its regular volume is folding up. Sound frameworks keep more |
| `FOLDING_VOLUME_FRACTION` | 0.5 | `src/pormake/assembly/scaler.py` | It is then scaled again with a penalty on volumes below this fraction |
| `SHAPE_WEIGHT` | 0.01 | `src/pormake/assembly/scaler.py` | Pull towards the regular net. Of several shapes that suit the blocks equally well, it picks the closest one. It raises the misfit by less than 0.001 |
| `START_OFFSET` | 1e-4 | `src/pormake/assembly/scaler.py` | The search starts this far beside the regular net, which can be on the ridge between two equal optima, where rounding errors would decide |
| `MIN_STIFFNESS` | 0.2 | `src/pormake/assembly/scaler.py` | The blocks do not determine the cell if a strain of 10 % raises the misfit by less than 1 % of this. For most nets it takes ten times as much. `info["loose_cell"]` tells |
| `SAME_HEIGHT` | 1e-3 | `src/pormake/assembly/layers.py` | Layers whose lowest atoms are at heights closer than this (ångström) are at the same height |

The default `gap` of `Builder.build`, 3.4, is the distance between the layers of
graphite.

`Locator.locate` stops at an RMSD below `_PERFECT_RMSD`, 1e-4, and takes a new fit only if it
is better by `_RMSD_NOISE`, 1e-6. `Locator.calculate_rmsds` does the same search for many
blocks together, and `_MAX_DISTANCES` limits its memory. One value has no name in the code:
`Builder._locate_nodes`, which places the nodes if orientations are not optimized, repeats
the search with a finer grid when a slot is more than 1 % worse than the best fit of the
same block.

`SOLVER_OPTIONS` in `src/pormake/assembly/scaler.py` are strict: at most 3000 steps of L-BFGS-B
with a memory of 80 steps. The objective is almost flat where a net can change its shape, and
with looser options the result depends on rounding errors. A shorter memory also takes
longer, because it needs more steps.

The scaler minimizes the difference between the wanted and the actual scalar
products of edge vectors, which contain lengths and angles together. It starts from
the shape of the net with edges of 1 on average, whatever the unit of its lengths. Nets of
crystals are in ångström, and from edges of 13 the search has ended with a cell of
HKUST-1 of 21 instead of 47 Å along one axis. Its gradient is written out by hand in
`src/pormake/assembly/scaler.py`. If you change the objective, change the gradient too;
`src/pormake/assembly/tests/test_scaler.py::test_gradient_agrees_with_finite_differences` compares
them. A search that passes through a flat cell can end at the mirror image of the net,
where the scalar products are the same but the blocks do not fit. `Scaler.scale` reflects
such a cell and goes on from there.

## Twist and overlap

The energy of a joint has two terms: 1 - cos(2 × angle) for the loss of conjugation, so
that two perpendicular planes cost 2, and the squared overlap of van der Waals spheres.
When a linker is turned, the bend of the bonds at its two ends counts as well. This
decides how bent linkers such as imidazolate lie. For straight ones it is the same at every
angle. All weights below are relative to the first term.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `CONTACT_WEIGHT` | 2.0 | `src/pormake/assembly/twist.py` | Weight of the overlap (square ångström) across one joint. With it, biphenyl is twisted by 42 degrees, against 44 measured in the gas, and benzoic acid is flat |
| `STRETCH_WEIGHT` | 100.0 | `src/pormake/assembly/twist.py` | Weight of the squared gap (ångström) of the bond between two blocks. Force fields have about this ratio to the barrier of a conjugated bond |
| `BEND_WEIGHT` | 15.0 | `src/pormake/assembly/twist.py` | The same for the squared bend (radian) |
| `CLASH_WEIGHT` | 1000.0 | `src/pormake/assembly/twist.py` | Weight of overlap in the whole structure. It is so large that overlap is always avoided first. If all arrangements overlap, `making_room.py` weighs it against bent bonds |
| `TWIST_STEP` | 3 | `src/pormake/assembly/twist.py` | Step of the angles at which energies are compared |
| `SAME_ENERGY` | 0.3 | `src/pormake/assembly/twist.py` | Angles whose energies differ by less are equally good, so that noise in the coordinates does not decide. A cap leaves the plane of its linker only for a larger gain |
| `SAME_BEND` | 0.05 | `src/pormake/assembly/twist.py` | Of the angles that are equally good otherwise, the one with straighter bonds is taken if it is better by this. A linker whose bonds leave its axis by 1 degree costs as much on the wrong side. Of 94 covalent organic frameworks that were built again, 10 come out differently with this rule, and all of these agree better with the crystal |
| `SAME_SIDE` | 1e-3 | `src/pormake/assembly/twist.py` | A linker whose atoms are balanced within this (ångström) looks the same after half a turn |
| `_SAME` | 0.001 | `src/pormake/assembly/several_bonds.py` | Round squared distances to this many square ångström before pairing atoms. Differences below the precision of a typical crystal should leave ties to the order of the atoms. The total cost of changing the order is at most the square of this step. |
| `_NO_DIRECTION` | 0.1 | `src/pormake/assembly/twist.py` | If the mean of the atoms is this close to the point (ångström), rounding can turn the axis by several degrees. Take the direction from the nearest anchor instead. |
| `MAX_BEND_FOR_ROOM` | 3.0 | `src/pormake/assembly/laying_linkers.py` | What the bonds of a bent linker may cost to avoid the last bit of overlap: as much as one bond that is bent by 25 degrees. With 1.5, atoms of ZIF-8 on the regular net stay at 74% of their van der Waals distance. With 4, linkers of the zinc 2-methylimidazolate with the net `qtz` turn to the side where they do not lie in the crystal |
| `MAX_REST` | 0.05 | `src/pormake/assembly/laying_linkers.py` | A linker may only bend its bonds by `MAX_BEND_FOR_ROOM` where the rest of the energy, overlap included, is as low as anywhere. Up to this much above, a part of the allowance is left. An overlap that costs less than this is a weaker reason to turn the linker to another side |
| `CLASH_SCAN_STEP` | 5 | `src/pormake/assembly/laying_linkers.py` | Step of the angle when a linker has to turn away from other atoms |
| `N_REFINEMENTS`, `REFINEMENT` | 6, 4 | `src/pormake/assembly/laying_linkers.py` | The best angle is refined so often, each time with a step that is smaller by this factor, down to 0.001 degrees. With steps of 1 degree, an error of 1e-6 in the net moved a linker by a whole step, and the next ones with it |
| `STAY_WEIGHT` | 0.1 | `src/pormake/assembly/laying_linkers.py` | Weight of a squared turn (radian). It keeps a linker in its place where all angles are the same |
| `NO_SIDE` | 1e-9 | `src/pormake/assembly/laying_linkers.py` | A linker looks the same after half a turn about its axis if neither side is heavier by more than this (ångström, mean over its atoms). Rounding errors are smaller, and what files leave of a symmetry is larger |
| `SAME_TWIST` | `radians(0.01)` | `src/pormake/assembly/laying_linkers.py` | If a linker was turned by less, its neighbors are not looked at again |
| `MAX_AT_ONCE` | 1,000,000 | `src/pormake/assembly/linker_states.py` | Up to this many distances are found at once, for several states of the linkers. It limits memory: a million take 16 MB. The result does not depend on it |
| `NO_CLASH` | 1e-4 | `src/pormake/assembly/laying_linkers.py` | An overlap that costs less is none: two atoms that are too close by 0.001 ångström |
| `MAX_CLASH_SWEEPS` | 5 | `src/pormake/assembly/laying_linkers.py` | How often all linkers are turned in this way, since one can get in the way of another |
| `MAX_OUT_OF_PLANE_SPREAD` | 0.25 | `src/pormake/assembly/twist.py` | A group is planar below this ratio. It separates sp2 atoms from sp3 atoms and metal centers in the bundled blocks |
| `MAX_CHAIN_BEND` | 15.0 | `src/pormake/assembly/twist.py` | Bonds bent by less continue a straight chain, for example an alkyne |
| `STRAIGHT_LINKER_RADIUS` | 0.5 | `src/pormake/assembly/twist.py` | A linker without an atom farther from its axis has no twist |
| `SAME_BLOCK` | 0.1 | `src/pormake/assembly/contacts.py` | When the contacts of a packed framework are measured, an image of a rod or sheet is the same block if it lies this close (ångström) to its axis or plane |
| `CLASH_FRACTION` | 0.75 | `src/pormake/assembly/contacts.py` | Atoms overlap when they are closer than this fraction of the sum of their van der Waals radii. Hydrogens of two rings in one plane, which do occur in crystals, stay just above it |
| `SAME_FRACTION` | 1e-4 | `src/pormake/assembly/contacts.py` | Of pairs of atoms that are as close as each other within this, the one with the lowest numbers is named |
| `_H2_LENGTH` | 0.74 | `src/pormake/assembly/doubts.py` | If the fit between blocks reports no overlap, check hydrogen atoms attached to heavier atoms even within a single block. Two closer than the H₂ bond length (Å) merit a warning. This leaves the fit and `min_contact` unchanged |
| `_MIN_HYDROGEN_BOND` | 1.5 | `src/pormake/assembly/doubts.py` | A hydrogen atom on N, O or F at least this far (ångström) from another such atom can be a hydrogen bond, and the warning says so. Strong ones measure 1.5 to 1.7 |
| `DEFAULT_RADIUS` | 2.0 | `src/pormake/assembly/contacts.py` | Radius of metals that have no tabulated value |
| `MIN_CELL_HEIGHT` | 2.0 | `src/pormake/assembly/contacts.py` | No sound structure has lattice planes closer than this. Contacts are not searched for in such a cell, because every atom has a nearly unlimited number of neighbors there |
| `MAX_DENSITY` | 0.3 | `src/pormake/assembly/contacts.py` | The same for more atoms per cubic ångström than this. Diamond has 0.18 |

## Orientation of nodes

For blocks with recorded cuts, the finite builder first compares the number
of bonds at each joint, then the elements of the partners, then their other
neighbors. Each end that knows its partner has one vote. For a pairing of
`n` bonds, a change of element costs `2n + 1` so it outweighs all changes
of surroundings. Over the net the base for each priority is twice the
number of listed ends plus one. This also covers an atom facing several
partners. A constant cost on an edge cannot decide its direction. If the
usual geometry search proposes an arrangement with the same cost, its
order of the fits breaks the tie.

To choose the window we rebuilt 39 crystals known to be difficult and
300 other crystals that could be built by type. For each atom we counted
its neighbors of each element. A rebuild agrees if the numbers of all
these environments per formula unit agree with the crystal. This check
does not establish that the coordinates agree.

| Extra RMSD allowed on the net | Agree among 39 | Agree among 300 | Median maximum node RMSD after building the 300 |
| ---: | ---: | ---: | ---: |
| 0 | 11 | 285 | 0.118 |
| 0.05 | 19 | 292 | 0.118 |
| 0.10 | 21 | 292 | 0.118 |
| 0.15 | 21 | 292 | 0.120 |

At 0.10 the counts reached the best values observed in both groups.
Without records of the cuts, 278 of the 300 agreed. At 0.10, those same
278 and 14 more agreed.
Allowing an RMSD of 1.0 regardless of the best fit had recovered 37 of
the 39, but it could put adjacent arms of a square node on opposite
sides, raising the RMSD from zero to 0.825. The builder now keeps the
square and reports any changed partner elements.

When matching directions by cosines, one change costs more than the largest
possible difference of their sums, twice the degree of the node. The search
also keeps the orders suggested by geometry alone. When pairing atoms at
a point, one change costs more than the largest possible sum of squared
distances. If one pair of atoms would occur twice, an integer assignment
limits each pair to one bond. The first bond in input order that still
allows a complete pairing within the tolerance of the minimum is taken.
The cache of 4096 point comparisons in
`partner_orders.py` saves solving the same assignment at repeated slots.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `PARTNER_WINDOW` | 0.10 | `src/pormake/assembly/partner_orders.py` | Additional RMSD allowed for keeping partners. Stop at `GOOD_FIT` (0.3). When the best fit itself exceeds 0.3, keep only fits tied with it. |
| `SAME_FIT` | 1e-6 | `src/pormake/assembly/partner_orders.py` | Treat fits within this RMSD of the lowest remaining one as tied. Prefer the original hand and then the order of the points. Also used for ties in summed squared RMSD when forcing compatible bond counts. |
| `MAX_POINTS_FOR_ALL_ORDERS` | 6 | `src/pormake/assembly/fits.py` | Up to this many connection points, all orders are tried, at most 720. With more, pairs of points are laid over each other to find the orders worth trying |
| `N_PAIRS` | 10 | `src/pormake/assembly/fits.py` | How many pairs of points are laid over each pair of directions then. One finds the best fit of 98 % of all blocks and slots, ten of all but 1 in 5000 |
| `MAX_PAIR_COSINE` | 0.99 | `src/pormake/assembly/fits.py` | Two directions closer to one line than this do not fix a rotation, so they are no pair |
| `RELATIVE_RMSD_TOLERANCE` | 1e-2 | `src/pormake/assembly/fits.py` | Two fits are equally good within 1 %. Compare fits that give the same bond count to each neighbor. A different count can make a better fit impossible to join. |
| `ABSOLUTE_RMSD_TOLERANCE` | 1e-3 | `src/pormake/assembly/fits.py` | The same for fits that are nearly perfect |
| `MIN_MIRROR_GAIN` | 0.03 | `src/pormake/assembly/fits.py` | The mirror image of a chiral block is used if it lowers the RMSD by this much, on the regular net and in the finished structure, to preserve more recorded partners within this tolerance, or for the reasons at `MIN_GAIN` and `MIN_CONTACT_GAIN` of `cells.py`. It turns the connections by about 2 degrees, a tenth of what makes a block unsuitable |
| `MAX_MIRROR_DISPLACEMENT` | 1.0 | `src/pormake/assembly/fits.py` | A block equals its mirror image if no atom is farther than this from its partner. It is less than a bond length, so no two atoms can have changed places. If the user forbids mirror images, a smaller twist counts as well: the block must have an improper operation within `MAX_SHIFT` |
| `SAME_ORIENTATION` | 0.02 | `src/pormake/assembly/orientation.py` | Two orientations that differ by less than this at the connection points look the same to the neighbors and count once |
| `N_CHOICES` | 3 | `src/pormake/assembly/orientation.py` | Combinations that are built for each of the two estimates. With only the first one of each, 33 of 282 searches ended with more strain, by up to a factor of 2.5, also where the estimates of the others were clearly higher |
| `CLOSURE_WEIGHT` | 10.0 | `src/pormake/assembly/orientation.py` | Weight of the strain on the net (square ångström) against the energy of the joints |
| `LONELY_WEIGHT` | 100.0 | `src/pormake/assembly/orientation.py` | A missing partner costs as much as a gap of 1 ångström. This brings open ends together and favours matching bond counts when choosing which ends to face. |
| `MAX_ATOM_PAIRS` | 500,000 | `src/pormake/assembly/orientation.py` | Above this many pairs, score joints in batches and look up overlapping atoms in a tree. For 322 fits at each end and 24 atoms per joint, a single full complex array would take 956 MB. A batch of 500,000 takes 8 MB. All fits compete. |
| `MAX_LISTED_CHOICES` | 5000 | `src/pormake/assembly/choice.py` | Up to this many combinations of orientations, all are tried and the best one is certain. Above, the search is a heuristic. A debug message says which it was |
| `MAX_FORCED_MOVES` | 50 | `src/pormake/assembly/choice.py` | How often the heuristic forces a node into another orientation. It limits the work and not the time, so that every computer gives the same result |
| `MIN_GAIN` | 0.01 | `src/pormake/assembly/choice.py` | The search does not follow smaller improvements |
| `SAME_COST` | 1e-3 | `src/pormake/assembly/choice.py` | Combinations whose costs differ by less are equal, and the first one is taken |
| `SAME_ROOT` | 1e-3 | `src/pormake/assembly/choice.py` | Overlaps, gaps and bends are squared. An error of the positions changes the root of such a cost by the same amount, whatever its value, so costs whose roots differ by less are equal, too. An error of 1e-5 ångström in one overlap or gap changes the root by about 1e-4 |
| `SAME_VECTORS` | 1e-4 | `src/pormake/assembly/orientation.py` | Parts of a net whose vectors differ by less (ångström) are rated once. If the vectors were rounded instead, two equal parts next to a border of the rounding would be told apart |
| `MIN_GAIN_PER_EDGE` | 0.01 | `src/pormake/assembly/orientation.py` | Average improvement per edge worth building a structure for. Two planes 6 degrees apart cost 0.02 |
| `MAX_SUPERCELL_NODES` | 2000 | `src/pormake/assembly/orientation.py` | Largest net for which a larger cell is considered; limits time |

## Exact symmetry of blocks

`src/pormake/blocks/block_symmetry.py` finds the operations that map the atoms of a block onto each other.
Elements and bonds have to agree, and connection points are atoms like the others. It gives up the
operation that is most off until the others are a group that moves no atom farther than allowed, and
averages the atoms over it. For the 891 blocks tested then and a limit of 0.1 ångström, no other choice leaves a
larger group; with 0.5 ångström, one does for 3 of them.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `MAX_SHIFT` | 0.1 | `src/pormake/blocks/block_symmetry.py` | How far (ångström) an atom may move by default. The paddlewheel `N409` as it was in version 0.2.3 needs 0.098. With this value, 73 of 661 bundled nodes and 73 of 241 linkers get more symmetry than they have. A biphenyl group that is twisted by 20 degrees keeps its twist |
| `LARGEST_LIMIT` | 0.5 | `src/pormake/blocks/block_symmetry.py` | A larger limit (ångström) is an error. With 0.8, atoms of 21 of 872 blocks came closer together than half their distance, and structures with overlapping atoms followed. With 0.5, none did |
| `OFF_LINE` | 0.1 | `src/pormake/blocks/block_symmetry.py` | A block counts as a line if no atom is farther (ångström) from it |
| `MIN_REACH`, `MIN_SINE` | 0.4, 0.3 | `src/pormake/blocks/block_symmetry.py` | Two atoms give the first guess of an operation. They have to be this far from the center, as a fraction of the size of the block, and the sine of the angle between them this large. Otherwise a small error of theirs turns the block by too much to find the images of the others |
| `N_REFINEMENTS` | 4 | `src/pormake/blocks/block_symmetry.py` | How often a guess is improved with all atoms |
| `CONVERGED`, `MAX_ROUNDS` | 1e-12, 200 | `src/pormake/blocks/block_symmetry.py` | The atoms are averaged until they stay in place (ångström) |

## Equivalent linkers and nodes

`src/pormake/assembly/equivalence.py` and `src/pormake/assembly/regular_nodes.py` try the groups of operations
of a net from large to small.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `MAX_EXCESS` | 0.2 | `src/pormake/assembly/equivalence.py` | Linkers are made alike if the energy of joints and overlap rises by no more than this fraction, and by `SAME_ENERGY` for each linker. Around a single metal atom some overlap cannot be avoided, and it differs a little between arrangements that are all possible. If no more linkers become alike than before, the strain must not rise at all |
| `SAME_SHAPE` | 0.2 | `src/pormake/assembly/linker_states.py` | Two placed blocks are the same if their atoms, without hydrogen, differ by less than this (ångström, root mean square). Paddlewheels cut from a crystal are no exact squares and have to count as such |
| `SAME_ATOM` | 0.5 | `src/pormake/assembly/linker_states.py` | No atom may differ by more than this. It is a third of a bond length, so no two atoms can be mixed up |
| `SCAN_STEP` | 5 | `src/pormake/assembly/linker_images.py` | Step (degrees) of the twist of a set of linkers. The best one is then refined to 1 degree |
| `MAX_ALIKE` | 3 | `src/pormake/assembly/equivalence.py` | If even the largest possible group leaves several sets of linkers, this many groups are tried to give all sets the same surroundings |
| `MAX_COMMON_TWISTS` | 8 | `src/pormake/assembly/equivalence.py` | Twists that are tried for this |
| `MAX_DISTANCES` | 30,000,000 | `src/pormake/assembly/equivalence.py` | The search ends after so many distances between atoms, about two seconds. It limits the work and not the time, so that every computer gives the same result |
| `MAX_COMBINATIONS` | 256 | `src/pormake/assembly/regular_nodes.py` | Up to this many combinations of node orientations under a group, all are compared. Above, the sets of nodes are changed one after the other |
| `MAX_EQUAL` | 2 | `src/pormake/assembly/regular_nodes.py` | How many combinations of node orientations are built if several are kept by as many operations and cost the same. Atoms far from the joints tell them apart |
| `SAME_FIT` | 1e-3 | `src/pormake/assembly/regular_nodes.py` | Orientations whose atoms are as close to those of an image within this (ångström) are equal, and the first one is taken |
| `MAX_GROUPS` | 60 | `src/pormake/assembly/net_symmetry.py` | Groups that are listed for a net. This takes one second for the largest net in the package, and less than 0.02 for half of them |
| `MAX_IMAGES` | 1,000,000 | `src/pormake/assembly/net_symmetry.py` | Nets with more operations times slots are left alone, to save memory. `pcu * 4` is still looked at, `pcu * 5` is not |
| `KEPT_NETS` | 8 | `src/pormake/assembly/net_symmetry.py` | Nets whose groups are remembered, so that a series of builds on one net finds them once |

Arrangements whose energies per linker differ by less than `SAME_COST` and `SAME_ROOT` allow are
equal, and the first one is taken. On many nets, several arrangements are equally good for reasons
of symmetry. Without this, rounding chose between I-43m and Pn-3m for ZIF-8, and computers did not
agree.

`METHYL_RADIUS` in `src/pormake/assembly/linker_states.py` is the radius of a methyl group as one sphere,
1.575 ångström. Its hydrogen atoms turn freely and get out of the way afterwards, see
[below](#methyl-groups). With a larger radius, the arrangement of ZIF-8 would count as crowded,
because three methyl groups meet in each of its windows. Linkers that already differ by less than
2 degrees (`ALREADY_ALIKE`) are left as they are.

## Methyl groups

On a mirror plane, a rotation and a reflection can both carry the first
group to its copy. They give the same three sites but can exchange hydrogen
numbers. `methyl_choice.py` takes the rotation first. This keeps the order
in ZIF-8 when equally short body diagonals exchange places in the primitive
cell.

`src/pormake/assembly/methyl_symmetry.py` turns the groups of a finished structure, and
`src/pormake/assembly/atom_symmetry.py` finds the operations of its other atoms.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `TOLERANCES` | 0.1, 0.02, 0.004 | `src/pormake/assembly/atom_symmetry.py` | An operation counts if it brings every atom this close (ångström) to an equal one. Blocks from crystals are off by some hundredths. The first value whose operations form a group is used |
| `SAME_ATOM` | 0.3 | `src/pormake/assembly/atom_symmetry.py` | An atom that moves by less (ångström) is on the axis or plane. It is more than two errors of the first tolerance, and less than half of a bond to hydrogen |
| `KIND_RADIUS` | 4 | `src/pormake/assembly/atom_symmetry.py` | Atoms can only be equal if the bonds around them are, up to so many away. This saves time. Equal blocks whose lists of bonds differ count as different |
| `N_PROBES` | 8 | `src/pormake/assembly/atom_symmetry.py` | Atoms that are looked at before all others. It saves time and decides nothing |
| `STEP` | 5 | `src/pormake/assembly/methyl_symmetry.py` | Degrees between the turns that are compared. Mirror planes ask for multiples of 30 |
| `SMALL_STEPS` | 0, 1, -1, 2, -2, 3, -3 | `src/pormake/assembly/methyl_symmetry.py` | Turns (degrees) that are tried from the best one, by groups that no mirror plane holds |
| `MARGIN` | 0.005 | `src/pormake/assembly/methyl_symmetry.py` | Hydrogen atoms are kept apart by this fraction of the van der Waals distance more than needed. Otherwise many would lie at the limit, and rounding would decide whether they overlap |
| `OTHER_BLOCK_WEIGHT` | 4 | `src/pormake/assembly/methyl_symmetry.py` | How much more an overlap counts between blocks than within one. `info["min_contact"]` only knows the first kind. With 1, neighboring groups of one ring mesh at the cost of other blocks: the closest contact of `fcu` with `N419` and `E205` was 0.690, with 4 it is 0.732 |
| `REPULSION_WEIGHT` | 0.01 | `src/pormake/assembly/methyl_symmetry.py` | Weight of the inverse twelfth power of the distance, as a fraction of the van der Waals distance. It chooses between turns without any overlap, and is too small to cause one |
| `SAME_CONTACT` | 0.002 | `src/pormake/assembly/methyl_choice.py` | If atoms overlap, a symmetric arrangement may have a closest contact that is lower by this. If it is even lower and the overlaps are more than before, the groups stay as they were |
| `MIN_ARM`, `FADING`, `MIN_DIRECTION` | 0.3, 0.3, 0.05 | `src/pormake/assembly/methyl_symmetry.py` | Atoms closer to the axis of a group than the first (ångström) do not tell where 0 degrees is. The influence of others falls by a factor of e with every step of the second (ångström). If what is left is below the third, as a fraction, a mirror plane tells it |
| `SAME_COMPONENT` | 1e-3 | `src/pormake/assembly/methyl_symmetry.py` | Compare absolute components of a unit vector in axis order. Differences below this are less than about 0.06 degrees, well below the smallest turn of one degree. Take the first smallest component to start a turn and make the first largest component of a mirror normal positive so its sign cannot exchange hydrogens |
| `ODD_ANGLE` | 0.271828 | `src/pormake/assembly/methyl_symmetry.py` | Six directions are equally good for 0 degrees. The one next to this angle (radians) is taken. No symmetry puts two equally far from it, so rounding cannot decide |
| `MAX_UNEVEN` | 30 | `src/pormake/assembly/methyl_symmetry.py` | Three hydrogen atoms are a methyl group, or another one like it, if they are 120 degrees apart around the axis, up to this. In the bundled blocks they are off by 3 degrees at most, and by up to 19 in `N330` |
| `MAX_GROUPS` | 100 | `src/pormake/assembly/methyl_choice.py` | Groups of operations that are tried. Twelve frameworks that were looked at needed 9 at most |
| `MAX_IMAGES` | 1,000,000 | `src/pormake/assembly/methyl_symmetry.py` | With more operations times methyl groups, only the smallest cell is looked at, to save memory |
| `MAX_THOROUGH` | 30 | `src/pormake/assembly/methyl_choice.py` | Up to this many sets of equivalent groups, the search begins with every turn of the first set, above it with the two best. 96 single groups take about 0.1 second |
| `SAME_CARBON` | 0.1 | `src/pormake/assembly/methyl.py` | A group of a cap is that of the linker if their carbon atoms are this close (ångström) |

In 49 structures of 42 to 2160 atoms, this lowered the closest contact by more than 0.002 only once:
`srs` with `N484` and `E205` went from 0.716 to 0.706, while the sum of its overlaps fell from 138 to
37. It has a strain of 21, so its blocks do not suit the net.

## Settling

After the last arrangement is chosen, all blocks move and turn as rigid bodies, together with
the cell, until the strain of all joints is least. The strain has the weights of the table
[above](#twist-and-overlap). `src/pormake/assembly/settling.py` explains the search,
`src/pormake/assembly/rigid_blocks.py` the strain, and `src/pormake/assembly/moving_vectors.py` its
derivative.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `SAME_STRAIN` | 0.01 | `src/pormake/assembly/settling.py` | What errors in the shapes of the blocks can add to the strain of a joint without any: that of a gap of 0.01 ångström or a bend of 1.5 degrees. [Below](#which-of-two-arrangements-is-taken) is what follows from it. The given arrangement is kept if less than this is gained, so MOF-5 stays as it is |
| `SAME_CELL` | 1e-3 | `src/pormake/assembly/settling.py` | A cell whose vectors are within this fraction of a symmetric one has the symmetry already |
| `JOINT_PRECISION` | 1e-3 | `src/pormake/assembly/settling.py` | Largest norm of all weighted gaps, bends and differences of half lengths together for an exact fit. One gap or difference of 0.0001 Å or one bend of 0.015 degrees is as large. That is less than the errors of the blocks and more than those of the solver. It is also the smallest singular value of a rigid fit: with a smaller one, a motion of a whole ångström or radian would go unnoticed |
| `TURN_LIMITS` | 20, 5, 1 | `src/pormake/assembly/candidates.py` | Largest turn (degrees) of a block when an arrangement is made symmetric. The first value that gives a symmetry is used, and the others as alternatives |
| `MAX_ASYMMETRY` | 0.2 | `src/pormake/assembly/block_images.py` | A block has a symmetry if its connection points deviate by less than this (ångström). Paddlewheels from crystals are no exact squares, and the cell of HKUST-1 with such a one is cubic nevertheless |
| `MAX_ATOM_SHIFT` | 0.6 | `src/pormake/assembly/block_images.py` | The same for its atoms |
| `PART_TOLERANCES` | 0.2, 0.05, 0.01 | `src/pormake/assembly/joint_net.py` | Layers in one cell and nets that interpenetrate are not joined, so where they are is measured. They have a symmetry if every block is this close to the image of another one, in units of the distance between joined blocks. The first value that gives a group is used, and the parts are moved to where the symmetry is exact |
| `SAME_LENGTH` | 1e-3 | `src/pormake/assembly/joint_net.py` | Lattice vectors of a net are equally short if they differ by less than this fraction. Of these, the net alone chooses the ones that all calculations use. Those between which the net does not decide are taken in a fixed order, and not in that of the reduction, which rounding decides |
| `SAME_PLACE` | 1e-6 | `src/pormake/assembly/joint_net.py` | Two linkers side by side between the same nodes have the same mean of their neighbors. Blocks closer than this fraction of the lattice vectors are at one place, and then the arrangement is found without the symmetry of the net, because a place does not tell which block is the image. Rounding errors are about 1e-15 |
| `CLOSED` | 1e-12 | `src/pormake/assembly/joint_net.py` | In a ring or cage, the mean of the neighbors is the same place for all blocks. If the squares of all fractional vectors between joined blocks add up to less than this, nothing repeats in the net, and the given cell stays as it is. Rounding errors give about 1e-30, and the smallest cell that repeats gives far more |
| `MAX_IMAGES` | 1,000,000 | `src/pormake/assembly/joint_symmetry.py` | Bound for the operations times the blocks of one net; limits memory |
| `HINGE_WEIGHT` | `BEND_WEIGHT / 12` | `src/pormake/assembly/rigid_blocks.py` | How strongly a single atom between two blocks, such as the oxygen of a zeolite, keeps its angle. Five silica crystals have 139 to 160 degrees there. Their cells change by less than 1 % for weights between 0.4 and 3 |
| `MIN_BEND` | 15 | `src/pormake/assembly/rigid_blocks.py` | A linker is bent if its two bonds deviate from a straight line by more than this (degrees). Then the side to which it points is searched |
| `MIN_STEP` | 0.5 | `src/pormake/assembly/rigid_blocks.py` | A linker is stepped if its two bonds are parallel but this far (ångström) beside each other. 46 of the bundled linkers are, all others have less than 0.25. Such a linker has a side, too, and COF-300 gets its space group only if it is searched |
| `CLEARANCES` | 1.01, 1.02, 1.04, 1.08 | `src/pormake/assembly/settling.py` | If atoms overlap in the end, they are kept apart by these factors more than needed, one after the other. An arrangement with more overlap than before is never taken |
| `FIRST_STEPS`, `MAX_STEPS`, `LAST_STEPS` | 10, 60, 500 | `src/pormake/assembly/leaning_linkers.py`, `src/pormake/assembly/relaxation.py`, `src/pormake/assembly/candidates.py` | Steps of the search for a minimum: to compare the two ways to begin with a start, with and without contacts, to go on with the better one, and to finish the arrangement that is taken. If it is not finished, the result depends on rounding errors. All starts chosen for a group are followed: with only the one that led after the first steps, two of 60 structures ended with more strain. [Below](#what-the-search-leaves-out) is which steps are left out |
| `MAX_LAST_MOTIONS` | 3_000_000 | `src/pormake/assembly/candidates.py` | The arrangement that is taken gets fewer steps than `LAST_STEPS` if it has more than 6,000 motions: this number divided by that of the motions, but at least `MAX_STEPS`. Only cells with about 1,000 slots or more and no symmetry have so many. For `mtn-e-a`, with 29,382 motions, two searches of 500 steps took a third of the time of the build, and the last 400 of both together lowered the strain by less than 2 % |
| `NO_HINDRANCE`, `STEADY` | 0.1, 1e-3 | `src/pormake/assembly/leaning_linkers.py` | A start is only relaxed with contacts from the beginning if they matter: if they add more than this fraction of `SAME_STRAIN`, or if one of the last two steps, with or without them, still lowered the strain by more than the second fraction. With 1 instead of 0.1, a better arrangement of `acs` with `N481` and `E139` was missed, and with 0.01 instead of 1e-3 one of `qtz` with `N32` and `E142` |
| `SAME_WAY` | 1e-4 | `src/pormake/assembly/leaning_linkers.py` | Two starts have led to the same place if their strains, with and without contacts, differ by less than this fraction |
| `CONVERGED` | 1e-10 | `src/pormake/assembly/relaxation.py` | A search for a minimum ends when a step lowers the strain by less than this fraction, or could not lower it by more |
| `NEARLY_CONVERGED` | 1e-6 | `src/pormake/assembly/relaxation.py` | A search that is one of many ends when two steps lower the strain by less than this fraction. With 1e-5, 39 searches ended before the strain fell again; with 1e-6 three did, and none of them would have led to the best arrangement. As long as it has more strain than the best arrangement so far, it also ends when a step could not lower the strain by more than this fraction |
| `PACE_STEPS`, `MAX_PACES` | 10, 20 | `src/pormake/assembly/relaxation.py` | It also ends if it would need more than 20 times as many steps as the last 10 to become as good as the best arrangement so far. Strain can fall slowly at first and fast later: with 10 instead of 20, better arrangements of `qtz` and `ana` were missed |
| `SKIN`, `WIDE_SKIN` | 0.8, 3.0 | `src/pormake/assembly/atom_pairs.py` | How far (ångström) beyond their contact atoms are listed. A list is used until distances can have changed by this much, so it never misses an overlap. The short list is taken from the long one while that holds |
| `SMALL_DRIFT` | 0.8 | `src/pormake/assembly/atom_pairs.py` | The long list is only made once distances change by less than this (ångström) from one short list to the next; limits time |
| `MAX_DENSE`, `MAX_FULL` | 400, 200 | `src/pormake/assembly/relaxation.py` | Up to this many unknowns the equations are solved as full ones, and up to this many motions are kept as a full matrix; limits time |
| `MIN_BLOCKS_FOR_ORDER` | 600 | `src/pormake/assembly/relaxation.py` | For at least this many free blocks, order shifts and turns in groups of three before solving the damped equations. On the 2,760 blocks of `tei`, factoring one matrix in this order took 0.13 s against 0.20 s for ordering individual motions. Keep individual motions for single-atom hinges. Changing the order shifted the strain per joint from 2.002479 to 2.002727 on `dnf-a`. Keep the original order on smaller systems where the last digits can matter for strands that nearly coincide, as on the 576 blocks of `bpw`. Reuse the permutation only when every sparse index still matches. On `ott-a` this held for 660 of the first 700 solves. |
| `EXACT`, `NEARLY_EXACT` | 1e-3, 0.02 | `src/pormake/assembly/block_images.py`, `src/pormake/assembly/joint_symmetry.py` | If every block is this close (ångström and degrees) to its image under an operation, the structure has this operation. Others that differ by it are not compared any more, which saves most of the time for larger cells of a net. The second value is for questions where only turns of a degree or more count |
| `MAX_ATTEMPTS` | 20 | `src/pormake/assembly/relaxation.py` | How often a step is shortened before the search ends. With 12, three of 43 structures ended before the minimum |
| `PUSHES` | 0.05, 0.1, 0.2, 0.4, 0.8 | `src/pormake/assembly/settling.py` | How far (ångström or radians) the block that moves most is pushed off a ridge. The start with the least strain is relaxed, so the values only have to be spaced closely enough |
| `CURVATURE_STEP` | 1e-3 | `src/pormake/assembly/relaxation.py` | Step for the second derivative of the strain, from differences of its gradient |
| `NO_CURVATURE` | 1e-6 | `src/pormake/assembly/relaxation.py` | A second derivative closer to 0 than this is a rounding error and shows no way down |
| `AT_LIMIT` | 1e-6 | `src/pormake/assembly/rigid_blocks.py` | A cell is at its smallest volume from this fraction above it. Some searches start just there, and their first step would depend on rounding |
| `SAME_CURVATURE` | 1e-4 | `src/pormake/assembly/relaxation.py` | Motions whose second derivatives differ by less than this lead down equally well. Then a fixed order of the motions decides, and not rounding |
| `MAX_BREAKING_MOTIONS` | 200 | `src/pormake/assembly/settling.py` | Examine this many motions at most for a way down. Count them from the dimensions of the two spaces before forming the dense matrix. On `sod-a-a-a`, the eigensolver alone raised peak memory from 0.68 to 1.61 GB for a subgroup beyond the limit. |
| `MIN_BLOCKS_FOR_EARLY_CHECK` | 600 | `src/pormake/assembly/settling.py` | From this many blocks on, reject a candidate if it has already changed how the strands link before the final relaxation. Check again afterwards. On `bpw` (576 blocks) a crossing disappeared by the last step. On `gdm-a` (624 blocks) the candidates that crossed still did so at the end. On `vvi-a` (1,104 blocks), following each of five candidates for the first arrangement took about 50 CPU seconds before all five failed the final check. |
| `MAX_GROUPS`, `MAX_DEPTH`, `MAX_RELAXED_BLOCKS` | 40, 3, 3000 | `src/pormake/assembly/leaning_linkers.py` | Bounds on groups, levels and the number of blocks relaxed. For large groups of independently moving blocks, count each collective bend separately and keep at least the two opposite bends. On `ntt-a` four bends took 30 CPU seconds per draft. The linkers as placed won both times. The second bend won the first search on `mtn-e-a`. |
| `MAX_COMBINATIONS` | 16 | `src/pormake/assembly/leaning_linkers.py` | Linkers that no operation of a group connects can lean to different sides. Up to this many combinations are all tried. With more, all linkers go on to their next side together, and the result can depend on [how the net is described](#names-of-the-lattice-vectors); limits time |
| `MAX_PLACES` | 48 | `src/pormake/assembly/settling.py` | A symmetry can be kept in several places of a net, such as along each diagonal of a cube. This many are compared at most; limits time |
| `SAME_PLACE` | 0.01 | `src/pormake/assembly/settling.py` | Two such places are the same for the blocks if the roots of their strains differ by less than this fraction of the root of `SAME_STRAIN`. For most blocks all are, and nothing more is calculated |
| `WAY_STEPS` | 32 | `src/pormake/assembly/strands.py` | In how many steps the way of the blocks is looked at, to see whether two nets passed through each other |
| `MAX_IMAGES`, `MAX_PAIRS`, `MAX_PASSAGES` | 16384, 524288, 8192 | `src/pormake/assembly/strands.py` | Batch sizes for the crossing check. A skew cell can put millions of images within reach of its faces. Bound the rows while expanding each axis, then the product of the two tree sizes in case every pair overlaps. Keep the path of fewer pairs at once because each needs both strands at two times. |
| `SAME_PLANE` | 1e-6 | `src/pormake/assembly/strands.py` | Two bonds that are this close (ångström) to one plane are on neither side of each other. Symmetry puts many there |
| `END_OFFSET` | 1e-3 | `src/pormake/assembly/strands.py` | By symmetry, two such bonds can also end in one place, and small errors would tell whether they passed each other. So all ends are moved by up to this (ångström), in the same way before and after |

### When the bonds fix the turns

A cut through the middle of a bond leaves two halves of equal length. A difference between
them counts like a gap of that size, with `STRETCH_WEIGHT`. A fit of the joints alone is exact
if all of this together is less than `JOINT_PRECISION`.

An exact fit is kept only if it is rigid. For *n* blocks, the blocks and the cell have
6*n* + 6 motions. Three of them move the whole structure, and each joint fixes five at most.
The center of the first block is held, and all other columns of the Jacobian have to be
independent. This tells whether the arrangement can move, not whether there is another one.

Each fit takes at most `MAX_STEPS`, and only models within `MAX_DENSE` are tried. Layers, fixed
cells, hinges and joints with several bonds are left out, because there the direction of one
bond does not describe the cut. The full strain has to be less than that of the initial
placement by more than `SAME_STRAIN` per joint. It has contacts and twists in it, so it can
be larger than that of another arrangement with bent bonds. No symmetry is imposed, and the
fit fixes the [volume](#volume-and-strain) too.

### What the search leaves out

Most of the time goes into the starts of the search: ZIF-7 has 122 of them in 20 groups. Five
rules leave out work that is not needed for the result.

1. A start that a larger group or an operation of the net has led to is known.
2. Without contacts, many starts of a group come together at the same place. The way from there,
   with contacts, is followed once.
3. If contacts add nothing where the first steps with contacts lead from that place, the start is not
   relaxed a second time with contacts from the beginning. This only holds if the first steps without
   contacts had come to rest. If not, the way with contacts can lead elsewhere. Without this condition,
   2 of 382 random structures ended with more strain, `hcb` with `N96` and `E182` with 0.64 instead of
   0.20, and none with less.
4. A start is given up if it comes to rest without contacts and still has more strain than the best
   arrangement so far. Contacts can only add to that.
5. A search ends when little changes any more, or when it falls too slowly to become as good as the
   best arrangement so far. The one that is taken in the end is relaxed exactly.

The limits of rules 3 and 5 were set with the steps of all 1703 starts of 112 structures: test cases,
zeolites, ZIFs and random blocks on random nets. With these values no better arrangement was missed.
None of the 112 structures ended with more strain, less symmetry or closer atoms than with a search
that leaves out only rule 1. One, zinc benzimidazolate on `rho`, ended with less strain.

### Which of two arrangements is taken

A [rigid fit](#when-the-bonds-fix-the-turns) comes before these rules, and of two such fits the
one with less strain is taken. A fit of the joints that is not rigid gives one more start, unless
bent or stepped linkers have starts without contacts already. What it leads to is compared with
the others only if it has less strain than the best of them by more than the uncertainty in
rule 1. A smaller difference is no reason to give up a turn that symmetry chose.

1. The square root of the strain is linear in the errors of the shapes. So blocks that are
   known no better than `SAME_STRAIN` can explain a difference of these roots of up to the root
   of `SAME_STRAIN`. A symmetry may cost that much, because crystals are symmetric and blocks
   cut from them are not quite. Of all arrangements within this limit, the most symmetric one is
   taken. ZIF-7 needs this: the best arrangement without its threefold axis has 0.21 per joint
   and the one with it 0.24. So does `nbo` with `N409` and `E14`: the search finds a rhombohedral
   arrangement with 0.83, and nothing better came out of 1200 random starts, but the cubic one with 1.00
   is taken. MOF-101 has the same net and a bromine atom more on its linker (COD 4114576). It is cubic
   with a volume of 10,087 Å³. The cubic arrangement has 10,291 Å³ and the other one 9,404 Å³.
   The search with a small group can lead to an arrangement with a larger one. So the symmetry
   of the arrangement with the least strain is measured before it is compared. Without that, a
   crystal on `dia` (`BIBBUL` in CoRE MOF 2019) came out with 0.170 in P2₁2₁2₁ and a cell that is
   42 % off. The arrangement with 0.133 was found in P2₁ only, but has P2₁2₁2₁, too, and its cell
   is within 1.7 % of the crystal.
2. Of several that are equally symmetric, the one with the least strain is taken. One limit for
   both would be wrong: a single net of COF-300 has nearly the shape of the crystal at a strain of
   1.05, and larger cells of the same symmetry, which do not, at 1.09 and 1.26.
3. If their strain differs by less than `SAME_STRAIN` per joint, the one with the largest cell is taken,
   since pores are not empty when a crystal grows.
4. If the cells are equally large, the one that keeps the symmetry of the given arrangement is taken.

None of this depends on the last digits. For zinc imidazolate on 13 nets, the result is the same if
the blocks are numbered in another order, if the operations of the net are listed in another
order, or if the first arrangement is disturbed by 10⁻⁹ ångström.

For this, the search must not stop on a ridge, where the strain falls to either side but
all forces are in balance because of a symmetry. Zinc imidazolate on `rho` has such an
arrangement in Im-3m with a strain of 0.039. In I-43m, one of its subgroups, the cell shrinks
from 29.15 to 28.48 ångström and the strain falls to 0.0015.

Blocks that were cut from crystals are never quite symmetric, and a lopsided cell can absorb
this. With a paddlewheel from a crystal, the first cell of HKUST-1 therefore looks better than the
cubic one by 0.003 per joint.
So the rule also holds for a symmetric arrangement against the given one, but only if the
symmetric one is as good with blocks that are made exactly symmetric.

### Names of the lattice vectors

Two sources can describe the same net with other lattice vectors, another order of the nodes
or another orientation. So all calculations use a description that depends on the net alone
(`src/pormake/assembly/joint_net.py`), and the result is turned back in the end. A net with
symmetry still leaves a choice. For symmetric blocks it does not matter, but the connection points
of a paddlewheel from a crystal are no exact square. So the arrangement that was
found is compared with its images under all operations of the net.

The arrangements that the builder made on 32 nets, with bent and straight linkers, were each
described in three ways. 31 settled to the same structure each time. The other one was `nbo` with a
paddlewheel from a crystal and a single oxygen atom, which folds up: its strain was 0.23 or 0.27,
and the volumes differed by 5 %. With the exact square `N409`, seven descriptions give one result.

The arrangement from which settling starts must not depend on the names either. The builder looks
for the operations that keep the net and its blocks (`typed_by_blocks` in
`src/pormake/assembly/equivalence.py`). It does not ask which slots the source calls equivalent. A file
without a space group gives every node a type of its own, so hardly any operation was left, and
linkers and paddlewheels lay in any way. Of 24 structures on well known nets, each described in
four ways, 10 depended on the description before and 4 do now. Of 28 with random nodes and
symmetric linkers, it was 12 and is 9. The types of the source count only if `permutations` are
given, as for a crystal that was taken apart: such a net describes one structure.

The last step of settling tries the lattice that it was given. The blocks keep the symmetry that was
found for them meanwhile. Without it, a structure on a ridge went down on either side: `nbo` with
`N409` and `E6` had a volume between 26,731 and 27,740 Å³ and a strain of 0.86, and its atoms had not
the symmetry that `info["settled_symmetry"]` named. Now seven descriptions give 18,957 Å³ in R-3m
with 0.72, the least that was found from 1200 random starts, too.

What is left has two reasons. Of several arrangements that are equally good within the tolerances,
the first one is taken, and other names change the order. Most often, this happens before anything
settles. Of 104 structures, 36 on well known nets and 68 with random nodes and straight or bent
linkers, 46 depend on the description, and 32 of these have another strain before they settle
already. And with little symmetry, not all sides are tried.
Larger limits do not help reliably: with 64 instead of 16 `MAX_COMBINATIONS`, one of four such
structures no longer depended on the description, and `fcu` with `N419` and `E6` ended with a strain
of 1.32 instead of 0.90.

If the blocks do not suit the net and no symmetry is left, there are more sides to try than
`MAX_COMBINATIONS`, and it depends on the description which of them are. `ecf` with `N348` and `E198`
ends with a strain between 7.6 and 9.1, although there is an arrangement with 1.7.

### Volume and strain

A net that can fold up keeps the volume that the scaler gave it. For all others the limit is half
of the largest volume that the lengths of the joints allow: sound frameworks with bent linkers
keep more, and several nets have to shrink to it before their strain is small. Neither limit
applies to a [rigid fit](#when-the-bonds-fix-the-turns), where any change of the volume would
open or bend a joint. The scaler sees the connection points and not the directions of the
bonds, so it can take such a volume for free.

`info["strain"]` and `info["strain_before"]` are the values of this model per joint, also where blocks
are exchanged in a crystal. They
include what no arrangement avoids, such as hydrogen atoms that touch across a joint. A
sound framework need not have 0: HKUST-1 has 0.44 and UiO-66 0.58. `max_rmsd`, `mean_rmsd`
and `relax_obj` are those of the scaled net, before anything settled. After it, they would
say nothing about the fit: in a perfect ZIF-8, the connection points of zinc are 0.33
ångström from the straight lines.

## Which nets suit blocks

For finite blocks `rank_nets` tries nets in three steps. The limits for both searches are in `src/pormake/ranking/nets.py`.

| Constant | Value | Meaning and reason |
| --- | --- | --- |
| `max_slots` | 200 | Nets with more nodes and edges in a cell are left out. Building one takes 5 to 15 seconds with a linker of 30 atoms |
| `n_stretched` | 100 | So many nets are stretched, those that fit best as RCSR draws them. For the 22 crystals of the [check](verification.md#check-the-ranking-of-nets), the right one is among the first 8 |
| `_FINITE_BUILDS` | 20 | Default for `n_built` with finite blocks. For the same crystals, the right net is among the first 11 after stretching |
| `_PERIODIC_BUILDS` | 3 | Default for `n_built` with a rod or sheet. Each trial can take seconds even after comparing directions |
| `_ENLARGE_UP_TO` | 2 | The largest number of rods in a cell for which larger cells are tried. One or two rods have little room to take turns. With more, searching four cells can take minutes |
| `_MIN_PROJECTION` | 1e-3 | Smallest projection of a unit bond vector across the rod or sheet. As in `find_orientations`, shorter ones have no reliable direction |
| `_SAME_RMSD` | 0.01 | Nets whose RMSD differs by less are equal, and the simpler one comes first |
| `_SAME_STRAIN` | 0.1 | The same for the strain: a gap of 0.03 ångström at every bond. Values of 0.5 and 1 give the crystals below the same places within two |
| `_SAME_CONTACT` | 0.1 | The same for the closest contact, which decides between equal strains |
| `_MAX_CHOICES` | 1000 | Three or more blocks can take turns in many ways on the types of nodes. No more ways than these are compared |

Nets whose edges are all equivalent are stretched and built in any case. For given numbers of connection
points there are 5 to 40, and many materials are on one. The net of soc-MOF shows why the RMSD is not
enough: `soc` is drawn with square nodes, the linker is a rectangle, and it is only the 11th of 88. Once
the blocks have settled, it has the least strain of all.

Some nets are not tried. Different blocks must alternate, so a net is left out if that is impossible on
it: `tfz` came first for copper paddlewheels and BTC, with paddlewheels bonded to each other. Nets that
consist of several separate ones and names with `-b` whose plain name is found are left out, too.

One rod has the same period on every node. Turn it about its axis in the same 5 degree steps as
the builder, also turned over. Project the bonds to its connection points across the axis. Assign
each to the nearest edge, comparing cosines to six places as the builder does. Every neighbor
needs a whole number of linker ends per period. A linker with four connection points takes two
at a time. For a sheet each face must meet this rule, but one may have more points than the other
because alternate sheets can turn over.

For a rod, take layers with one node type. Try the fewest edge classes first. Compare the RMSD
of the projected unit vectors in steps of twice the turn step in radians, so small differences
favor smaller cells, then compare RMSD itself. Even a large RMSD can work because the layer can
change shape. A square can become a narrow rhombus.

For cells above the limit for enlargement, keep only results without doubts in the given cell.
The builder would stop there too. As in the builder, multiply the sum of the squared gap and bend
errors (`relax_obj`) by `STRETCH_WEIGHT` and divide by the number of junctions for the strain.
Overlapping structures come last. Within the same strain prefer fewer doubts, then more room.

## Which blocks suit a place in a crystal

`rank_blocks` turns every block until its bonds miss those of the unit as little as possible, and builds
the best in the crystal, see `src/pormake/decomposer/exchanges.py`.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `n_built` | 20 | `src/pormake/decomposer/redesign.py` | So many blocks are built. One takes 0.1 to 0.7 seconds in most crystals |
| `_BEND_STEP` | 5.0 | `src/pormake/decomposer/exchanges.py` | Bends are compared in steps of this many degrees, and within a step the block comes first whose size is closer to that of the unit. The bonds of blocks in real crystals are up to 11 degrees away from those of the same bundled block. With steps of 1 degree, `N409`, `E34` and `R49` were not among the 20 in a crystal that consists of them. The block that the unit was recognized as is built in any case |
| `_SAME_STRAIN` | 0.1 | `src/pormake/decomposer/exchanges.py` | Strains that differ by less decide nothing, as for nets |

The bend says much in a rigid crystal. In UiO-66, UiO-67 and MOF-801, these are the linkers of the
database that were built in place of the own one:

| Bend (degrees) | Built | Without doubts |
| --- | --- | --- |
| 0 to 2 | 55 | 33 |
| 2 to 5 | 18 | 5 |
| 5 to 10 | 5 | 2 |
| more than 10 | 42 | 0 |

ZIF-8, MOF-5 and zinc formate give way, and take linkers whose bonds miss by more than that. So the bend only
chooses what is built, and then the strain decides.

## Slips in the files of blocks

People draw blocks and write their files by hand. `src/pormake/blocks/block_file.py` names the
line that it cannot read. These constants find numbers that can be read and are wrong.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `FARTHEST` | 1e6 | `src/pormake/platform/input_checks.py` | An atom farther (ångström) from the origin is refused. Distances to it would lose the digits that matter |
| `MAX_GAP` | 20 | `src/pormake/blocks/block_defects.py` | Nothing is built with a block in which an atom is farther (ångström) from all others. The search for close atoms would take all the memory. In the bundled blocks the largest such distance is 3.25 |
| `LONGEST_BOND` | 1.5 | `src/pormake/blocks/bond_checks.py` | A bond inside a block that is this many times as long as the sum of the covalent radii gives a warning. Of the 162,197 bonds in the bundled blocks, the longest is 1.32 times as long, an O–O bond of `N370` |
| `MIN_DISTANCE` | 1e-3 | `src/pormake/blocks/block_defects.py` | Two atoms closer than this (ångström) have no direction between them, and nothing is built with the block |

## Caps and open ends

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `RADII` | H 0.33, C 0.75 | `src/pormake/assembly/cap_places.py` | Distance of a cap from its connection point. Two of them add up to 1.08 for C–H, 0.99 for O–H and 1.50 for C–C. Other elements have their covalent radius |
| `BOND_SCALE` | 1.2 | `src/pormake/assembly/capping.py` | Two caps on one linker must not come closer than this many times the sum of their covalent radii |
| `TURN_STEP` | 10 | `src/pormake/assembly/cap_places.py` | Step in which a cap that is not flat is turned about its bond, to find where its atoms are closest to those of the old block. A flat cap in the plane of a flat group has two positions only |
| `SAME_MISFIT` | 1e-3 | `src/pormake/assembly/cap_places.py` | Turns whose distances to the atoms of the old block differ by less are equally good, and the first one is taken. Otherwise rounding would decide for symmetric caps |
| `LONG_ARM` | 0.1 | `src/pormake/assembly/cap_places.py` | A connection point that is farther from its atom than usual by more (ångström) is the middle of a longer bond, one to a metal atom. A cap in place of the linker is then farther from the metal atom by the difference, or its bond would be too short. In a finished framework, a cap in place of the metal atom is closer to the linker by it |
| `OUT_OF_PLANE` | 1e3 | `src/pormake/assembly/cap_places.py` | Added to the misfit (ångström) of a cap that leaves the plane it belongs into. No misfit is as large, so such a turn is taken only if there is no other |
| `SAME_ROOM` | 1e-6 | `src/pormake/assembly/cap_places.py` | Caps have equal room if it differs by less |
| `N_ROUNDS` | 5 | `src/pormake/assembly/cap_places.py` | Caps next to each other are turned again until none changes any more, but no more often than this many times the number of caps |
| `SAME_PLACE` | 1e-6 | `src/pormake/blocks/building_block.py` | If the connection points of a block and of the one it replaces are farther apart, it was moved, and it is treated like any other block |
| `SAME_DISTANCE` | 1e-3 | `src/pormake/blocks/building_block.py` | Two atoms are equally far from a connection point if their distances, in units of the covalent radii, differ by less than this. Both oxygen atoms of a chelating group are. Then the first bond in the file counts, and not rounding |
| `SAME_PLACE` | 0.7 | `src/pormake/assembly/edge_cells.py` | A linker leads to a node of the net if the place of the node and the slot differ by less (ångström), along whatever a rod or sheet does not repeat. The slots of two rods in one place are moved apart by up to 1 % of the cell, and unit cells differ by several ångström |
| `JOINED` | 1.0 | `src/pormake/assembly/edge_cells.py` | Two linkers on one edge are joined from end to end if their free connection points are this close (ångström). Joints that miss each other by more than 0.5 are refused |

## Rods and sheets

The first of equally good choices stays first. Compare each value with
the best remaining value, then use the next criterion within that group.
Rounding the values separately can split a tie at a half step. Only the
choice uses these margins. The coordinates, scores and cell stay as fitted.

- In `poses.py` and `rod_patterns.py`, differences up to 1e-6 in direction
  cosines, sums of squared direction differences and relative errors of
  alignment tie. This is smaller than the error from the printed bond
  directions. It also applies to groups of bonds in `rod_neighbors.py`.
  The first of equally perpendicular bonds sets the frame. When choosing
  a reference axis, compare absolute components within 1e-6 in
  `block_net.py` and 1e-3 in `overlays.py`. The latter allows for motion
  during refinement and is less than one tenth of a degree near a right
  angle.
- Two bonds from the same place on a strand can have identical rows in
  the assignment table, as in MOF-74 on `etb`. Among equal assignments
  prefer the one that moves the bond numbers least, measured by the sum
  of squared changes. For `n` bonds the sum is less than `n³`. Multiply by
  the tolerance divided by `n³` and add this to the unrounded costs. A
  gain of one tolerance always wins. Keep the former precision of the
  cost tables, 1e-9 for positions on strands in `poses.py` and 1e-6 for
  direction cosines in `wiring.py`. Both are well below the 1e-3 margin
  for comparing the resulting fits.
- For blocks on strands the pose, wiring and division of the bonds use
  a margin of 1e-3 in their squared errors. The relative weights of a
  stretch along and across a strand are given below. Among equally good
  wirings prefer fewer changes of element, then fewer changes of
  surroundings. Break remaining ties by the starting orientations, then
  by how much the cell is skewed. Ratios of longest to shortest stretch
  within 0.01 tie, less than the strain allowed in a common period.
  After relaxation, compare strain and contact, then changes of partner
  element and surroundings, then volume. A difference of at most one cubic
  ångström in volume cannot decide between similar cells.
- A recorded cut carries no weight in the geometric error. Parallel rods
  and sheets break ties in the same way when choosing joints. The final
  comparison uses `PARTNER_GAP` below. If all arrangements overlap,
  first compare the closest contacts within `SAME_CONTACT`. This also
  applies when comparing the bonds per cell in a larger arrangement.
- Unless a larger cell keeps more bonds under these conditions, it must
  improve the fit by the factor `WORTH`, with a gain beyond `SAME_MISFIT`
  per original cell. Halving a negligible residual does not warrant twice
  the atoms. Turning a linker for room must improve
  the strain by more than `SCORE_TOLERANCE` on the strain scale. When
  trying more turns, the largest bend must also decrease by more than
  `SAME_BEND` (1e-4 degrees), well below the one-degree search step.
- For layers of an existing crystal, `changed_net.py` keeps the first block
  order within 1e-6 of the repeat height and the first of displacements
  within 1e-3 ångström. Both are smaller than the errors of the sites used
  to align the layers.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `PARTNER_GAP` | 0.1 | `src/pormake/rods_sheets/layouts.py` | For parallel rods and sheets, maximum extra root mean square error from gaps and bends, in ångström per end. This is the gap that carries the same weight as twisting a linker. Unlike a sum, it lets us compare cells with different numbers of rods. |
| `SAME_ARM` | 0.05 | `src/pormake/rods_sheets/joint_lengths.py` | Two connection points as far from their atoms (ångström) are the halves of one bond, which then has the sum of both. Rigid copies fitted by all their atoms keep the turn of the crystal when their shared points already meet this closely. |
| `METAL_RANGE`, `OTHER_RANGE` | 0.8 to 1.3, 0.95 to 1.05 | `src/pormake/assembly/bond_lengths.py`, `src/pormake/rods_sheets/joint_lengths.py` | A bond that was cut tells the length of a new one if it is as long as bonds of the two new elements are, relative to the sum of their covalent radii. In the bundled rods and sheets, bonds of metal atoms to N and O have 0.83 to 1.29 times this sum. Without such a bond, the radii are added up |
| `SOUND_RANGE` | 0.82 to 1.18 | `src/pormake/assembly/bond_lengths.py` | A bond between two blocks outside this range gets a warning from both builders. For metal atoms it is `METAL_RANGE`. Double bonds have 0.87 times the sum |
| `SHORTEST_OXO` | 0.66 | `src/pormake/assembly/bond_lengths.py` | Bonds of oxygen to the 14 metals in `OXO_METALS` get a warning only if they are shorter than this times the sum. These metals form double bonds, as in uranyl and vanadyl. In crystals of CoRE MOF 2019, the shortest bonds of U, Np, V and W have 0.67, 0.71, 0.73 and 0.73 times the sum |
| `SAME_SLOT` | 1e-4 | `src/pormake/nets/repeats.py` | A net repeats within its cell if every slot, moved along, meets another one this closely (fraction of the cell) |
| `MAX_STRAIN` | 0.02 | `src/pormake/rods_sheets/block_net.py` | Blocks with different periods are stretched by at most 2 % to a common one |
| `MAX_REPEATS` | 4 | `src/pormake/rods_sheets/common_period.py` | Most periods of a block in that common period |
| `MAX_GAP` | 0.5 | `src/pormake/rods_sheets/block_net.py` | A joint with a larger gap is not a bond any more, and the build is refused |
| `MAX_BEND` | 30.0 | `src/pormake/rods_sheets/block_net.py` | The same for the bend. An ion in the middle of a ring has no direction to it, so this joint has no bend |
| `LARGE_BEND` | 10.0 | `src/pormake/rods_sheets/joint_doubts.py` | A smaller bend disappears when the structure is relaxed. With a larger one, larger cells are tried, and there is a warning if it stays |
| `WORTH` | 0.5 | `src/pormake/rods_sheets/larger_cells.py` | A larger cell is taken if at most this much of the misfit is left for each cell of the net. Where neighbors differ in the crystal, almost nothing is left (SBMOF-1: bends of 3 and not 25 degrees). The rod of MIL-53(Al), whose crystal has one kind, gains nothing |
| `EQUAL_ENDS` | 1e-3 | `src/pormake/rods_sheets/periodic_joints.py` | A linker whose ends can be exchanged this well (ångström, or parts of a unit vector) is tried in one direction on the first search. 65 of the 235 bundled linkers with two ends qualify. Gaps in a crystal are much larger |
| `BEAM_WIDTH` | 300 | `src/pormake/rods_sheets/combining.py` | Partial arrangements kept during the search. In 114 builds, a search four times wider found nothing better |
| `N_REFINED` | 48 | `src/pormake/rods_sheets/combining.py` | Arrangements that are refined afterwards, and the most that `build_all` returns. 16 are too few when each straight linker can turn in several ways |
| `MAX_STEPS` | 300 | `src/pormake/rods_sheets/refinement.py` | Steps of one refinement. Most take 5 to 20, and the longest known one 114. It follows a linker whose ends are nearly in line while it turns about that line. An arrangement that is not finished looks worse than it is |
| `SMALL_STEP` | 1e-9 | `src/pormake/rods_sheets/refinement.py` | A refinement is over when nothing moves farther in one step (ångström, radians) |
| `FIRST_DAMPING`, `LEAST_DAMPING` | 1e-3, 1e-7 | `src/pormake/rods_sheets/refinement.py` | How much a step is held back at first, and at least after one that was too long. They decide how many steps it takes |
| `NOISE` | 1e-13 | `src/pormake/rods_sheets/refinement.py` | Rounding error of the misfit, relative to its largest terms. A step may raise the misfit by this much. Close to the minimum, the change of the misfit is smaller than its rounding error |
| `START_WEIGHT` | 3e-4 | `src/pormake/rods_sheets/refinement.py` | Pull towards the start of the refinement, as a gap in ångström per ångström. Where bent linkers fit equally well over a wide range, it picks the nearest place, and not rounding errors. Real misfits are at least 100 times steeper |
| `HOLD_WEIGHT` | 0.015 | `src/pormake/rods_sheets/refinement.py` | The same for the orientation of a bent linker, as a gap in ångström per radian. If its two bonds are parallel, it may turn about them while the block at one end moves around the other. The search lays it such that planes are coplanar or at right angles, and this keeps it there. A quarter of a turn counts as much as a gap of 0.02 ångström or a bend of 3 degrees |
| `MAX_JOINTS` | 4 | `src/pormake/rods_sheets/combining.py` | Ways to pair up connection points, per edge and pair of orientations |
| `LATTICE_TOLERANCE` | 5e-3 | `src/pormake/rods_sheets/copies.py` | Two lattices are the same if their vectors agree this well (relative) |
| `SCORE_TOLERANCE` | 1e-4 | `src/pormake/rods_sheets/layouts.py` | Two arrangements fit equally well within this (square ångström), and one with a smaller misfit has no gaps and bends. Atoms are compared only within it, to find out if two arrangements are the same crystal |
| `VOLUME_TOLERANCE` | 1e-3 | `src/pormake/rods_sheets/copies.py` | Atoms are compared only if the volumes agree this well, too (relative) |
| `FLAT_CELL` | 1e-6 | `src/pormake/rods_sheets/copies.py` | A cell with less volume than this, relative to a box with the same edges, is flat. Joints that fit badly can span one, and no refinement opened it (92 of the 300 starts of a crystal with 16 connection points per rod). The volume is 1e-16 then |
| `SAME_CONTACT` | 0.01 | `src/pormake/rods_sheets/making_room.py` | Closest contacts are equal within this fraction of the van der Waals distance. Of arrangements that fit equally well, the one with more room comes first, and if that is equal, the less crowded and then the denser one |
| `SAME_CROWDING` | 0.01 | `src/pormake/rods_sheets/making_room.py` | Arrangements are crowded alike within this. It is the sum over all contacts of the square of what they lack to the van der Waals distance, relative to that distance. One more contact at 90 % counts as much. With phosphonates on both sides, the arrangement of STA-12 differs from another one in nothing else |
| `SAME_PLACE` | 0.05 | `src/pormake/blocks/periodic_block.py` | Atoms closer than this are at the same place when blocks or crystals are compared |
| `ROD_ROTATION_STEP` | 5 | `src/pormake/rods_sheets/poses.py` | Start angles of a rod; the refinement finds the exact one |
| `TURN_STEP` | 15 | `src/pormake/rods_sheets/making_room.py` | Step in which straight linkers turn away from an overlap |
| `BENT_TURN_STEP` | 5 | `src/pormake/rods_sheets/making_room.py` | Step in which bent linkers are turned where turning straight ones does not prevent overlap. The best angle is then refined to 1 degree |
| `BEND_LENGTH` | 0.5 | `src/pormake/rods_sheets/overlays.py` | Converts a bend into a length: bending a bond by 0.1 rad costs about as much energy as stretching it by 0.05 ångström |
| `TWIST_WEIGHT` | 0.01 | `src/pormake/rods_sheets/overlays.py` | Weight of the twist against gaps and bends. It decides between arrangements that fit equally well, and never outweighs a gap of 0.1 ångström |
| `FREE_TURN` | 1e-4 | `src/pormake/rods_sheets/overlays.py` | A linker is free to turn about its axis if a full turn changes the misfit by less than this (square ångström) |
| `MEMORY_WEIGHT` | 1e-6 | `src/pormake/rods_sheets/overlays.py` | How strongly a linker that is free to turn keeps its orientation, relative to the pull of the connection points (square ångström). Far above rounding errors, far below real differences |
| `SAME_MISFIT` | 1e-6 | `src/pormake/rods_sheets/overlays.py` | Two linkers fit equally well within this (square ångström). The first one is then taken, and not the one that rounding errors prefer |
| `PORT_TOLERANCE` | 0.3 | `src/pormake/rods_sheets/pairings.py` | How well the distances between connection points must agree when a linker has several at one end |
| `LINKERS_AT_ONCE` | 10_000 | `src/pormake/rods_sheets/pairings.py` | Linkers that are laid onto connection points together. This limits the memory: each takes about 3 kB for the moment |

A ring between two groups without planes, such as the phosphonates of YAYPAR, has
no preferred twist. Even a small departure from a straight line in its bonds can
turn it far during refinement. So `refinement.py` also lays these linkers on the
refined cell with the turns they had at the start. The same search for room is
made from both sets of turns. In YAYPAR the eight rings have room after a quarter
turn together. With the sheet of OVUCOY the separate turns fit better.

If atoms still overlap or a bend exceeds `LARGE_BEND` and a larger cell has
not helped, the builder tries the original cell again. It exchanges even
equal ends. In the cage of `E43`, for example, this can put the three bridges
in the spaces between their former places. For a linker with an offset it
starts with the turn found before closing the cell and uses `START_WEIGHT`
in place of `HOLD_WEIGHT`, so the cell can move with the linker. This second
fit is kept only if the largest bend and the strain both fall and the closest
contact improves by more than `SAME_CONTACT`.

### Blocks whose bonds are known

These belong to nets of blocks: rods or sheets next to finite blocks, rods in several directions,
and crystals that are built again.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `PERIOD_WEIGHT` | `100 * STRETCH_WEIGHT` | `src/pormake/assembly/rigid_blocks.py` | Weight of the difference between the period of a rod and the lattice vectors along which it runs. A joint that is stretched by 0.1 ångström changes a period by 0.001 ångström, which is less than any crystal tells |
| `_ROUNDS` | 12 | `src/pormake/rods_sheets/block_net.py` | How often blocks are turned and joints closed before all is relaxed together. With 4 or 40 rounds, no arrangement of 79 crystals differed by 0.05 ångström |
| `_ARM` | 0.5 | `src/pormake/rods_sheets/block_net.py` | Converts a bend into a length in these rounds, as `BEND_LENGTH` does |
| `_PERIOD_FACTOR`, `_STAY_FACTOR` | 30, 1e-3 | `src/pormake/rods_sheets/block_net.py` | The same as `PERIOD_WEIGHT` in these rounds, and a slight wish to stay, which decides only what no joint does |
| `_TURN_STEP` | 30 | `src/pormake/rods_sheets/block_net.py` | Step in which linkers with two neighbors are turned about the line between them |
| `HOLD_WEIGHT` | 1e-3 | `src/pormake/assembly/resting_blocks.py` | Weight of the squared way (square ångström) of a separate net or a layer from its place when some blocks of a crystal are exchanged. No joint says where they are. Without it, the layers of Zn-bdc-dmf slip by 0.8 ångström when its linker is exchanged for the same one. From 1e-3 to 0.1 their step stays within 0.003 ångström, and the lengths and contacts of COF-300 with other linkers do not change |
| `NODE_DISTANCE` | 0.01 | `src/pormake/rods_sheets/block_framework.py` | Two blocks with the same middle, such as rods that wind around each other, get nodes that are this far apart (fraction of the cell). Nets are refused if two nodes are closer than 0.002. No atom moves |
| `BEAM_WIDTH`, `FIRST_WIDTH` | 100, 400 | `src/pormake/rods_sheets/wiring.py` | Partial choices of partners that are kept, and those after the first bond of a block, which says little about its turn |
| `MAX_ENTRIES` | 1_500_000 | `src/pormake/rods_sheets/wiring.py` | Work per layer across the ways to share bonds. A new turn counts one row per choice. A new bond counts one row per joint of each partial choice. Each row has one entry per block and three for the cell. Stop before solving a batch that exceeds the budget. A spread that triples the rod period can exhaust it before even one draft is done |
| `MAX_SITES` | 64 | `src/pormake/rods_sheets/rod_neighbors.py` | Rod points in a cell for the second search. This bounds the matrix of angles between bonds at 4096 entries |
| `MAX_TRIALS` | 10_000 | `src/pormake/rods_sheets/rod_neighbors.py` | Rod frames, direct pairs, finite turns, orders of sites or neighbors and choices of groups tried in total per cell and pass. Count even rejected choices because repeated directions can give factorially many orders |
| `DIRECTION` | 0.002 | `src/pormake/rods_sheets/rod_patterns.py` | Difference of bond cosines when looking for a pair and distance between unit vectors when checking each bond. Nearly parallel pairs within this cosine of parallel or antiparallel do not determine a reliable turn |
| `START_DIRECTION` | 0.08 | `src/pormake/rods_sheets/rod_patterns.py` | Tolerance in place of `DIRECTION` for proposing partners in the second pass. It allows a difference of about 4.6 degrees between unit vectors. In HOVGEG half the rods' points have no partner within 0.002. The final gap, bend and strain limits stay the same |
| `SAME_AXIS` | 0.05 | `src/pormake/rods_sheets/rod_patterns.py` | Two projected origins this close (ångström) can be on one rod. Other joints must close within this distance per coordinate modulo whole periods in the first pass, and within `MAX_GAP` after a least squares fit in the second. Refuse cells compressed below this along any direction in the layer |
| `MAX_ERROR`, `MAX_ANGLE` | 0.1, 0.25 | `src/pormake/rods_sheets/rod_neighbors.py` | To compare a group with the layer net, align both sets of centerd vectors in the plane. Keep groups with one minus their normalised inner product below the first limit, and with turns agreeing within the second (radians). The net may give ideal angles even for a distorted layer. The gap and bend limits on the actual joints still apply |
| `N_SOLVED` | 24 | `src/pormake/rods_sheets/wiring.py` | Complete choices that are relaxed with their atoms |
| `MAX_DIVISIONS`, `MAX_SPREADS` | 24, 16 | `src/pormake/rods_sheets/wiring.py`, `src/pormake/rods_sheets/along_rods.py` | Ways to share the connection points of a finite block, and of all rods, among their neighbors. The best ones for the directions in the net are tried |
| `HALFWAY` | 0.25 | `src/pormake/rods_sheets/wiring.py` | A linker that reaches a rod between two places is tried at both from this part of a period on |
| `MAX_ORDERED`, `N_TURNS` | 6, 500 | `src/pormake/rods_sheets/wiring.py` | Up to 6 connection points, all orders of them are looked at. For more, the orders come from 500 directions |
| `SAME_POINTS` | 0.3 | `src/pormake/rods_sheets/wiring.py` | Two orders are the same if the block is symmetric within this (ångström) |
| `_ROUNDS`, `_LAST_ROUNDS` | 5, 12 | `src/pormake/rods_sheets/wiring.py` | As in `block_net.py`, after each choice and before the best are taken |
| `_PERIOD_WEIGHT`, `_STAY_WEIGHT`, `_AXIS_WEIGHT` | 900, 1e-6, 1e4 | `src/pormake/rods_sheets/wiring.py` | The squares of the factors in `block_net.py`, and the weight that keeps a rod on its axis while it is turned |
| `_SAME_MISFIT`, `_SAME_VOLUME` | 1e-3, 1e-2 | `src/pormake/rods_sheets/wiring.py` | Two choices that agree within this (square ångström, relative) are kept once |
| `ALONG`, `ACROSS` | 1.0, 0.05 | `src/pormake/rods_sheets/poses.py` | Weight of the squared distances along and across a rod against that of directions, when it is laid on a strand. The distance from the axis says little, because blocks differ in size |
| `SPREAD` | 0.2 | `src/pormake/rods_sheets/on_strands.py` | Replaces `ALONG` where a linker holds a rod with several connection points. They belong to one node of the net, but are spread along the rod |
| `_PAIRINGS` | 5 | `src/pormake/rods_sheets/poses.py` | How often connection points are paired with their places while the rod slides along the strand |
| `N_POSES` | 12 | `src/pormake/rods_sheets/on_strands.py` | Ways to lay a rod on its strand that are tried |
| `MAX_CLASSES` | 10 | `src/pormake/rods_sheets/strand_choices.py` | Up to this many edge classes, every choice of them is looked at for strands |
| `MAX_LOOKED_AT` | 20,000 | `src/pormake/rods_sheets/strand_choices.py` | `list_strands` stops after so many edge classes, counted over all choices, and then lacks choices of many classes. This keeps it below 0.3 s |
| `SAME_ARRANGEMENT` | 1e-3 | `src/pormake/rods_sheets/arranger.py` | Two arrangements are the same if strain, contact and volume agree this well |
| `SAME_STRAIN`, `SAME_CONTACT` | 1e-2, 0.01 | `src/pormake/rods_sheets/arranger.py` | Strains within this are equally good; then the one with more room comes first, if the contacts differ by more than the second value |

### New blocks in a crystal

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `_STEPS` | 3, 0.3, 0.03, 0.003 | `src/pormake/decomposer/taking_places.py` | Steps (degrees) in which a new linker is turned about the line between its ends until it lies like the old one |
| `_MARGIN` | 0.05 | `src/pormake/decomposer/taking_places.py` | Turns that cost less than this more than the best one after the first steps are followed to the end |
| `_ATOM_WEIGHT` | 0.1 | `src/pormake/decomposer/taking_places.py` | What it costs if no atom is where one of its element was. It decides between ways that suit the neighbors equally well |
| `_FAR` | 1.0 | `src/pormake/decomposer/taking_places.py` | Atoms farther apart than this (ångström) are not at the same place at all |
| `_HAND_GAIN` | 1e-3 | `src/pormake/decomposer/taking_places.py` | The hand that was asked for is kept unless the other one costs less by this much |
| `_SAME_COST` | 1e-6 | `src/pormake/decomposer/taking_places.py` | Ways whose costs differ by less are equally good, and a rule chooses among them, not rounding. With 1e-4, the cluster of Zn₂(bdc)₂(dabco) would be laid as its own mirror image, which costs 1e-5 more |
| `SMALL_PUSH`, `PUSH` | 1e-3, 0.05 | `src/pormake/rods_sheets/new_block_starts.py` | How far new blocks are pushed (ångström and radians) to see whether they are on a ridge, and together with a turn. Without the first one, `E_benzimidazolate` in ZIF-8 begins on a ridge, and errors of 1e-13 ångström lead to strains between 18 and 36 |
| `SAME_PLACE` | 0.02 | `src/pormake/rods_sheets/new_block_starts.py` | If no block is farther away than this (ångström and radians) after a small push, there is no ridge |
| `SAME_VALLEY`, `NO_STRAIN` | 1e-3, 1e-6 | `src/pormake/rods_sheets/new_block_starts.py` | Two starts have led to equally good arrangements, such as mirror images, if their strains differ by less than this fraction, or if both are below the second value. The first one is taken |
| `WORTH_A_TURN` | 0.5 | `src/pormake/rods_sheets/new_block_starts.py` | If new linkers can be joined as the old ones lay, they are turned another way only if the root of the strain per joint falls by more than this. The crystal has told how its linkers lie, and the shapes of blocks from another crystal leave a root of up to 0.43 in three of four exchanges that reach the right volume. Of 184 exchanges between measured crystals with the same nodes and net, 12 gain 0.1 or more by another turn. It takes the volume farther from the measured one in 4 of them and closer in 2 (by more than 3 %). With 0.4 or more, it is not farther in any |
| `TURNS` | `((90, True), (120, False), (180, False))` | `src/pormake/rods_sheets/new_block_starts.py` | Turns of new linkers (degrees) with which the search begins again. `True` stands for turning each linker by another multiple of it. Of 746 exchanges with blocks of the library, 644 can be joined as the old linkers lay, 660 if every turn is tried where the new ones came to rest, and 672 with these as well. One more, 180 degrees for some of the linkers, adds only one |

## Taking crystals apart

The order of atoms in a rebuilt unit comes from one representative copy.
The sum of pair distances orders the copies. Errors in the distances to
the first two anchors order the candidates for the next anchor. Both
sorts keep input order on a tie. A tolerance applied to all these distances
would renumber atoms even in crystals whose order already agrees everywhere.
Instead, use the same arithmetic for the keys on every computer.

- With two right angles and a third angle of 60 or 120 degrees, the second
  vector projects onto the first by exactly half its length, with the sign
  of the cosine. Use that fraction and the height of an equilateral triangle.
- Add the three contributions to a Cartesian position in cell order. Take
  lengths along the coordinate axis for both single vectors and whole rows.
  A dot product can combine multiplication and addition into one operation
  on one computer and use two on another. That can change the last bit.

The projection along parallel rods or sheets drops the corresponding
coordinates of lattice translations in an integer basis. To compare two
finite copies held by periodic neighbors, subtract the first neighbor's
image from every image in the ordered list. Compare the unit, the resulting
neighbors, the linkers and bond counts exactly. Average the centers after
putting them in the same image. No distance cutoff decides which copies
are one vertex. The cycles must span the remaining directions.

Values that are not listed either limit the time of a search or decide details of one
module. They are at the top of the modules, each with its reason.

A metal can be within the distance limit of the phosphorus in a phosphate
or phosphonate. If the phosphorus has four oxygen neighbors or three oxygens
and one carbon among the nonmetals, look for an oxygen bonded to the same
image of the metal. Keep both bonds through that oxygen and drop the direct
metal–phosphorus pair before comparing distances. In the
[barium bisphosphonate](https://doi.org/10.1021/ic050935m) CEBDOD, Ba1 lies
3.463 Å from P7 and 2.969 and 2.884 Å from their two shared oxygen atoms.
The usual distance comparison alone keeps all three pairs.

When a metal binds the face of a ring or the side of an alkyne, it projects
onto the segment between two bonded carbons. The angle at the nearer carbon
cannot be obtuse. The square of the longer metal–carbon distance is then at
most the sum of the squares of the shorter one and the C–C distance.
The distances must also be similar. In a four-membered metallacycle the
angle alone would give the metal a bond across the ring. Conversely, the
distances alone would give a large metal beyond the end of an acetylide
a bond to the farther carbon.

If the metal projects onto a short C–C segment but only the distance
ratio excludes the farther carbon, warn about the omitted contact.
The nearer carbon must be the only atom screening the farther one and
must keep its metal bond in that image. Each carbon needs three nonmetal
neighbors. Require both metal–carbon distances to be between 0.80 and
1.00 times the sum of the radii. This uses the lower bound for ordinary
metal bonds and restricts the warning to close contacts. A typed bond
list takes precedence. The warning identifies an uncertain coordination
choice and leaves the graph unchanged.

A nearby carbon can also hide an oxygen that belongs to a different
carbon outside the metal's candidate shell. Check every atom that would
screen that oxygen before removing any bonds. Keep the metal–O bond only
when all those atoms are carbons and each either loses its own metal bond
or lies below the ordinary metal–carbon range. Require a metal–O distance
of 0.8 to 1.2 times the sum of the radii and an independent C–O distance
of 0.82 to 1.18 times the sum. These are the lower metal bound and ordinary
nonmetal range from `bond_lengths.py` and the ordinary upper limit for
inferring bonds. Follow both bonds across cell faces. A terminal oxygen,
a second screening element or an ordinary retained metal–carbon bond
still rules out this exception.

For example, the [deposited CMOF-1 structure](https://www.crystallography.net/cod/4103409.cif)
lists Mn2–O3D and Mn2–O3E at 1.892(15) and 1.896(16) Å. A site typed as
carbon lies only 1.456(12) Å from Mn2. It can hide one oxygen directly
and the other through a second carbon that it screens. The inferred bonds
keep both oxygen donors. When filling gaps in a typed bond list, check
that the independent C–O bond survived the collision test and no ordinary
metal–carbon bond that screened the oxygen was reinstated. A warning names a competing site so the user can
check its assignment. The rule does not settle the identity of either
carbon or choose a different disorder model.

For two bonded donors of the same element, such as the oxygens of a
peroxide, apply the same projection test without the carbon distance ratio.
For instance, with V–O distances of 1.68 and 1.88 Å and O–O of 1.37 Å, the
projection of V lies 0.43 Å from the nearer end of the O–O bond. Discarding
the farther oxygen on distance ratio alone would lose a side-on contact.
Beyond the ordinary bond limit, keep the distance comparison. For example,
in HUBQEC the projection falls on the O–O segment even for Mo–O distances
of 2.45 and 2.71 Å. The second lies in the extended donor range and lacks
a similarly long partner. Geometry cannot settle whether both positions occur in a
disordered crystal.

The choice of a disorder group can establish a short C–N bond even
when the original occupancies are partial. In the [KUSQUM model](https://www.crystallography.net/cod/4117964.cif)
N4′ and C37′ have occupancy 0.50 in group 2 and are 1.193(19) Å apart.
For C–N from 0.75 to below 0.82 times the sum of radii, require the
same positive group in the same assembly, equal partial occupancies,
both positions selected at full weight and the same single symmetry
operation. An unnamed assembly can also contain a positive group.
An input with those fields stripped gives no such evidence.

A single short C–C bond can be a triple bond. Two sides of a carbon
triangle can also be short in the reported coordinates, as in LIRNOR
with two sides of 1.237 Å. In OBENAL the two sides measure 1.130
and 1.162 Å. Require both to be within `_MIN_TRIPLE` before treating
the triangle as overlapping positions at full occupancy. Check the closing edge in the
same cell images. In AHUFIU the two short sides are 0.975 and 1.125 Å.

Two full oxygen sites are tested for mutual exclusion when either is open
for selection. Check again after choosing the surrounding sites, opening
both oxygens of every remaining suspect pair. This lets a split metal site
decide which oxygen fits. If the oxygens and a partly occupied neighbor
would form a three-membered ring, choose the three sites together.

Two retained hydrogens identify water when their sites together, including
the alternatives of a split hydrogen, account for two full positions.
The oxygen must be the closest nonmetal to each hydrogen in units of the
sum of radii. A shared proton or one closer to a hydrogen-bond donor cannot
turn a hydroperoxide into water. In 1,000 MOFs and 284 COFs, four apparent
O–O bonds of 1.30 Å at water sites would have cost four Pr–water bonds of 2.50 Å.

A hydrogen 0.97 Å from carbon follows that carbon even if a Cs ion is
3.04 to 3.25 Å away. A discarded nonmetal cannot block a hydride.
While choosing a partly occupied solvent site, a full hydrogen may still
belong to the metal, as in a terminal Zr–H bond of 1.85 Å.

| Constant | Value | Place in `src/pormake/decomposer/` | Meaning and reason |
| --- | --- | --- | --- |
| `BOND_SCALE` | 1.2 | `bonding.py` | Atoms closer than this multiple of the sum of their covalent radii are bonded |
| `HALOGEN_BOND_SCALE` | 1.1 | `elements.py` | Upper limit for Cl–Cl, Br–Br and I–I in both site selection and bond inference. It allows 2.90 Å in a triiodide but stops at 3.06 Å for iodine and 2.64 Å for bromine. The wider search joins I₂ molecules to iodides at 3.15 to 3.29 Å and bromides around one Zn at 2.68 to 2.85 Å |
| `METAL_BOND_SCALE`, `MAX_METAL_BOND` | 1.1, 3.4 | `bonding.py` | Upper limits for two metal atoms, shared with manual cuts through `src/pormake/blocks/metals.py`. For a shared small donor the decomposer also applies the next limits |
| `BRIDGED_BOND_SCALE`, `MAX_BRIDGED_BOND` | 0.9, 3.0 | `bonding.py` | The same between two metal atoms that share an N, O or F atom. In 1,000 development crystals, the bonds of Mo(V) dimers go up to 0.854 times the radii (2.63 Å). Above them come ions that the shared atom holds together: Zr–Zr from 0.877 and 3.07 Å, V–V from 0.915, W–W from 1.0, and pairs with Na or Mg |
| `DONOR_BOND_SCALE`, `MAX_LONG_BOND` | 1.28, 2.8 | `bonding.py` | The same between a metal atom and a donor such as N or O. These distances in the bundled blocks have a gap from 1.28 to 1.36 |
| `_BEHIND` | 1.05 | `bonding.py` | Except for C–C and pairs of like donors within `BOND_SCALE`, the farther atom lies behind the nearer one above this ratio of distances in units of the respective sums of radii. For carbon behind a donor the ratio is 1. Peroxide and nitrate donors differed by up to a factor of 1.02 in 335 crystals |
| `_SIDE_ON` | 1.10 | `bonding.py` | Largest ratio of the farther to the nearer metal–carbon distance for a side-on pair. All 418 triangles in 23 development crystals lay below it. The largest ratios were 1.063 in a ferrocene ring and 1.053 and 1.058 in copper and silver alkynes. In the test geometries the diagonal gives 1.155 in titanacyclobutane and 1.180 in platinacyclobutane. A beta-agostic titanium ethyl gives 1.169 |
| `_SHORT_CC` | 0.93 | `bonding.py` | Warn about an omitted side-on contact for a C–C length from 0.82 up to but excluding 0.93 times the sum of radii. The lower bound comes from `SOUND_RANGE` and the upper bound follows the rigid bond test in `forms.py` |
| `_LENGTH_ERROR` | 0.1 | `listed_bonds.py` | A list of bonds is not used if one of its lengths differs by more (angstrom) from the distance of the two atoms. PORMAKE writes three decimals. A larger error means that the list and the atoms do not belong together, or that the image of an atom is wrong |
| `CONTACT_SCALE` | 1.35 | `bonding.py` | Contacts up to this are reported as doubtful, not bonded. For two carbon atoms it is 2.05 Å, closer than atoms of different molecules ever are |
| `MIN_BOND`, `MIN_BOND_DISORDERED` | 0.6, 0.82 | `positions.py` | Lower limits in units of the sum of the radii. The second applies between disordered nonmetals and when choosing between sites of the same element (O, Cl, Br or I) even at full occupancy. The latter three form single bonds, so Br sites 1.56 Å apart and I sites 1.76 Å apart are alternatives. It gives 1.08 Å for O–O, below the 1.21 Å of dioxygen. The 1,284 crystals had 306 O–O pairs between the two limits, including split sites at 0.90 Å on Zr and 1.02 Å on Sm |
| `_MIN_TRIPLE`, `_LINEAR` | `0.75, np.cos(radians(160))` | `positions.py` | A full C–C or C–N pair opened by nearby disorder can be a triple bond below 0.82 times the radii. Require a C neighbor in line with the pair. DALVEU has C–C≡N at 171° with C–N of 1.17 Å, MIYWIB has C–C≡C at 177° with C–C of 1.20 Å. The angle allows bending at a split site while excluding a trigonal carbon |
| `_SHORT_OXYGEN` | 1.2 | `disorder.py` | Warn about retained O–O distances below this length in ångström. After choosing the positions, 72 pairs in nine crystals were still at 1.097 to 1.192 Å. They are shorter than dioxygen, but distance alone does not establish which position to leave out |
| `MIN_METAL_OXYGEN` | 0.63 | `positions.py` | Lower limit for a metal–oxygen bond. Of 52,509 contacts from 0.6 upwards, six Mn–O and two U–O contacts at split sites were below it, at most 0.621. This leaves 0.009 above the overlaps and 0.011 below a short uranyl bond of 1.68 Å (0.641). For U–O the limit is 1.651 Å |
| `_SHARED_OXYGEN` | 0.72 | `puzzle.py` | If another fixed atom also binds the oxygen within `_LONG_BOND`, the weight of a metal–oxygen bond rises linearly from zero at `MIN_METAL_OXYGEN` to full weight here. This discounts a 1.307 Å Zn–O contact (0.695) in VOSWIL. The V–O bond of 1.592 Å (0.727) at a V–O–Zn bridge in SUVZUG gets full weight. So do short terminal oxo bonds, including uranyl at 1.76 Å (0.672) |
| `_LONG_BOND` | 1.05 | `puzzle.py` | Up to this ratio a bond has its usual weight. Longer bonds count less, down to zero at `MAX_BOND`. An oxygen in VOSWIL can bind a second Zn at 1.965 Å (1.045). A K–O contact at 2.91 Å (1.082) in ZARQAM is too long to count against a short U–O bond |
| `_METALS_APART` | 0.8 | `positions.py` | The same between two metal atoms that are not always there. Those of one cluster are farther apart, those of a cluster in two orientations are closer |
| `_APART`, `_APART_CH`, `_APART_HH` | 2.05, 1.7, 1.2 | `positions.py` | Atoms that are not bonded are at least this far apart. Two positions that are closer exclude each other below `_AVERAGED` = 0.85 of it, in between it speaks against having both |
| `FULL` | 0.99 | `positions.py` | An atom with this occupancy is always there |
| `_MAX_BRANCHES`, `_MAX_WORK`, `_MAX_CONDITIONS` | 2000, 500,000, 20,000 | `selection.py` | Limits of the search for one disordered place: branches, branches times conditions, and conditions of the program. They count work instead of time, so the answer does not depend on the speed of the computer. In 435 crystals the longest search took 135 branches, and the one with the most unknowns, 362, took one. Atoms at random places in a box reach the limit after some seconds. A warning tells when a search was given up |
| `_MAX_TABLE`, `_PAIRS_PER_THING` | 10,000,000, 4 | `selection.py` | Rows times columns of a crowded program. Each pair adds a column and each clash a row. When there are more than four pairs per position, each has more than eight partners on average, enough for two sets of four neighbors. Above both limits even the first branch can take minutes. Take positions one by one, starting with independent atoms that others need, then remove those whose required neighbors are missing. Large sparse programs can still be easy |
| `_DIGITS` | 8 | `selection.py` | Decimal places of costs compared between copies of a region. Roundoff in distances can change the last digits. Even over 20,000 terms the difference stays below 0.001, the range of the preference for earlier positions |
| `_MAX_REGION` | 256 | `connecting.py` | Most heavy positions in one region and most bonds crossing its boundary for a second choice along paths. Every boundary atom can start a search, and each bond back out can finish one path per start. At most 65,536 paths need sorting. Hydrogen atoms can end a chain but never extend one, so they are added last |
| `_BOND`, `_STEP` | 0.95, 0.005 | `connecting.py` | Each bond on a path costs the square of its departure from 0.95 times the sum of the covalent radii, between aromatic and single bonds, plus 0.005. An extra bond thus costs as much as a C–C bond off by about 0.1 Å |
| `_SAME_COST` | 0.01 | `common_symmetry.py` | Selections whose costs differ by less agree equally well with the file. In the 35 test crystals, a symmetric selection costs either the same as the best one or at least 0.5 more |
| `_MAX_SUBGROUPS`, `_MAX_SEARCHES` | 400, 300 | `common_symmetry.py` | Subgroups that are looked at, and selections that are searched for, before every place is chosen by itself. The test crystals need at most 27 searches |
| `_MAX_COMBINATIONS` | 4096 | `common_symmetry.py` | Equally symmetric combinations that are all compared. Beyond it, one place after the other is improved |
| `_FAR` | 12 | `disorder.py` | Of equally symmetric arrangements, the one is taken whose disordered atoms are least close to each other, up to this distance (angstrom). The 6 Å between two chlorine atoms of PCN-223 have to count |
| `_MAX_BRANCHES` | 1000 | `valence.py` | The same for the double bonds of one ligand. Beyond it, the charge is unknown |
| `MOST_NEIGHBORS` | H 1, B 4, C 4, N 4, O 3, F 1, Cl 4, Br 4, I 4 | `positions.py` | Atoms with more neighbors sit next to several positions of a disordered part. When choosing positions, metal atoms count for N and C except at a terminal acetylide. A B or C can have six neighbors in a cage. Require at least three B neighbors and two triangular faces that share an edge to B, with the images matching. A B–B edge can have carbon at either opposite corner, as in the B₁₀C₂ cages of OCILEU. Check again after selection, counting metal contacts at the cage carbon. A discarded B cannot support a face. The usual limits apply outside a cage, including to other atoms bonded to B. Triangular B–B–B and B–B–C faces are allowed. A hydrogen between two overlapping B positions follows the closer one |
| `_ROUNDS` | 8 | `equal_parts.py` | Two parts are the same if their atoms have the same elements around them up to this many bonds away. Rings and small ligands are not larger |
| `_SAME_COPY`, `_SAME_FULL_COPY` | 0.1, 0.5 | `crystal.py` | Copies of an atom this close are one atom on a symmetry element. The second value holds for atoms with full occupancy |
| `_MAX_OPERATIONS` | 192 | `cif_file.py` | No space group has more operations in its usual cell. A file with more is damaged and would only fill the memory |
| `_MAX_POSITIONS` | 200,000 | `cif_file.py` | Atoms times operations. The largest frameworks have some ten thousand atoms per cell. Reading 53,000 atoms takes a second and 0.3 GB |
| `_MAX_OCCUPANCY` | 1.01 | `cif_file.py` | A higher occupancy is taken as 1, with a note. It is as far above 1 as `FULL` is below |
| `_SINGLE_METAL_OXYGEN` | 1.9 | `contents.py` | An oxygen atom with a longer bond (angstrom) to its only metal atom can carry hydrogen that the file lacks. Double bonds, as in vanadyl and uranyl, have 1.6 to 1.8 Å, hydroxide and water about 1.9 and more |
| `MAX_CHELATE_RING` | 7 | `ligands.py` | Atoms in the largest ring that one metal atom closes with a ligand |
| `MAX_TIE_RING` | 8 | `ligands.py` | Atoms in the largest ring that ties two metal atoms together, that of two carboxylates |
| `MOLECULAR_RINGS` | 20, 16, 12, 10, 8, 6 | `ligands.py` | Largest ring that belongs to a molecule. Larger ones are pores. An 18-crown-6 has 18 atoms. The next value counts when the rings do not separate into molecules with the one before |
| `_DETOUR` | 1.64 | `extension.py` | Two points of extension are neighbors unless the way over a third one, closer to both, is less than this many times as long. Values from 1.60 to 1.68 give the names in print for 12 frameworks |
| `MAX_LENGTH`, `MIN_ANGLE` | 3.1, 140 | `hydrogen_bonds.py` | Strong and medium hydrogen bonds between N and O |
| `SAME_SHAPE` | 0.3 | `units.py` | Copies of which some atom except hydrogen is farther from its counterpart have another shape and become a unit of their own. Wider limits give few units less, and a rod that is wrong by half an angstrom already makes other arrangements of the rods fit better than that of the crystal (MIL-68) |
| `_ANCHOR_TOLERANCE` | 0.7 | `matching.py` | Three atoms of a unit are brought to three of a copy if their distances agree this well (angstrom). Values from 0.3 to 1.2 give the same units for all test crystals. It is wide, because a guess that is off is improved with all atoms afterwards |
| `_MAX_PLACEMENTS` | 600 | `matching.py` | First guesses that are tried for one pair of units. The best one was among the first 18 for all units of the test crystals. The limit only matters for units with many equal atoms |
| `_PATIENCE` | 8 | `matching.py` | Steps per atom after which the comparison of two units gives an atom each possible counterpart in turn, which tells most others apart. Of the 2,996 bundled blocks, in six orders of their atoms each, only the cage `N22` with 480 atoms then needs more than 16 steps per atom, and none more than 32 |
| `_MAX_MOVES` | 5 | `units.py` | Copies of a unit are grouped around a representative. It begins as the copy in the middle, sorted by `Shape.extent`, and moves to the mean of its group at most this often. Neither step depends on the order of the atoms in the file. In the crystals tried so far it stays after one or two moves |
| `SAME_ENDS` | 0.5 | `units.py` | The same for connection points, if the unit has at least `_ATOMS_WITH_SHAPE` (4) heavy atoms. A neighbor that is bent aside moves them by some tenths of an angstrom although the unit is the same. For smaller units, such as a single zinc atom, the connection points are the shape |
| `_SAME_FIT` | 0.25 | `recognition.py` | Bundled blocks that fit a unit this equally well are twins; then the one of the main collection is named |
| `_SAME_CONFORMATION` | 0.5 | `recognition.py` | A unit in which an atom except hydrogen is farther (angstrom) from its place in the bundled block gets the remark "in another conformation". The same limit as `FARTHEST` |
| `_SAME_ANGLE` | 40 | `forms.py` | Two bonds of an atom may enclose an angle that differs by this (degrees) in units of the same form. A square and a tetrahedron differ by 70, an octahedron and a prism by 45. Of 327 units of other crystals with the bonds of a bundled block, 12 are beyond it, for example a metal atom with four bonds that is no tetrahedron, or a bent linker in place of a linear one |
| `_FLAT` | 0.3 | `forms.py` | Three bonds whose unit vectors span a smaller volume are too flat to tell an atom from its mirror image. The volume is 0.77 in a tetrahedron and 1 in an octahedron |
| `_DOUBLE_BOND` | 0.93 | `forms.py` | A bond between non-metal atoms with at most three neighbors that is shorter than this, in units of the covalent radii, does not turn. Bonds in aromatic rings and amides have 0.91, those between two rings 0.97 |
| `_ON_A_SIDE` | 0.5 | `forms.py` | Along a double bond, two groups are on the same side or on opposite sides if the cosine of the angle between them is larger than this. It is 1 in a flat group, so half of it leaves room for twisted ones |
| `_SAME_BLOCK` | 1.0 | `library.py` | The same between units of different crystals. A library is more useful if a linker that is bent a little in one of them is one entry |
| `_WORTH_MENTIONING` | 0.1 | `decomposition.py` | Copies that differ by more are mentioned in the summary |
| `_SHARE_OF_TIME` | 0.7 | `library.py` | After this part of the time for one file, `verify` begins no further check. The rest is for writing the blocks, so that a slow proof does not lose them |
| `REPRODUCED` | 0.5 | `proof.py` | A framework is reproduced if no atom except hydrogen is farther from its place, once its cell was laid on that of the crystal. It is a third of a bond length. The cell itself may differ by up to `MAX_STRAIN` |
| `FARTHEST`, `FARTHEST_HYDROGEN` | 0.5, 1.0 | `laying_back.py` | A block of which an atom or connection point is farther from its place in the crystal is not the one that is there. These are the widest limits by which copies are counted as one unit, `SAME_ENDS` and the tolerance of `superpose` in `matching.py`, so no right block fails |
| `_PERIOD_ERROR` | 0.15 | `laying_back.py` | The same for the period of a rod or sheet, as a share of its length. `matching.py` uses this value, too |
| `_SYMMETRY_ERROR` | 0.05 | `comparison.py` | An operation is a symmetry of a crystal if it brings every atom except hydrogen this close to an equal one. Files have about three decimals |
| `_AS_GOOD` | 0.05 | `proof.py` | A structure that has to be mirrored is preferred to one that need not be only if it is closer by more than this (root mean square). It is the distance below which a comparison ends anyway |
| `_COARSE` | 1.8 | `comparison.py` | How far (angstrom) an atom may be from its partner in a first guess, before all atoms are paired within `MAX_DISPLACEMENT`. Only atoms of the rarest kind count here, mostly metal atoms, which are off by less than others. With 1.0, 27 of 28 test crystals give the same results |
| `_MAX_FULL_TRIALS`, `_MAX_PAIRED_ATOMS` | 200, 60,000 | `comparison.py` | First guesses, the best ones first, for which every atom is given a partner, and the number of atoms in all of them. The operations of the lattice make guesses that are equally good at first: up to 192, and the right one was the 61st for ZIF-8. Beyond the limits, the proof says that the search was cut |
| `MAX_DISPLACEMENT` | 3.0 | `comparison.py` | Atoms farther apart are not partners |
| `_TURNED_METHYL` | 1.2 | `comparison.py` | Partners are looked for at least this far (ångström), even if all atoms have to fit. A methyl group that is turned by 60 degrees moves its hydrogen atoms by 1.03 to 1.05. Their distance does not decide whether a framework is reproduced |
| `MAX_STRAIN` | 0.12 | `comparison.py` | Largest difference of lengths between two cells that are compared. If the build says which atom is which, any two cells can be compared, but beyond this limit the crystal is not reproduced: JALPAQ settles with one axis 19 % longer, and all its atoms are within 0.3 Å only after stretching |
| `CH_BOND` | 1.09 | `valence.py` | Length of the bonds to added hydrogen atoms |

The number of missing hydrogen atoms follows from the lengths and angles of the bonds of
a carbon atom. The limits are in `valence.py`. In a distorted benzene ring, both
bonds at one corner can be long and the angle small. For example, C92 in
[UFENAW](https://doi.org/10.1039/D3MA00315A) has bonds of 1.433 and 1.470 Å
at 114.4 degrees. Its terephthalate ring has a mean bond length of 1.399 Å.
Count one hydrogen on a carbon with only two neighbors if it lies in a ring
of six carbons with two or three neighbors each, a mean bond length below
`_DOUBLE_BOND` (1.42 Å) and a root sum of squared distances from the best
plane below `_PYRAMID` (0.25 Å, about 0.10 Å per atom in root mean square).
The six bond vectors must return to the same copy of the starting atom.

Which positions of a disordered crystal are taken together is an integer linear program:
none that exclude each other, and as many of every site as its occupancy says. The costs
`_COST_COUNT`, `_COST_AROUND`, `_COST_CLOSE` and `_GAIN_BOND` in `puzzle.py` have to stay
in this order, so that the number of atoms counts more than the comfort of any one. If the
number still disagrees by more than 0.6 atoms and 15 %, the file does not tell which atoms
there are, and `decompose` refuses the framework by default.

For equally good choices, position number `i` out of `n` adds
`_FIRST * i / n` to the cost, with `_FIRST` = 0.001. When symmetry requires
several positions together, count each group once at its first position.
Renumbering the groups gave two arrangements of the half-occupied zinc
sites of MOF-177-NH2 the same sum. Adding the numbers of all members gave
two arrangements of the zirconium sites in PCN-223 the same sum.

If this choice leaves only molecules, try joining the atoms on the boundary of
each region, starting with metals and branch points. A hydrogen atom that would
exclude a position has to be considered even beyond bonding distance. A short
bond beside a split site can itself be a triple bond. Between full positions,
the higher lower bound of 0.82 then applies only if both have close alternatives.
The search takes compatible paths in order of cost, then adds the other positions
that fit. It preserves the number of each element at partially occupied sites.
A path across a cell face alone proves nothing. The final bonds must join an
atom to a translated copy of itself.

## Bonds and output

- Bonds guessed from distances for a structure or a block use 1.2 times the sum of the covalent radii: the
  default of `covalent_neighbor_list` in `src/pormake/nets/neighbor_list.py`, and `BOND_SCALE` in
  `src/pormake/blocks/periodic_block.py`. For two metal atoms, `cut_blocks` and its bond
  list use the same upper limits as the decomposer (1.1 times the sum, at most 3.4 Å).
  At 3.272 Å the Mn sites of ATIBUA would otherwise form rods after cutting all
  Mn–O bonds. Manual cutting applies no further checks for bridging donors.
- `MAX_BOND_LENGTH` is 3.5 in `src/pormake/assembly/framework.py`. `Builder` warns about joints
  that are longer. A `Framework` made without `bond_images` guesses them: further
  periodic images of a bonded pair count as bonds only below this length.
- `Framework.wrap` moves atoms by whole lattice vectors, so no distance changes. An atom
  on a cell face ends up at 0, never at 1, because some CIF readers count atoms on the
  boundary twice. `_FACE_TOLERANCE` in `src/pormake/assembly/framework.py` is half of the last
  digit that a CIF file holds.

## Blocks on the faces of the cell in the 3D view

A block on a face belongs to both sides of the cell and is drawn on both. Bent linkers push
blocks up to 2 Å off the face, by the same length in a small cell and in a large one, while
large nets have blocks that are closer to a face without being on it. So neither a length nor
a share of the cell can tell them apart. `src/pormake/web/static/render/faces.js` asks the net
instead: it puts every block in the middle between its neighbors, which only depends on the
bonds, and sees which blocks lie in one plane. The plane is on the face if the median of its
blocks is.

| Constant | Value | Meaning and reason |
| --- | --- | --- |
| `EXACT` | 0.1 Å | A plane this close to the face is on it. More than rounding, less than any distance between two planes of blocks |
| `NEAR` | 1.2 Å | It may be this far away if it is alone there. The center of a cluster with a group on one side is not on the node |
| `CLEARLY` | 3 | Alone means that the next plane is this many times further away |
| `MOST` | 0.15 | A block that is further from the face than this share of the cell is not repeated. Bent linkers in small cells reach 0.144 |
| `SAME` | 1e-4 | Blocks have the same place in the net if they differ by less, in cell lengths. The equations are solved to 1e-8 |
| `ATOM_ON_FACE` in `pieces.js` | 0.1 Å | For atoms and molecules that are joined to no other block |

In 69 structures on 17 nets (1428 places on a face among 10899), this misses none and adds
none. A limit of 1 % of the cell misses 336, 3 % misses 92 and adds 34, and 1.2 Å misses 69
and adds 14. Structures on `ths` are left out: bent linkers fold that net so much that its
blocks have no plane any more. In 866 bundled nets, whose nodes are exactly in place, 710 of 260455 places beside a face count as on
it (1 %: 1031, 3 %: 4746, 1.2 Å: 3640). There the net has another shape than the middle
between the neighbors gives; one block more is drawn.

## Limits of downloads and of the web page

They have no scientific meaning.

| Constant | Value | Place | Meaning and reason |
| --- | --- | --- | --- |
| `CONNECT_SECONDS` | 5 | `src/pormake/nets/rcsr.py` | Time to reach each address of a server. A server can have eight, and a firewall may answer for none of them |
| `READ_SECONDS` | 30 | `src/pormake/nets/rcsr.py` | Longest pause during a download |
| `DOWNLOAD_SECONDS` | 600 | `src/pormake/nets/rcsr.py` | Time for a whole file |
| `RETRY_SECONDS` | 300 | `src/pormake/nets/rcsr.py` | A failed download is not repeated for this long, so that a script without network does not wait again for every name |
| `MAX_CONCURRENT_BUILDS` | 2 | `src/pormake/web/app.py` | Builds at the same time |
| `MAX_CONCURRENT_RANKINGS` | 2 | `src/pormake/web/app.py` | Searches for nets at the same time. They have the memory limit of builds, but do not take their places: a build should not wait for minutes |
| `RANKING_BUILDS` | 4 | `src/pormake/web/app.py` | A search for nets builds up to 20 structures, and may take this many times as long as one build |
| `Limits.slots` | 5000 | `src/pormake/web/app.py` | Largest net that is built |
| `Limits.atoms` | 30000 | `src/pormake/web/app.py` | Largest framework |
| `Limits.seconds` | 300 | `src/pormake/web/app.py` | A build is stopped after this. The largest allowed ones take about 10 seconds |
| `_START_SECONDS` | 60 | `src/pormake/web/processes.py` | A build runs in a process of its own, which loads the package first. The time of `Limits.seconds` starts after that: on a busy Windows computer loading alone took more than 3 seconds |
| `MAX_UPLOAD_ATOMS` | 1000 | `src/pormake/web/catalog.py` | Largest block that can be uploaded |
| `MAX_CONNECTIONS` | 64 | `src/pormake/web/server.py` | Connections at the same time. A browser opens about six |
| `_KEPT_SECONDS` | 15 | `src/pormake/web/server.py` | How long a connection waits for the next request. A browser loads the files of a page within a second or two |
| `MAX_KEPT` | 32 | `src/pormake/web/server.py` | Connections that wait for another request. The rest is free for new visitors |

A build of the web page is also stopped when it uses more than 2 GB of memory
(`Limits.bytes` in `src/pormake/web/app.py`). The server enforces both limits from outside
of the build. The largest allowed ones need about 0.5 GB.
