# Verification

> **At a glance**
>
> Compare with something that this code did not produce: a crystal structure, a
> number published by RCSR, or a value counted by hand. A test that only records
> the current output proves nothing. One such record exists, which
> [notices results that change](#when-a-recorded-result-changes).

## The checks for every change

Run them in the root directory of the repository after `make setup`:

```bash
make check    # lint, format-check, types and architecture, a minute or two
make verify   # the same and all tests
```

Everything must succeed. The test suite takes 10 to 20 minutes with four processes.
It needs no network: `conftest.py` gives the tests an empty cache and sets
`PORMAKE_OFFLINE`, so that they neither use nor change the files of the developer.

Tests that need the network are not selected by default. Run them after a change
of `src/pormake/nets/rcsr.py`:

```bash
make test-network
```

While you work on one folder, its own tests are enough:

```bash
make test TESTS=src/pormake/packing
make test TESTS=src/pormake/packing ARGS="-x -k supercell"   # options of pytest
```

## Integers in a browser

Run `make test-browser` after changing lattice arithmetic or how integers identify
atoms, slots or places. It runs Python in WebAssembly under Node. The check of
constants in `tests/test_small_integers.py` cannot see an overflow in a product
of two variables. Pyodide runs those products with the same 32-bit default integers
as in a browser. For example, a large number meant to keep a zero from becoming
the divisor in `_cell_along` became zero itself and the search never ended.

`.github/scripts/browser/suite.py` selects whole files so that new cases run too.
It checks how lattice translations, graph components and neighbors survive a change
of cell, how atoms and bonds repeat in supercells, and whether distinct places and
pairs get distinct numbers. It also checks hash collisions, how blocks take the
places of others, the cells of UiO-66 and UiO-67, rods and sheets in larger cells,
and the atoms left around a defect. The strand tests check that periodic images
keep their identity across batches and that opposite crossings of the same pair
and image cancel. In three expensive files it selects just
the stacks of layers in whole crystals, the numbers of atom pairs in rigid blocks
and caps next to periodic copies.

Choose files that run offline in one interpreter. Tests that need threads, processes,
sockets, signals, files of 4 GB or libraries absent from the browser such as spglib
and pymatgen stay in the ordinary suite. The `network` marker also excludes a test
from this run. No exception is used to decide what to skip. Missing imports,
runtime warnings and errors fail the check. Only passed tests count towards the
minimum in the script. Check the selection before changing that minimum.

## Types

`make types` compares the annotations with the code, using basedpyright. It checks the whole
package without its tests, and warnings count as errors. Every function needs annotations,
private ones included.

- Say what is true, not what silences the checker. An error often shows a real problem,
  such as a `None` that nobody handles. Write a test for it first.
- Arrays are `NDArray[np.float64]` or `NDArray[np.int64]`, and the docstring has the shape.
  In a web browser (Pyodide), default integers have 32 bits, which basedpyright does not tell apart.
- A single number that comes out of an array is an `np.int64` and no `int`. basedpyright does
  not notice this, because NumPy does not say what an index returns. If a function takes both,
  write `int | np.integer`.
- ASE does not say what it returns. Give the result a name with its type before you return it:
  `positions: NDArray[np.float64] = atoms.get_positions()`. For the lattice vectors and the
  symbols, use `cell_of` and `symbols_of` from `src/pormake/platform/ase_values.py`.
- An import that only an annotation needs counts as a dependency between
  [folders](architecture.md#folders), too. Describe what you need with a `Protocol` instead, as
  `src/pormake/nets/repeats.py` does with blocks. Inside of a folder, put it under
  `if TYPE_CHECKING:` if it would slow down the start. Even there it must not make a circle.
- `# pyright: ignore[...]` needs the name of the rule in the brackets and a reason beside it.

### Choices

A value that is one of several kinds gets a type that lists them, and a `match` that names all
of them:

| The value is | Its type | The cases |
| --- | --- | --- |
| an object of one of several classes | `type Block = BuildingBlock \| PeriodicBlock` | `case PeriodicBlock():` |
| one of a few words | `type Stacking = Literal["eclipsed", ...]` | `case "eclipsed":` |
| a member of an enumeration | `class Certainty(enum.StrEnum)` | `case Certainty.PROVEN:` |
| perhaps nothing | `Linker \| None` | `if linker is None:` is enough |

- Leave out `case _`. If somebody adds a kind, `make types` then points to every place that does
  not know it yet (`reportMatchNotExhaustive`). With `if` and `else`, or with `case _`, the new
  kind would be treated like some other one, and nobody would notice.
- Read a word of the user once, where it comes in, and refuse the others there. From then on it has
  the type that lists the words.
- `tests/test_choices.py` finds an `isinstance` or a comparison with a word that should be
  a `match`, and a `case _`. Its two lists, `OPEN_TEXTS` and `OPEN_MATCHES`, have the places where
  nobody can list what comes, such as the words in a file of somebody else. Each has its reason.

## Which check proves which change

| You changed | Look at | It is right when |
| --- | --- | --- |
| How nets are read or expanded | `src/pormake/nets/tests/test_topology_samples.py`, `src/pormake/nets/tests/test_connectivity.py`, `src/pormake/nets/tests/test_expanded_net.py`, `src/pormake/nets/tests/test_topology.py` | All bundled nets have the TD10 of RCSR, and the recorded slots are unchanged |
| The tables of symmetry operations and of their names | `src/pormake/nets/tests/test_space_groups.py`, and `test_slots_of_all_bundled_nets` in `src/pormake/nets/tests/test_topology_samples.py` | spglib has the same operations and Hall symbols for all 530 settings that it knows, every line is a group, every letter of an orthorhombic symbol is a plane of the group, and no slot moves |
| How the symmetry of a CIF file is read | `src/pormake/decomposer/tests/test_cif_file.py` | Every name that spglib has leads to its setting, and names that look alike do not get mixed up |
| The RCSR reader or a correction | `src/pormake/nets/tests/test_rcsr_format.py`, then the sweep [below](#check-all-nets-of-rcsr) | The corrected record reproduces the published sequences, and no net that loaded before fails |
| Download or cache | `src/pormake/nets/tests/test_rcsr.py`, and the network tests | Every failure leaves the old cached file in place |
| The scaler | `src/pormake/assembly/tests/` | The gradient agrees with finite differences; `relax_obj` of the integration builds does not grow; nets that can fold up stay open |
| The distance of layers and rods | `src/pormake/assembly/tests/test_layers.py`, `src/pormake/rods_sheets/tests/test_build_layers.py` | The space between the atoms of neighboring layers equals `gap` |
| The preferred twist | `src/pormake/assembly/tests/test_twist.py`, `src/pormake/assembly/tests/test_contacts.py` | Benzoate is flat and biphenyl twisted, as measured |
| How equivalent linkers or nodes are made alike | `src/pormake/assembly/tests/test_build_alike.py`, `src/pormake/assembly/tests/test_equivalence.py`, `src/pormake/assembly/tests/test_regular_nodes.py`, `src/pormake/assembly/tests/test_net_symmetry.py`, `src/pormake/assembly/tests/test_methyl.py`, `src/pormake/assembly/tests/test_build_descriptions.py` | spglib, which knows neither net nor blocks, finds the listed space groups in the finished atoms; the drawing of a linker makes no difference; permutations of the user and directions between different nodes stay; nothing gets more strain without a gain in symmetry; a net without space group and with other lattice vectors gives the same structures |
| How methyl groups turn | `src/pormake/assembly/tests/test_methyl.py`, `src/pormake/assembly/tests/test_methyl_symmetry.py`, `src/pormake/assembly/tests/test_atom_symmetry.py`, `src/pormake/assembly/tests/test_build_methyls.py` | spglib finds the listed space groups with all hydrogen atoms, I-43m for ZIF-8; no other atom moves; the drawing of a group, errors of 1e-5 ångström and the description of the net make no difference; crowded groups come no closer. A threefold turn with a determinant rounded just below one still leaves the mirror plane to set the first hydrogen direction. Compare `info["min_contact"]` of some crowded structures before and after a change |
| The exact symmetry of blocks | `src/pormake/blocks/tests/test_block_symmetry.py`, `src/pormake/assembly/tests/test_build_symmetrized.py`, `src/pormake/assembly/tests/test_build_hkust1.py` | Molecules drawn with 25 point groups are recognised with errors of 0.02 ångström and come out closer to the drawing; twisted rings keep their twist; HKUST-1 has the space group Fm-3m of the crystal within 0.001 ångström |
| Which nets suit blocks | `src/pormake/ranking/tests/test_nets.py`, `src/pormake/ranking/tests/test_periodic_nets.py`, then the crystals [below](#check-the-ranking-of-nets) | The net of the crystal is at the top for HKUST-1, MOF-5, UiO-66, ZIF-8, MOF-74, MIL-53 and a pillared layer |
| Which blocks suit a place in a crystal | `src/pormake/decomposer/tests/test_exchanges.py`, `src/pormake/web/tests/test_web_decompositions.py` | The own block of a crystal is among the best. Linkers with another angle are refused or have doubts in MIL-53. The bend of a linker is half of the difference of the angles, and the strain is that of the regular net |
| Nodes of one atom | `src/pormake/blocks/tests/test_single_atoms.py` | The angles are those of the ideal polyhedra, the bonds are as long as the sums of the radii by Shannon within 0.06 ångström, and a file of the same name comes first |
| Several bonds to one neighbor | `src/pormake/decomposer/tests/test_blocks_by_type.py`, `src/pormake/decomposer/tests/test_whole_crystal.py`, `src/pormake/assembly/tests/test_several_bonds.py` | Build rho-ZMOF-Mg, MFU-4-Co and CFA-7 by type. Check the bonds by element and the volume per copy of the net against the crystal, leaving guests out. Match every bond including its image. For CFA-7 use the build in the crystal for this last check, as one edge type replaces two shapes of its linker. Count all partners after an exchange. |
| Fitting or orientation of blocks | `src/pormake/assembly/tests/test_orientation.py`, `src/pormake/assembly/tests/test_build_mof5.py`, `src/pormake/assembly/tests/test_build_orientation.py` | MOF-5, built from blocks that were cut from its crystal, has every atom within 0.03 ångström of the crystal, in space group Fm-3m; atoms and bonds of the other builds stay the same, and their fit gets worse by no more than the limits in [numerics.md](numerics.md#placing-nodes-and-scaling) |
| How blocks settle, or a weight of the strain | `src/pormake/assembly/tests/test_settling.py`, `src/pormake/assembly/tests/test_matching_halves.py`, `src/pormake/assembly/tests/test_rigid_blocks.py`, `src/pormake/assembly/tests/test_joint_net.py`, `src/pormake/assembly/tests/test_strands.py`, `src/pormake/assembly/tests/test_settled_crystals.py`, `src/pormake/assembly/tests/test_build_settled.py` | ZIFs, zeolites and quartz have the cells, bonds and angles of their crystals [below](#check-a-build-by-hand); HKUST-1 is cubic from every start; MOF-5 and UiO-66 stay as they are; two versions of NumPy with another BLAS give the same cells; a disturbance of 1e-9, another order of the operations or other names of the lattice vectors change nothing. After rotating a linker, both strands must end at the midpoint of the actual connection sites in their respective images. After a change of the search, compare some nets in Pyodide as well, whose default integers have 32 bits |
| Caps, open ends or the exchange of blocks | `src/pormake/assembly/tests/test_build_defects.py`, `src/pormake/assembly/tests/test_build_open_ends.py`, `src/pormake/assembly/tests/test_capping.py`, `src/pormake/assembly/tests/test_metal_caps.py` | UiO-66, MOF-5, HKUST-1 and ZIF-8 with defects equal the whole structures within 1e-6 ångström, but for the slots beside a defect. With two kinds of caps, each metal atom has water, 2.0 to 2.2 ångström away, and each other atom has hydrogen |
| Defects and larger cells of finished frameworks | `src/pormake/assembly/tests/test_defects.py`, `src/pormake/packing/tests/test_supercells.py`, `src/pormake/packing/tests/test_packing.py`, `src/pormake/web/tests/test_web_decompositions.py` | UiO-66, MOF-5, HKUST-1 and MIL-53 equal the structures that the builders make without the same blocks, within 1e-6 ångström. In crystals, relaxed structures and packings, no atom of the other blocks has moved, every cut bond has its cap, and the warnings name each cap that is too close to something |
| Copies of a framework | `src/pormake/packing/tests/test_build_packing.py` | Select each copy with `info["packing"]["copy_of_atom"]` and undo its shift. Each must recover every atom of the Cd(CN)₂ crystal at its measured site, even when the cadmium atoms of both copies come first |
| Which linkers chance takes out | `src/pormake/assembly/tests/test_draws.py`, `src/pormake/web/tests/test_web_defects.py`, `src/pormake/web/tests/test_web_missing.py` | As many are missing as reported, the draws of two types are independent, and the page, the command and the Python code leave out the same ones |
| Rods and sheets | `src/pormake/rods_sheets/tests/test_build_periodic.py`, `src/pormake/blocks/tests/test_periodic_block.py` | MOF-74 and the pillared layer, built from units of their own crystals, have the cell, bonds and arrangement of the experiment. MIL-53 has the bonds and the symmetry; one cell length is 3.7 % too long |
| Rods and sheets on several cells of the net | `src/pormake/rods_sheets/tests/test_larger_cells.py`, `src/pormake/nets/tests/test_repeats.py` | Three rods whose crystals have two kinds of places are built with the volume of their crystals within 6 %, and no bond is bent by more than 5 degrees. MIL-53 keeps one cell |
| Bonds between rods, sheets and linkers | `src/pormake/rods_sheets/tests/test_joint_lengths.py` | Lengths of Zn–N, P–C, As–C and S–C bonds are those of crystals. No bond between a bundled block and carbon, nitrogen or oxygen has an unusual length. The ring of MOF-74 is the right way round for 11 rods |
| Rods or sheets next to finite blocks, or rods in several directions | `src/pormake/rods_sheets/tests/test_block_net.py`, `src/pormake/rods_sheets/tests/test_mixed_nets.py`, `src/pormake/decomposer/tests/test_any_directions.py` | Cells of blocks made by hand are those that can be written down. MOF-74 on `etb` has the cell and the bonds of the crystal. Four crystals of CoRE MOF 2019 are built again from their bonds, and two of them follow from blocks and a layer net alone |
| Longer rods, wider sheets, or what is missing there | `src/pormake/rods_sheets/tests/test_periodic_defects.py`, `src/pormake/rods_sheets/tests/test_periodic_metal_caps.py`, `src/pormake/nets/tests/test_repeats.py`, `src/pormake/web/tests/test_web_missing.py` | MOF-74, MIL-53 and pillared layers in larger cells are the same crystals with the same gaps. With a defect, exactly the atoms of the missing blocks are gone, the caps are there, and no other atom has moved |
| What `pormake` exports, a method, an argument or an option of the command | `tests/test_interface.py`; `make data-interface` records what is new | Nothing in the record is gone or different. If the test names a loss, bring it back, and do not edit the record |
| Code that must not alter any result, such as a cleanup or a faster search | `tests/test_results.py` | No recorded result changes, see [below](#when-a-recorded-result-changes) |
| Which folder uses which, or where a file is | `tests/test_folders.py` | Every dependency is listed with its reason, folders use only the modules that others declare, no class replaces a private part of a base class from another folder, no module depends on itself, and no file lies beside the folders |
| A module or function that grows | `tests/test_folders.py`, `make lint` | No module has more than 1,000 lines, and no function more branches than ruff allows (`C901`) |
| Which module inside of a folder uses which, the limits and weights in [numerics.md](numerics.md), or a document that names a file, a test or a heading | `tests/test_handbook.py` | Modules use only their own group and those above it, every constant that is explained has the value given there, and every link, file and test exists |
| Which libraries the package needs | `tests/test_libraries.py` | It imports exactly those that `pyproject.toml` declares |
| A number of ten digits or more in the code | `tests/test_small_integers.py` | It is an `np.int64`, or never comes near an array |
| Which script of the page uses which | `src/pormake/web/tests/test_page_modules.py` | None depends on itself, and the page uses the 3D view through `viewer.js` only |
| What a value can be: a new class in a union, a new word in a `Literal`, a new member of an enumeration | `make types`, `tests/test_choices.py` | Every `match` names the new kind, and nothing tells kinds apart without a `match` |
| Files, clock, network or processes in a calculation | `tests/test_outside_world.py` | Every module that touches them is listed with its reason, and random numbers have a seed |
| An address that scripts for 0.2 use, or what `import pormake` loads | `src/pormake/compat/tests/test_old_addresses.py`, `tests/test_import.py` | Every way to import gives the module itself under its own name, and nothing is loaded before somebody asks for it |
| The decomposer | `src/pormake/decomposer/tests/`; `test_roundtrip.py` there for a change of bonds, cuts or units | Frameworks that PORMAKE builds come apart into the same blocks, numbers and net, whatever their cell, origin and order of atoms, and `verify` puts every atom back |
| Verification of a layer of rods | `src/pormake/decomposer/tests/test_whole_crystal.py`, `src/pormake/decomposer/tests/test_networks.py` | Remove one direction of linkers from MIL-47-V. Check every bond and its image, and compare heavy atoms with the layer within 0.1 Å. Changing the space between layers, the axes and the handedness of the cell must leave the comparison unchanged. Crossed rods with one connection point each give no initial direction. |
| Verification of a layer of finite blocks | `src/pormake/decomposer/tests/test_networks.py` | Build hcb with N19 and E3 and sql with N17 and E6. Discard the original bonds. Change the order, origin, cell and images. In cells doubled along one axis or on the diagonal, reorder the atoms so that copies of a stepped linker can have their ends numbered in opposite directions. On the extracted net the blocks may shift and turn to fit the joints while the in-plane cell stays fixed. Compare every heavy atom with the input to within 0.1 Å. |
| Uncertain metal–carbon contacts | `src/pormake/decomposer/tests/test_bonding.py` | Move a metal off center over a short C–C bond. When only the nearer carbon is retained, check the warning for the other one in different images. Check saturated carbon, a screened diagonal and a typed bond list separately. The independent distance check still flags a missing short bond. |
| Linkers with several connections at each end | `src/pormake/rods_sheets/tests/test_pairings.py` | Alternate points from the two ends. Both orders must survive. Check two orientations on opposite sides of the distance tolerance when the fitting port belongs to the next period. |
| The decomposer, with real crystals | `src/pormake/decomposer/tests/test_crystals_nets.py`, `test_crystals_units.py` and `test_crystals_rebuilt.py`, which can run side by side | 35 crystals have the nets, units and connections of the publications in `tests/data/crystals/answers.json`. What is not solved is marked as an expected failure with the reason. Never change an answer to agree with the code |
| Crystals whose metal atoms are joined through single atoms in every direction | `src/pormake/decomposer/tests/test_joined_metals.py`, `src/pormake/decomposer/tests/test_cutting.py` | Zinc blende is `dia`, with a proof, and an aluminophosphate has the net of its zeolite, `gis`. The oxalate of a gallium phosphate can be exchanged for a ligand of about the same size |
| New blocks in a crystal | `src/pormake/decomposer/tests/test_whole_crystal.py` | Without an exchange, all 35 crystals come out atom for atom. Move the representative rod of MIL-47-V by a quarter or half of its period. Its first atom must stay in the image assigned by the crystal, and each bond must still reach the nearest image of its other end. With each block exchanged for its own, 33 of them do so up to the difference between the copies of a unit. With the linker of another crystal that has the same cluster and net, the cell is that of the other one: UiO-66, UiO-67 and MOF-801 agree within 0.02 Å. Errors of 1e-13 ångström, as two computers have them, lead to the same atoms |
| Which arrangement of a disordered crystal is taken | `src/pormake/decomposer/tests/test_disorder.py`, `src/pormake/decomposer/tests/test_common_symmetry.py` | spglib, which does not know the search, finds the largest subgroup that the disorder allows, I23 for ZIF-8 with all hydrogen atoms; another order, origin or cell gives the same crystal. Compare the numbers of atoms, the warnings and the space groups of all 35 crystals before and after a change |
| Names of nets | `src/pormake/database/tests/test_net_identity.py` | A name is given only with a proof |
| A building block | `src/pormake/blocks/tests/test_block_data.py`, `src/pormake/assembly/tests/test_build_hkust1.py`, `src/pormake/assembly/tests/test_build_uio66.py` | Bond lengths and connection points are possible, and the cells of known materials are within 1 % of the experiment |
| A bundled rod or sheet | `tests/test_periodic_bundle.py`, `src/pormake/blocks/tests/test_periodic_index.py` | No atom lies where none can be and no hydrogen on carbon is missing, and the index says the same as the files: composition, crystal, and which of two blocks lacks hydrogen |
| Lowering the symmetry | `src/pormake/nets/tests/test_subgroups.py` | The subgroups equal those in International Tables A1 |
| The names of space groups | `src/pormake/nets/tests/test_group_names.py` | The 230 groups have 230 different descriptions, and each gets its number from the table and from spglib in skewed, repeated and left-handed cells with any origin |
| Bonds or CIF files | `src/pormake/platform/tests/test_cif.py`, `src/pormake/assembly/tests/test_framework.py`, `tests/test_cif_roundtrip.py` | Another program reads back the same atoms and cell |
| The command or web page | `src/pormake/cli/tests/test_cli.py`, `src/pormake/web/tests/test_web.py`, `src/pormake/web/tests/test_web_build.py`, `src/pormake/web/tests/test_web_code.py`, `src/pormake/web/tests/test_web_page.py`, `src/pormake/web/tests/test_web_render.py`, and a look at the page in a browser | The Python code shown by the page gives the same framework, also with rods on strands, with rods that cross, and with ordinary blocks between rods. `src/pormake/web/tests/test_web_covers_python.py` names the control for every option of Python, or the reason why there is none |
| The commands, the workflows or a document that names a command | `tests/test_commands.py` | Every command is a target that `make help` lists, and the workflows and documents name only targets that exist |
| Packaging or the lazy import | `make build`, then `make check-wheel`, which uses the wheel in a clean environment | The script prints the number of nets and blocks and the 624 atoms of HKUST-1 |
| Only documentation | The code blocks, by running them | The printed text is the real output |

## Check a build by hand

These cells are quick to compare when you work on the builder or on blocks. All use
blocks of the database, so the difference to the crystal shows how good the blocks are:

| Material | Net, nodes, linker | Cell length built | Cell length in the crystal |
| --- | --- | --- | --- |
| HKUST-1 | `tbo`, `N10` and `N409` | 26.37 | 26.34 (Chui et al., *Science* 1999, 283, 1148) |
| MOF-5 | `pcu`, `N16`, `E14` | 25.93 | 25.82 (COD 1516287) |
| UiO-66 | `fcu`, `N419`, `E14` | 20.72 | 20.75 (COD 4512072) |
| UiO-67 | `fcu`, `N419`, `E34` | 26.90 | 26.88 (COD 4512073) |
| ZIF-8 | `sod`, `N_tetrahedral_Zn`, `E_2-methylimidazolate` | 16.97 | 17.01 (Wong-Ng et al., *Powder Diffr.* 2011, 26, 234) |
| ZIF-7 | `sod`, `N_tetrahedral_Zn`, `E_benzimidazolate` | *a* 22.86, *c* 15.70 | 22.99, 15.76 (COD 4121899) |
| Co(nIm)₂ | `rho`, `N_tetrahedral_Co`, `E_2-nitroimidazolate` | 29.18 | 29.03 (COD 7108644) |
| Faujasite, SiO₂ | `fau`, `N_tetrahedral_Si`, `E_oxide` | 24.34 | 24.26 (COD 7224240) |
| LTA, SiO₂ | `lta`, the same blocks | 11.92 | 11.86 (COD 4003210) |
| Quartz | `qtz`, the same blocks | *a* 4.96, *c* 5.38 | 4.91, 5.41 (COD 9013321) |

COD is the [Crystallography Open Database](https://www.crystallography.net/cod/). HKUST-1
has 624 atoms per cell. MOF-5 has 424 atoms and no twist:

```python
import pormake as pm

pm.log.disable_print()
database = pm.Database()
builder = pm.Builder()

framework = builder.build_by_type(
    topology=database.get_topo("pcu"),
    node_bbs={0: database.get_bb("N16")},
    edge_bbs={(0, 0): database.get_bb("E14")},
)
print(len(framework.atoms), framework.atoms.get_chemical_formula())
print(framework.atoms.cell.cellpar().round(2))
print(f"{framework.info['max_rmsd']:.3f} {abs(framework.info['max_twist']):.1f}")
```

```text
424 C192H96O104Zn32
[25.93 25.93 25.93 90.   90.   90.  ]
0.000 0.0
```

Then compare with `optimize_orientation=False`, which skips the repeated search, the
choice of the twist and the settling. The number of atoms and bonds must be equal, and `max_rmsd` must not be better
there by more than 0.01.

For any other pair of blocks, look at `info["max_joint_length"]` first. Bonds between
blocks are about 1.5 ångström long, or about 2.1 between a metal atom and a nitrogen atom.
Much longer ones mean that the blocks do not suit the net, even if `max_rmsd` is small.

Lengths of bonds between a bundled rod or sheet and a linker that it does not have in its
crystal, next to those that are measured (most are checked by
`src/pormake/rods_sheets/tests/test_joint_lengths.py`):

| Bond | Blocks | PORMAKE (Å) | Measured (Å) |
| --- | --- | --- | --- |
| Zn–N | `Zn2-bdc2` with `E_pyrazine`, `E_bipyridine` | 2.08 | 2.08 in Zn2(bdc)2(dabco) |
| P–C | All 109 blocks with such ends | 1.80 (1.75 to 1.92) | 1.80 |
| As–C | `R423` with `E44` | 1.89 | 1.90 |
| S–C | All 43 blocks with such ends | 1.77 (1.74 to 1.87) | 1.77 |
| C–C | All 1,509 blocks with such ends | 1.50 (1.45 to 1.55) | 1.49 in CPO-27-Mg |
| C–C, C–O | `R50` (Mg) with `dobdc-ring` | 1.53, 1.34 | 1.49, 1.34 in CPO-27-Mg |

The crystals are in `tests/data/crystals`. The other values are the usual lengths for sp2 carbon.

## How many crystals come out right

`pormake.decompose`, `verify` and the builder were measured with crystals that were chosen at
random: twice 300 from the CoRE MOF 2019 set (without solvent) and twice 100 from the CURATED
COFs. Nobody had looked at them during the development. "Within 0.5 Å" means that no atom but hydrogen is
farther from its place, which is stricter than a mean value. The cells are laid on each other
before, by stretching one of them. How many of these structures also have their cell within 2 % is in brackets.

The first two rows say that the crystal was taken apart in the right way: put back where they
were, the blocks give every atom and every bond exactly once, and every edge of the net is a
bond between two blocks. Only the other rows say how well PORMAKE builds the crystal itself.

| | 300 MOFs, first | 300 MOFs, second | 100 COFs, first | 100 COFs, second |
| --- | --- | --- | --- | --- |
| Taken apart | 258 | 273 | 97 | 96 |
| Blocks and net proven right | 257 | 273 | 97 | 96 |
| Built on the net of the crystal, within 0.5 Å | 136 (127) | 147 (142) | 29 (29) | 32 (31) |
| The same, if linkers may be turned about their axis | 160 (151) | 178 (171) | 65 (65) | 70 (69) |
| Built on the ideal net, without settling, within 0.5 Å | 31 (14) | 35 (21) | 17 (16) | 20 (18) |
| Built on the ideal net, with settling, within 0.5 Å | 74 (68) | 73 (66) | 45 (39) | 48 (46) |
| At least one of these three builds within 0.5 Å | 176 (165) | 185 (174) | 49 (47) | 56 (55) |

All were measured on 2026-12-26 with the same version. It had no ideal net for a crystal whose
net has no known name, or in which several linkers join the same two nodes. Of the 76 that were refused, 49 are
disordered in a way that the file does not resolve, 19 are oxides whose metal atoms are joined
in all directions without a linker, 5 consist of molecules, and 3 have no branch point. In one
of the others, bonds are missing or counted twice, and `verify` says so.

The first sample was drawn on 2026-12-24 and measured several times since, and twice a
result in it led to a correction. That is what the second one is for. It was drawn on
2026-12-26 from the crystals that no sample had before, and nothing was changed because of it.
Its shares are about the same or higher, so the rules are not fitted to the first sample.

The names of these crystals are in [`tests/data/samples`](../../tests/data/samples/README.md), with
all that is known about their part in the development. Do not use them to improve the rules. A
new measurement after such a change needs a new sample.

### Rods and sheets in all directions

The 805 crystals of CoRE MOF 2019 that `decompose` takes apart into rods or sheets next to
finite units, or into rods in different directions, were divided by the hash of their file names.
One half served the development, and the other the test.

| | 395 for the development | 410 for the test |
| --- | --- | --- |
| Built, with exactly the bonds of the crystal | 393 | 407 |
| Cell within 2 % / 5 % | 359 / 387 | 361 / 398 |
| Atoms within 0.5 Å | 380 | 378 |
| The same, if linkers may be turned about their axis | 387 | 390 |
| Built from the bonds alone: cell within 2 % / 5 % | 356 / 384 | 357 / 393 |
| Built from the bonds alone: atoms within 0.5 Å | 377 | 370 |

The first rows are for `Decomposition.build`, which starts from the crystal. The last two take nothing
from it but the shapes of the blocks and what is joined to what. "Cell" means the worst of the
six lengths and angles. The three that were not built are refused: two would need bonds that
are bent by more than 30 degrees, and one repeats in two directions only. In the first
measurement a fourth one failed, because two rods that wind around each other had the same middle. This
was corrected, and it is counted here.

These shares are for crystals that were taken apart. The 942 of 11,660 that `decompose` refused at that
time are not among them.

### Which crystals cannot be built

On 2026-12-27, 2,500 crystals of CoRE MOF 2019 were taken apart and built again with
`Decomposition.build`. They were chosen at random from those that are in no sample and have no other
measurement of their compound there. They served the development, so they say what is possible and not how
well the rules hold for others.

| | Before | After |
| --- | --- | --- |
| Built | 2,428 | 2,499 |
| Refused: metal atoms joined through single atoms in every direction | 61 | 0 |
| Refused: nothing but molecules, or pieces that disorder left over | 11 | 1 |

The last one consists of molecules. Of the 2,499, 154 need `ambiguous="accept"`, because the file does
not say which positions belong together. In 215, atoms overlap that already do so in the file. The table
above was measured before this change, and its samples have not been measured again.

## Independent checks on crystal structures

For [limits 1 and 2](stable.md#the-limits), the checker reads the CIF separately
and compares composition, bonds and connectivity with PORMAKE's answers.
These are some cases where a short distance can be misleading.

A line beginning with `data_` inside a semicolon-delimited CIF text field
stays part of that field. The reader checks the number of values in
every loop before extracting coordinates. An incomplete row or an
unterminated text field stops the comparison.

A short metal–carbon distance can be a diagonal through a donor. Require
an obtuse metal–donor–carbon angle and four nonmetal neighbors of carbon,
or a closed metal–O–C–C–O ring with that angle at both oxygens and a
second carbon neighbor on each carbon. Every bond in these paths must
be short by the independent distance check and present in the correct
cell image. Only then can the diagonal itself be absent. The separate
test for two shared donors still applies.

A third possibility is a carboxylate bridge between distinct metal
images. The carbon has exactly three bonds with pairwise obtuse angles.
It lies within 0.08 Å of the plane of its neighbors, one carbon at
least 1.35 Å away and two oxygens at 1.15–1.32 Å. Each oxygen binds only
that carbon and one metal. Both metal–O bonds must be short and at
least 0.60 times the radius sum. Require the obtuse metal–O–C angle
on the side of the missing diagonal. The [MOF-801 model](https://www.crystallography.net/cod/4121459.cif)
provides the bridge for a test that moves one metal closer to carbon.

The [deposited structure of FJ-19](https://doi.org/10.1021/ja906735v.s002)
lists a fifth Ge–O contact of 2.320(10) Å. A contact of up to 2.34 Å
(two standard uncertainties above that distance) can close a Ge–C–C–C–O
ring if the four other bonds at Ge lead to one carbon and three oxygens.
Require an O–Ge–O angle of at least 171.8° with one of those oxygens,
two standard uncertainties below the reported 172.6(4)°.
All four bonds and the rest of the ring must be short and present in
the right images. Neither the input nor the output check requires this
long contact or assigns it a bond order.

Each connected group of omitted sites needs evidence in the input. For
oxygen, four nonmetal neighbors within 0.30 Å beyond the sum of the
covalent radii indicate competing sites. Metal ions do not count.
The oxygen and at least two of its neighbors must remain. This can
explain a neighboring oxygen when neither site has two short O–H
bonds. To account for a missing hydrogen, require a retained H and
competing nonmetal neighbors other than H and O, one retained and
one omitted. Crowding at oxygen cannot explain a missing carbon.

A short O–O contact alone can be a real bond. If each oxygen also has
two distinct hydrogens, the two waters cannot both be present. Require
one whole water to stay and the other to be omitted with both of its
hydrogens. This test uses the same 0.12 Å margin as the check for
nonmetal bonds. Only the sites explained by these oxygen checks are
accounted for. Any remaining omissions, including metals coordinated
to the water, need independent evidence in each connected group.

## Check the ranking of nets

Take a crystal of `tests/data/crystals` apart and rank the nets for its blocks. Its own net should be
near the top. This needs the nets of RCSR and takes 10 seconds to 5 minutes for each:

```python
import pormake as pm

parts = pm.decompose("tests/data/crystals/HKUST-1.cif", ambiguous="accept")
nodes = [unit.block for unit in parts.nodes]
linkers = [unit.block for unit in parts.linkers]  # none or one, or there is nothing to rank
names = [fit.name for fit in pm.rank_nets(nodes, *linkers)]
print(parts.net.name, names.index(parts.net.name) + 1)
```

| Place of the own net | Crystals |
| --- | --- |
| 1 | Cd-CN2, COF-300, COF-320, DUT-148, DUT-64, HKUST-1, MIL-88B-4CH3, MOF-177-NH2, MOF-5, MOF-801, PCN-223, PCN-225, qtz-Zn-mIm2, SCU-100, soc-MOF-Fe, UiO-66, UiO-67, ZIF-8, Zn-bdc-dmf |
| 2 | DMA-Zn-formate, after `acs`; MOF-808, after `spn-z` |
| 3 | NU-1000, after `scu`, which is the net of NU-901 from the same blocks, and `sqc` |

MIL-100 is too large to try. Leave out crystals that need several linkers or mixed nodes.

For periodic blocks use the `nets` and `linkers` columns of the [index](data-sources.md#what-can-be-built).
Rank each block with each of its linkers and look for each of its nets in the answer.
The two columns list observations separately. A particular pair may need another linker
or may come from two different crystals. The `combinations` column tells which builds
left no doubts. It is never an input to the ranking.

On 2026-12-27 the index had 626 rods and sheets with both columns filled. Shuffle their names
in index order with `random.Random(2718).shuffle` and take the first half. For these 313 blocks,
356 searches with the default limits gave 361 comparisons, since a block can have several nets.
The first three include the first.

| Indexed net and linker | Compared | First | First three | Missing |
| --- | ---: | ---: | ---: | ---: |
| Rods | 318 | 274 | 286 | 32 |
| Sheets | 43 | 35 | 35 | 8 |
| All | 361 | 309 | 321 | 40 |
| Of these, pairs that built without doubts in the index | 234 | 231 | 233 | 1 |

Of the 40 missing, 24 were refused for gaps or bends and two for lack of matching partners.
For instance, the best bend on `hxl` for `R1483` with `E151` was 51 degrees. Seven rods had
too few points for the linker. In GEVXAI, `R516` has six points per period. Joining four
neighbors on `sql` with `dobdc-ring` alone takes at least eight. The index also lists `E180`.
Two more rods could not point at all neighbors in the drawing. The build limit left out five
nets, including `cem` for `R843` with `E34`, the only miss among the pairs without doubts.
The index does not tell whether guests or other nets explain a difference.

With four searches at a time on a shared computer, the median was 12 seconds for rods and
0.4 seconds for sheets. The slowest rod took 187 seconds. Tried one at a time with RCSR in
the cache, Zn-MOF-74 with its ring took 3.1 seconds, Al-MIL-53 with `E14` took 2.2 seconds
and `Zn2-bdc2` with `dabco` took 0.015 seconds.

## Check all nets of RCSR

No test loads all nets of RCSR, because the data is not part of the repository. Do
it by hand after a change of the reader or of `src/pormake/nets/connectivity.py` and the
modules that it uses. It downloads 5 MB on first use and takes about a minute:

```python
import pormake as pm

pm.log.disable_print()
database = pm.Database()
refused = {}
for name in database.rcsr_topology_list:
    if name in database.topology_list:
        continue
    try:
        database.get_topology(name)
    except ValueError as error:
        refused[name] = str(error)
for name, reason in refused.items():
    print(name, "|", reason)
print(len(refused), "refused")
```

With the data of 2026-12-24, exactly the 26 nets listed in
[purpose.md](purpose.md#known-limits) are refused: 14 that contradict themselves, and
12 whose message asks for `copies`. A new name in the list is either a new misprint in
RCSR or a mistake in your change.

> **Note**
>
> A net that loads has the published numbers, but this does not prove its geometry. See
> [what the check does not show](architecture.md#what-the-check-of-a-net-does-not-show).

## When a recorded result changes

`tests/data/results.json` describes about 200 results by a few numbers each: MOFs, COFs and
layers from bundled blocks, crystals that were taken apart and built again, supercells,
interpenetrated nets, gaps, and rankings of nets. It is output of this code, so it cannot say that a
result is right. It says that a change of the code altered one. No crystal shows that an atom has
moved by a tenth of an ångström. Some errors that were put into the code on purpose moved atoms like
this, and no other test noticed them.

If `tests/test_results.py` fails, find out which of these it is:

- **You did not want to change results.** The change has an error. Correct it, and leave the record.
- **You wanted to.** Show with a crystal or a published number that the new result is better, in a
  test of its own. Then run `make data-results`, which prints what changed in which entry. Look at every entry
  that you did not expect. Commit the record together with the code, and name the change in
  `CHANGELOG.md`.

Never write the record again just to make the test pass. A new kind of structure gets a new case
in `tests/results.py`.

## Reference data

| File | Content | Origin |
| --- | --- | --- |
| `tests/data/td10.txt` | TD10 of every bundled net | Published by RCSR; the exceptions are named in the file |
| `src/pormake/nets/tests/data/slots.json` | Slots of 14 nets | Written by PORMAKE 0.2.3, which users' scripts are based on |
| `src/pormake/nets/tests/data/slot_hashes.txt` | A hash of the slots of every bundled net | Written by PORMAKE while the order still came from pymatgen |
| `tests/data/rcsr/` | Records that are hard to read | Copied from RCSR |
| `tests/data/results.json` | A few numbers of about 200 results | Written by this code, see [above](#when-a-recorded-result-changes); it is no reference |
| Coordinates in `src/pormake/assembly/tests/test_build_mof5.py` and `src/pormake/rods_sheets/tests/test_build_periodic.py` | Crystal structures | Published crystals, cited in the files |

> **Caution**
>
> If a test fails against the other files, do not write the new output into them. This
> data is the reason why the test means something. Change it only when the source
> itself was wrong, and say so in the commit message.

## How to write a test here

- Put the test into the folder of what it tests. What belongs to no folder is tested in
  `tests/`, and what tests of several folders share is there as well.
- Test through the public interface and check a result that a user can see.
- For a bug, write the failing test first. It must fail for the reason you expect.
- Mark a test that needs internet with `@pytest.mark.network`.
- Compare the positions of two builds within 1e-6 ångström and not to the last bit. The
  oldest NumPy that is supported does not round the same way every time.
- If several tests need one result that takes minutes, mark them with
  `@pytest.mark.xdist_group("name")`. They then run in one process, which computes it once.
- Shared fixtures, such as `database`, `builder` and `locator`, are in
  `conftest.py`. Do not change the objects they return.

## Check the 3D view

`src/pormake/web/tests/render_checks.js` compares pictures with what physics says: a white
object in even white light must disappear, a ball of glass must bend light as Snell and
Fresnel say, shadows fall away from the lamp, and the picture in motion must have the same
light and outline as the path-traced one. `src/pormake/web/tests/test_web_render.py` runs it in
Chrome with the software renderer, as on GitHub. It also runs `drawn_checks.js`, which goes
through the page with a view that draws: clicks in the picture and the choices of colors, and
`view_checks.js`, which uses the view as [another page](architecture.md#the-3d-view-for-other-pages)
does: parts that move, pictures without a view, and whether anything is left when views are
destroyed. The other tests of the page draw nothing, because that would take minutes. Look at the page as
well: numbers find lost light, but not an ugly picture. On a Mac, Chrome draws with the
graphics processor when it gets `--use-angle=metal`.

The same checks run in another browser if `PORMAKE_TEST_BROWSER` names its program: Firefox, or
the `pw_run.sh` of the WebKit that Playwright downloads. WebKit is the engine of Safari, and
no test needs Playwright itself. Do this after a change of the view or of the script of the
page. Both browsers draw with the graphics processor, so all checks take less than two
minutes in each.

If a browser asks for nothing at all, no check has begun. The network service of Chrome
sometimes crashes like that at the start on Windows. `browser.py` then opens the browser
once more, and the tests end with a warning. A browser that stops later is not opened again.

```bash
make browsers   # downloads both and says where it puts them
make test-page BROWSER=~/Library/Caches/ms-playwright/webkit-2405/pw_run.sh
```

What was seen in which browser, on 2026-12-26 on an Apple M4 with macOS 26.5.1:

| Browser | Checks | By eye |
| --- | --- | --- |
| Chrome 159.0.8154.113 | all, with the software renderer and with the graphics processor | all of the page |
| WebKit 27.2, build 2405 of Playwright | all | the same, no difference in the pictures |
| Firefox 162.0, build 1586 of Playwright | all | the same, no difference in the pictures |

"All of the page" is: nets, blocks, structures with up to 4992 atoms, rods, sheets and layers,
turning, zooming, picking, measuring, every style, material, light and quality, pores and
the flight, all files that can be saved, light and dark, and a window 390 pixels wide.

## What the tests do not show

- **Whether a framework is chemically sensible** beyond the materials that are compared with
  crystals: MOF-5, HKUST-1, UiO-66, UiO-67, MOF-74, MIL-53, a pillared layer, several ZIFs
  and forms of silica. For the two UiO materials only the cell is compared, for HKUST-1 the
  cell, the composition and the space group.
- **All combinations of nets and blocks.** The tests load all 2404 bundled nets.
  [Before a release](stable.md), we try to build with every bundled net and block.
- **Slot numbers of nets that only RCSR has.** Those of the bundled nets are pinned.
- **That the best arrangement of the nodes is found.** The tests compare the search with
  trying all combinations on small nets. The estimates behind it are only shown to
  help, not to be right in every net.
- **That settled blocks have the shape of the crystal.** Some nets have several shapes
  without strain. In a survey of 114 random builds, most of which are no real materials, the
  strain fell in all that changed but HKUST-1, and no overlap grew; the only comparison with
  measurements are the crystals of the tests.
- **That every structure gets the cell it needs.** Whether a larger one is tried is an
  estimate. It is taken only if the finished structure is clearly better, which is tested.
- **That `Builder.build` leaves the blocks it is given unchanged.** It does, but
  only the topology is checked by a test.
- **The look of the web page.** `src/pormake/web/tests/test_web_page.py` runs its script in
  Chrome or Chromium and checks that answers reach the right place, and the checks of the
  3D view know nothing of beauty. Without one of these browsers, these tests are skipped.
- **The 3D view in Safari itself and on other graphics processors.** GitHub runs the checks
  in Chrome only. [Firefox and WebKit](#check-the-3d-view) were tried by hand on an Apple M4,
  but not Safari, whose own parts Playwright does not have: two fingers on a trackpad
  are tested with events that the test makes, and iPhones and iPads were not tried.
  How many pixels the view draws in motion is tested with a clock that the test sets, not on slow
  computers.
- **Speed.** The tests do not time builds. Before a release,
  [limit 8](stable.md#the-limits) compares CPU time and peak memory for
  the ten materials above with a record on the same processor. It also checks
  the slowest median build against an absolute time limit.
- **Windows.** Browsers there translate the shaders for Direct3D 11, which can take much
  longer to compile them, and ends work that takes longer than 2 seconds. The code avoids
  what is known to be a problem, but nobody has tried it.
