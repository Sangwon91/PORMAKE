# Examples

The [README](../README.md) builds the first structure. This page continues from there. To find
the function for a task, look at [what PORMAKE can do, and why](features.md).

- [Numbers of a build](#numbers-of-a-build)
- [Command line and web page](#command-line-and-web-page)
- [If the installation makes trouble](#if-the-installation-makes-trouble)
- [Examples in Python](#examples-in-python)
  - [1. Construction of HKUST-1](#1-construction-of-hkust-1)
  - [2. Inserting edge building block to HKUST-1](#2-inserting-edge-building-block-to-hkust-1)
  - [3. Construction of *Chimera* MOF](#3-construction-of-chimera-mof)
  - [4. Calculation of RMSD between node and building block](#4-calculation-of-rmsd-between-node-and-building-block)
  - [5. Simple example of MOF construction using low-symmetry building blocks](#5-simple-example-of-mof-construction-using-low-symmetry-building-blocks)
  - [6. Custom building block](#6-custom-building-block)
  - [7. Any net of RCSR by name](#7-any-net-of-rcsr-by-name)
  - [8. Layers](#8-layers)
  - [9. Orientation of linkers and nodes: MOF-5](#9-orientation-of-linkers-and-nodes-mof-5)
  - [10. More freedom by lowering the symmetry](#10-more-freedom-by-lowering-the-symmetry)
  - [11. Rods and sheets](#11-rods-and-sheets)
  - [12. Missing linkers and clusters](#12-missing-linkers-and-clusters)
  - [13. Bent linkers: ZIF-8](#13-bent-linkers-zif-8)
  - [14. Taking a crystal apart](#14-taking-a-crystal-apart)
  - [15. Partial charges](#15-partial-charges)
  - [16. Blocks with exact symmetry](#16-blocks-with-exact-symmetry)

## Numbers of a build

`info` shows how well the blocks fit:

| Entry | Meaning |
| --- | --- |
| `max_rmsd` | Largest deviation of a node from the ideal shape of its slot in the net (Å) |
| `max_joint_length` | Longest bond between two blocks (Å). Far more than about 1.6 for a C–C bond means that the blocks do not suit the net. Rods and sheets have it, too, and a warning names unusual bonds. A good filter when you build many structures |
| `min_contact` | Smallest distance between atoms of different blocks or caps divided by the sum of their van der Waals radii, up to 1. Pairs one or two bonds apart do not count. Below about 0.75 the atoms overlap |
| `max_twist` | How far, at most, the angle between two neighboring flat groups is from the angle they prefer (degrees) |
| `strain` | Average distortion of bonds between blocks (`strain_before` is the value before settling). A bend of 15 degrees or a gap of 0.1 Å counts as 1. Above 4, the blocks do not suit the net |
| `settled` | Whether the blocks moved off the slots of the net to fit better. See [example 13](#13-bent-linkers-zif-8) |
| `supercell` | How often the cell of the net is repeated along a, b, and c, `(1, 1, 1)` unless the blocks arrange better in a supercell. See [example 9](#9-orientation-of-linkers-and-nodes-mof-5) |
| `before_settling` | The scaled `topology` and the `located_bbs` before the blocks moved, in the same frame as the result |
| `loose_cell` | `"volume"` or `"shape"` if the blocks do not determine this property of the cell, otherwise `None`. The real material may then have a different cell |
| `mirrored` | Nodes that hold the mirror image of a chiral block. `mirror=False` in `build` prevents this. Blocks with a slight twist, whose atoms are within 1 Å of those of their mirror image, are not listed, but `mirror=False` keeps their handedness as well |

`pm.find_doubts(framework)` says in words what is suspicious in a structure, for example which two atoms overlap. An empty list means that nothing was found.

`framework.atom_slots` gives the slot of each atom of `framework.atoms`, and so the block in `info["located_bbs"]` that it belongs to.

PORMAKE prints build progress to the screen. After `pm.log.disable_print()`, only warnings and errors appear, and `pm.log.start_file_log("build.log")` writes the log to a file.

## Command line and web page

The `pormake` command does the same without Python. If you do not know the net yet, `pormake nets N10 N409` ranks the nets by how well they suit these blocks. This takes a few minutes. `--linker E14` puts a linker between them. `pormake nets 3 4` finds all nets for blocks with 3 and 4 connection points at once. It counts them and lists the first 30, and `--show 300` lists more. Then look at a net and at the building blocks that fit it:

```bash
pormake topology tbo
```

The end of the output names the best blocks for each node type:

```text
...
Best fitting building blocks (RMSD, good below 0.3)
-------------------------------------------------------------------------------
Node type: 0, CN: 3, 83 building blocks
  N639                     0.000
  N682                     0.000
  N495                     0.000
  N440                     0.000
  N_hexaoxidotriphenylene  0.000
Node type: 1, CN: 4, 187 building blocks
  N710  0.017
  N259  0.018
  N376  0.019
  N90   0.022
  N665  0.023
Edge types: any of 241 linkers, or none
```

Then build. `-n` gives the block of a node type, `-e` the linker of an edge type, and `-s` repeats the cell of the net:

```bash
pormake build tbo -n 0=N10 -n 1=N409 -o HKUST-1.cif
pormake build pcu -n 0=N16 -e 0-0=E14 -o MOF-5.cif
```

If the blocks arrange better in a supercell of the net, as in MOF-5, PORMAKE builds that and says so. `--max-enlarged-atoms 0` keeps the original cell. `--no-settle` keeps all linkers on the straight lines of the net, see [example 13](#13-bent-linkers-zif-8). `--symmetrize` makes all blocks exactly symmetric, see [example 16](#16-blocks-with-exact-symmetry).

[Rods and sheets](#11-rods-and-sheets) work in the same way. Give one rod or sheet and its linker to find a net. The last line of the output gives the command to build the first result.

```bash
pormake nets Zn-MOF-74 --linker dobdc-ring
pormake build hcb -n 0=Zn-MOF-74 -e 0-0=dobdc-ring -o MOF-74.cif
pormake nets Zn2-bdc2 --linker dabco
pormake build stack -n 0=Zn2-bdc2 -e 0-0=dabco -o pillared.cif
```

If you know the net instead, `pormake topology hcb` lists rods that fit and `pormake topology stack` lists sheets.

Real crystals have defects. `--remove-linkers` leaves out some linkers at random, `--remove-nodes` some clusters, rods or sheets, and `--remove` single linkers or nodes by the number of their slot. Hydrogen, or what you give with `--cap`, closes the ends that this leaves; `--metal-cap C_water` puts water on metal atoms instead. The same `--seed` always leaves out the same ones. A percentage given for several edge types is rounded across all of them together. In Python, `pm.draw_linkers` and `pm.draw_nodes` choose the same ones:

```bash
pormake build pcu -n 0=N16 -e 0-0=E14 -s 2 --remove-linkers 0-0=10% --seed 1 -o defects.cif
```

Layers need not lie right above each other, and large pores can hold interpenetrating nets. If you ask for more nets than fit, the message names the largest number that fits. In Python, `pm.stack_layers` and `pm.interpenetrate` do the same with a finished framework:

```bash
pormake build hcb -n 0=N10 -e 0-0=E14 --stacking staggered -o layers.cif
pormake build pcu -n 0=N16 -e 0-0=E14 -s 2 --interpenetrate 2 -o two-nets.cif
```

Rods and sheets often fit together in several ways. The command writes the best one and says how many it found; `--arrangement 2` writes the second one, and `--mirror forbid` keeps every rod as it is instead of using mirror images.

`pormake web` opens a page in your browser where you choose a net and blocks, see the structure, and download the CIF file. It also shows the Python code for your selection. You can add your own building blocks, rods and sheets as `.xyz` files. **Find nets for your blocks** ranks the nets as `pormake nets` does, including for `.xyz` files that you add there. **Single atom of any element** puts one atom on a node, in each coordination that has the right number of neighbors, best fit first. If rods or sheets fit together in several ways, the page lists all that were found, and you can look at each and download it.

On a layer or a chain, ordinary blocks can go next to rods or sheets, for a whole type of nodes or for single slots. On a net such as `etb`, a rod takes a strand of nodes and edges. If there are several strands, choose one under **Rods take**. If the page offers no rod, as on `pcu`, **Lower the symmetry** can separate the edge types that a rod needs.

Click a node or an edge in the 3D view to give it a block of its own, to turn its block, or to take it out. **Take out linkers or clusters** does this at random for a number or a share of the linkers or nodes. You can also open a net of your own from a `.cgd` file, and the page says which known net it is. You can lower the symmetry, stack different sheets, use the mirror image of a block, and change the options of the builder. The nets and blocks can be downloaded as files too.

**Stack the layers** and **Interpenetrating nets** change how a structure is packed, before or after you build it. The 3D view then gives each layer or net a color of its own, and **How many nets fit?** finds the maximum number of interpenetrating nets, and whether they fit only when every second net is inverted.

**Many structures** builds every combination of the blocks that you tick. A table shows the numbers of each structure and why one failed. You can sort and filter it, look at each structure, and download the table (CSV) and the CIF files (ZIP).

**Crystal to blocks** takes the CIF file of a known structure apart, see [this example](#14-taking-a-crystal-apart). It shows the net, the building blocks and what is in the pores, and then rebuilds the crystal to verify the result. You can replace a block and build, let **Find the best** rank candidate replacement blocks for a unit, repeat the cell and remove blocks under **Larger cell and defects**, or continue with the net and blocks under **One structure**. With **Cut by hand** you click the bonds between the units yourself.

**Save work** writes all your choices and files to one file, which **Open work** reads again.

The 3D view can measure distances, show the pores, and save pictures, films and models for Blender. Other web pages can use it for scenes of their own, see [the Handbook](handbook/architecture.md#the-3d-view-for-other-pages).

The page runs on your own computer and works without internet for the nets that come with the package.

```bash
pormake web
```

<img src="assets/web-page.png" width=700 alt="The page with HKUST-1 in the 3D view">

These two pictures were saved from the 3D view: HKUST-1 with its pore surface and the largest included sphere, and Zn-MOF-74 as space-filling atoms.

<img src="assets/web-pores.webp" width=345 alt="HKUST-1 with its pore surface and largest free sphere"> <img src="assets/web-MOF-74.webp" width=345 alt="Zn-MOF-74, space filling, seen along its channels">

The page has no login. Do not make it reachable from other computers unless you trust everyone there. A build that needs more than 2 GB of memory or five minutes is stopped. Options change these limits, and let you use your own directories of nets (`.cgd`) and building blocks (`.xyz`) instead of the bundled ones:

```bash
pormake web --nets my-nets --building-blocks my-blocks --max-atoms 60000 --max-memory 4 --max-seconds 900
```

With `--offline`, the page never downloads nets from RCSR.

## If the installation makes trouble

If another package in your environment needs an older NumPy, name the version in the same command. PORMAKE works with NumPy 1.26 and newer.

```bash
uv add "numpy<2" pormake  # Or: pip install "numpy<2" pormake
```

On Linux and Windows, NumPy spreads even small matrices over all processor cores, which slows a build down when other programs run as well. On a busy computer with ten cores, builds were 2.5 to 4 times faster with one thread, and the structures were the same.

```bash
export OPENBLAS_NUM_THREADS=1  # Before Python starts.
```

## Examples in Python

The examples build on each other. Run them in order in one Python session.

### 1. Construction of HKUST-1

Import `pormake`.

```python
import pormake as pm
```

Load the `tbo` topology from the default database.

```python
database = pm.Database()
tbo = database.get_topo("tbo")
```

You can inspect the topology information using the `.describe()` method.

```python
tbo.describe()
```

In this case, there are two node types (`0` and `1`) and one edge type (`(0, 1)`). `CN` in the node information indicates coordination number (number of adjacent nodes).

```text
===============================================================================
Topology tbo
Spacegroup: Fm-3m
-------------------------------------------------------------------------------
# of slots: 152 (56 nodes, 96 edges)
# of node types: 2
# of edge types: 1

-------------------------------------------------------------------------------
Node type information
-------------------------------------------------------------------------------
Node type: 0, CN: 3
  slot indices: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
                10, 11, 12, 13, 14, 15, 16, 17, 18, 19
                20, 21, 22, 23, 24, 25, 26, 27, 28, 29
                30, 31
Node type: 1, CN: 4
  slot indices: 32, 33, 34, 35, 36, 37, 38, 39, 40, 41
                42, 43, 44, 45, 46, 47, 48, 49, 50, 51
                52, 53, 54, 55

-------------------------------------------------------------------------------
Edge type information (adjacent node types)
-------------------------------------------------------------------------------
Edge type: (0, 1)
  slot indices: 56, 57, 58, 59, 60, 61, 62, 63, 64, 65
                66, 67, 68, 69, 70, 71, 72, 73, 74, 75
                76, 77, 78, 79, 80, 81, 82, 83, 84, 85
                86, 87, 88, 89, 90, 91, 92, 93, 94, 95
                96, 97, 98, 99, 100, 101, 102, 103, 104, 105
                106, 107, 108, 109, 110, 111, 112, 113, 114, 115
                116, 117, 118, 119, 120, 121, 122, 123, 124, 125
                126, 127, 128, 129, 130, 131, 132, 133, 134, 135
                136, 137, 138, 139, 140, 141, 142, 143, 144, 145
                146, 147, 148, 149, 150, 151
===============================================================================
```

You can also visualize the topology using the `.view()` method.

```python
tbo.view()
```

<img src="assets/tbo.png" width=400>

To construct HKUST-1, you need a copper paddlewheel cluster and a BTC linker. You can load these building blocks from the database. A visual catalog of all building blocks is available [here](assets/building_blocks.pdf).

```python
# bb: building block.
# Copper paddlewheel.
N409 = database.get_bb("N409")
# BTC linker.
N10 = database.get_bb("N10")
```

You can visualize the building blocks using the `.view()` method.

```python
N409.view()
N10.view()
```

<img src="assets/N409.png" width=350> <img src="assets/N10.png" width=350>

Next, create a `Builder` instance.

```python
builder = pm.Builder()
```

Create a dictionary mapping each node type to its building block. A building block must be assigned to every node type (in this case, `0` and `1`).

```python
# N10 is assigned to node type 0 because the coordination number of node type 0 is 3.
# Likewise, N409 is assigned to node type 1.
node_bbs = {
    0: N10,
    1: N409
}
```

Construct HKUST-1 using `builder`.

```python
HKUST1 = builder.build_by_type(topology=tbo, node_bbs=node_bbs)
```

You can visualize the constructed MOF using the `.view()` method.

```python
HKUST1.view()
```

<img src="assets/HKUST-1.png" width=400>

Save the HKUST-1 structure in CIF format.

```python
HKUST1.write_cif("HKUST-1.cif")
```

### 2. Inserting edge building block to HKUST-1

Building on the previous example, we can insert edge building blocks between `N409` and `N10`.

Load a long, linear edge building block from the database.

```python
E41 = database.get_bb("E41")
E41.view()
```

<img src="assets/E41.png" width=400>

Create a dictionary mapping each edge type to its building block. An edge type is a tuple of the adjacent node types: `(0, 1)`.

```python
edge_bbs = {(0, 1): E41}
```

Build a new MOF with `edge_bbs`.

```python
MOF = builder.build_by_type(topology=tbo, node_bbs=node_bbs, edge_bbs=edge_bbs)
```

Check the constructed MOF.

```python
MOF.view()
```

`E41` is inserted properly between `N409` and `N10`.

<img src="assets/MOF.png" width=400>

### 3. Construction of *Chimera* MOF

`pormake` can assign a different building block to each slot. In this example, we replace some `N409` clusters with porphyrin.

Load the porphyrin building block from the database.

```python
N13 = database.get_bb("N13")
N13.view()
```

<img src="assets/N13.png" width=400>

Before the next step, you should know the equivalence of the following two approaches for MOF construction.

```python
# Approach 1.
MOF = builder.build_by_type(topology=tbo, node_bbs=node_bbs, edge_bbs=edge_bbs)

# Approach 2.
# Same operation with different code.
bbs = builder.make_bbs_by_type(topology=tbo, node_bbs=node_bbs, edge_bbs=edge_bbs)
MOF = builder.build(topology=tbo, bbs=bbs)
```

Here, `bbs` is the list of building blocks, and `bbs[i]` is the building block at slot `i`.

Replace some `N409` entries with `N13`. You can read the slot indices from `tbo.describe()`.

```python
bbs = builder.make_bbs_by_type(topology=tbo, node_bbs=node_bbs, edge_bbs=edge_bbs)

bbs[33] = N13.copy()
bbs[38] = N13.copy()
bbs[40] = N13.copy()
bbs[49] = N13.copy()
bbs[53] = N13.copy()
bbs[55] = N13.copy()
```

Build the chimera MOF with the modified `bbs`.

```python
MOF = builder.build(topology=tbo, bbs=bbs)
MOF.view()
```

<img src="assets/chimera.png" width=400>

The same per-slot assignment works for **edges (linkers)**, not just nodes. Slots that share an edge type are *not* locked together, so you can give individual edge slots different linkers as long as their connectivity matches the slot. Use `tbo.describe()` to read the `slot indices` listed under each edge type, then override those entries in `bbs`.

```python
bbs = builder.make_bbs_by_type(topology=tbo, node_bbs=node_bbs, edge_bbs=edge_bbs)

# All (0, 1) edges default to E41; swap a few specific edge slots to E12.
for i in [56, 57, 58]:
    bbs[i] = database.get_bb("E12").copy()

MOF = builder.build(topology=tbo, bbs=bbs)
```

### 4. Calculation of RMSD between node and building block

The root-mean-square deviation (RMSD) between a node and a building block can be used to judge whether that building block fits that node.

Load a trigonal prismatic metal cluster.

```python
N198 = database.get_bb("N198")
N198.view()
```

<img src="assets/N198.PNG" width=400>

Load two test topologies: `pcu` and `acs`. `pcu` has octahedral nodes and `acs` has trigonal prismatic nodes. Each topology has a single node type (`0`).

```python
pcu = database.get_topo("pcu")
pcu.describe()
```

```text
===============================================================================
Topology pcu
Spacegroup: Pm-3m
-------------------------------------------------------------------------------
# of slots: 4 (1 nodes, 3 edges)
# of node types: 1
# of edge types: 1

-------------------------------------------------------------------------------
Node type information
-------------------------------------------------------------------------------
Node type: 0, CN: 6
  slot indices: 0

-------------------------------------------------------------------------------
Edge type information (adjacent node types)
-------------------------------------------------------------------------------
Edge type: (0, 0)
  slot indices: 1, 2, 3
===============================================================================
```

```python
acs = database.get_topo("acs")
acs.describe()
```

```text
===============================================================================
Topology acs
Spacegroup: P63/mmc
-------------------------------------------------------------------------------
# of slots: 8 (2 nodes, 6 edges)
# of node types: 1
# of edge types: 1

-------------------------------------------------------------------------------
Node type information
-------------------------------------------------------------------------------
Node type: 0, CN: 6
  slot indices: 0, 1

-------------------------------------------------------------------------------
Edge type information (adjacent node types)
-------------------------------------------------------------------------------
Edge type: (0, 0)
  slot indices: 2, 3, 4, 5, 6, 7
===============================================================================
```

You can inspect the shape of a node through its `LocalStructure` object.

```python
# 0 is the type of node.
# Octahedron shape.
pcu_local_0 = pcu.unique_local_structures[0]
pcu_local_0.view()
```

<img src="assets/oct.png" width=350> <img src="assets/oct_2.png" width=350>

```python
# 0 is the type of node.
# Triangular prism shape.
acs_local_0 = acs.unique_local_structures[0]
acs_local_0.view()
```

<img src="assets/tri.png" width=350> <img src="assets/tri_2.png" width=350>

Create a `Locator` instance.

```python
locator = pm.Locator()
```

Calculate RMSD values using `locator`. As expected, the RMSD for `pcu` (0.42) is larger than that for `acs` (0.00).

```python
acs_rmsd_0 = locator.calculate_rmsd(acs_local_0, N198)
print("RMSD at acs node type 0: %.2f" % acs_rmsd_0)
```

```text
RMSD at acs node type 0: 0.00
```

```python
pcu_rmsd_0 = locator.calculate_rmsd(pcu_local_0, N198)
print("RMSD at pcu node type 0: %.2f" % pcu_rmsd_0)
```

```text
RMSD at pcu node type 0: 0.42
```

In general, `RMSD < 0.3` is a good threshold for MOF construction. `Builder` prints a warning if a node is above it.

If you have building blocks and look for a net, ask for the nets whose nodes have as many neighbors as your blocks have connection points. For HKUST-1, these are 3 and 4:

```python
nets = database.find_topologies([3, 4], periodicity=3)
print(len(nets), "nets, such as", [net.name for net in nets[:5]])
print(nets[3])
```

```text
425 nets, such as ['bor', 'ctn', 'pto', 'tbo', 'dmd']
NetSummary(name='tbo', coordination_numbers=(3, 4), n_edge_types=1, periodicity=3)
```

Nets with the fewest node types and then the fewest symmetry edge classes come first. The search counts these classes in `NetSummary.n_edge_types`. Several classes can join the same pair of node types, so `Topology.n_edge_types`, which counts the pairs, can be smaller.

`periodicity=2` finds layers, and without this option the list has both. The nets of [RCSR](#7-any-net-of-rcsr-by-name) are searched as well.

`rank_nets` compares the shapes of the blocks as well. It scales the nets to the sizes of the blocks, builds the best ones, and ranks them by the strain, bond lengths and contacts of the structures. This takes a few seconds to five minutes. A linker, if there is one, is the second argument:

```python
n16, e14 = database.get_bb("N16"), database.get_bb("E14")
fits = pm.rank_nets(n16, e14, periodicity=3)
for fit in fits[:3]:
    print(fit.name, "strain %.2f, contact %.2f" % (fit.strain, fit.contact))

best = fits[0]
MOF = builder.build_by_type(best.topology, best.nodes, best.edges)
```

```text
pcu strain 0.00, contact 0.87
mhg strain 0.58, contact 0.76
tfs strain 0.69, contact 0.78
```

MOF-5, which these blocks make, is on `pcu`. A net at the top can be built, but which one forms depends on the synthesis, too: often several nets suit the same blocks. Two blocks need two kinds of nodes. The copper paddlewheel and the linker of MOF-505 alternate on the nodes of `nbo`, so their net is `nbo-b`, where RCSR distinguishes those node types. If there is no such name for a net, [lower its symmetry](#10-more-freedom-by-lowering-the-symmetry) yourself.

To rank many building blocks, compare them in a single call. This gives the same values, about 4 to 10 times faster. Blocks with a different number of connection points receive `nan`.

```python
names = database.building_block_list
bbs = [database.get_bb(name) for name in names]
rmsds = locator.calculate_rmsds(acs_local_0, bbs)
for i in rmsds.argsort()[:3]:
    print(names[i], "%.3f" % rmsds[i])
```

```text
N528 0.002
N198 0.002
N354 0.037
```

With a list of local structures instead of one, the result is a table with one row for each.

### 5. Simple example of MOF construction using low-symmetry building blocks

Load the `ith` topology.

```python
ith = database.get_topo("ith")
ith.describe()
```

```text
===============================================================================
Topology ith
Spacegroup: Pm-3n
-------------------------------------------------------------------------------
# of slots: 32 (8 nodes, 24 edges)
# of node types: 2
# of edge types: 1

-------------------------------------------------------------------------------
Node type information
-------------------------------------------------------------------------------
Node type: 0, CN: 4
  slot indices: 0, 1, 2, 3, 4, 5
Node type: 1, CN: 12
  slot indices: 6, 7

-------------------------------------------------------------------------------
Edge type information (adjacent node types)
-------------------------------------------------------------------------------
Edge type: (0, 1)
  slot indices: 8, 9, 10, 11, 12, 13, 14, 15, 16, 17
                18, 19, 20, 21, 22, 23, 24, 25, 26, 27
                28, 29, 30, 31
===============================================================================
```

Load and visualize the node building blocks. `N114` is a low-symmetry building block.

```python
node_bbs = {
    0: database.get_bb("N3"),
    1: database.get_bb("N114"),
}

for bb in node_bbs.values():
    bb.view()
```

<img src="assets/N3.png" width=350> <img src="assets/N114.png" width=350>

Check RMSD values.

```python
for key, bb in node_bbs.items():
    local = ith.unique_local_structures[key]
    rmsd = locator.calculate_rmsd(local, bb)
    print("RMSD: %.2f" % rmsd)
```

```text
RMSD: 0.15
RMSD: 0.27
```

Load the edge building block.

```python
edge_bbs = {(0, 1): database.get_bb("E41")}
edge_bbs[(0, 1)].view()
```

<img src="assets/E41.png" width=400>

Build the MOF.

```python
MOF = builder.build_by_type(topology=ith, node_bbs=node_bbs, edge_bbs=edge_bbs)
MOF.view()
```

<img src="assets/LS_MOF.png" width=350> <img src="assets/LS_MOF_2.png" width=350>

### 6. Custom building block

PORMAKE can read building blocks from an XYZ file, where all connection points use the symbol `X`.

You can specify bonds manually as shown below:

`N10.xyz`:

```xyz
12
    9   10   11
C    0.1412 0.0000 0.0000
C    0.8406 -1.2114 0.0000
C    2.2394 -1.2114 0.0000
C    2.9388 0.0000 0.0000
C    2.2394 1.2114 0.0000
C    0.8406 1.2114 0.0000
H    0.2943 -2.1576 0.0000
H    4.0314 0.0000 0.0000
H    0.2943 2.1576 0.0000
X    -0.6088 0.0000 0.0000
X    2.6144 -1.8609 0.0000
X    2.6144 1.8609 0.0000
   0    1 A
   0    5 A
   1    2 A
   1    6 S
   2    3 A
   3    4 A
   3    7 S
   4    5 A
   5    8 S
   9    0 S
  10    2 S
  11    4 S
```

The first two columns are the indices of the bonded atoms, starting from 0, and the third is the bond type. A line without a type is refused.
Supported bond types include single (`S`), double (`D`), triple (`T`), quadruple (`Q`), and aromatic (`A`). Another type of printable ASCII characters is written to the CIF file as it is, after a warning. List each bond once. Listing it from both atoms does no harm, but two different types for the same bond are refused.
Put each `X` in the direction of the bond that will join the blocks, at the covalent radius of its atom: 0.75 Å for carbon.
If no bond information is provided, bonds are generated automatically from a distance threshold and all bond types are set to single (`S`).

For several bonds to one neighbor, put one `X` at the mean of the bond midpoints. Write `pormake=joint-bonds` on the comment line and list each bond to that `X`. For example, `0 6 S` and `1 6 S` join atoms 0 and 1 to point 6. Without this marker, only the nearest atom (scaled by covalent radius) is treated as bonded to that `X`, as in older files.

In Python, pass the bond list and `joint_bonds=True` to `BuildingBlock.from_atoms`. The list `bb.holders` gives the atoms at each connection point, once per bond. A single atom is bonded to all atoms of the other block. If both blocks list several atoms, they must have the same number of bonds, and the closest atoms are paired. `bb.write("block.xyz")` saves the block.

You can load the building block with `BuildingBlock` as shown below:

```python
bb = pm.BuildingBlock("N10.xyz")
```

Most blocks of the package were cut from published crystals. In some of them, atoms are missing or bond lengths are wrong: see [this list](handbook/data-sources.md#blocks-that-are-doubtful).

### 7. Any net of RCSR by name

`get_topo` also finds the nets that [RCSR](http://rcsr.net) lists. If a net does not come with the package, PORMAKE downloads the data file of RCSR on first use (about 5 MB) and keeps it.

```python
print(len(database.topology_list), "nets in the package")
print("hcb" in database.topology_list, "hcb" in database.rcsr_topology_list)

hcb = database.get_topo("hcb")
hcb.describe()
```

```text
2404 nets in the package
False True
===============================================================================
Topology hcb
Spacegroup: P6/mmm
-------------------------------------------------------------------------------
# of slots: 5 (2 nodes, 3 edges)
# of node types: 1
# of edge types: 1

-------------------------------------------------------------------------------
Node type information
-------------------------------------------------------------------------------
Node type: 0, CN: 3
  slot indices: 0, 1

-------------------------------------------------------------------------------
Edge type information (adjacent node types)
-------------------------------------------------------------------------------
Edge type: (0, 0)
  slot indices: 2, 3, 4
===============================================================================
```

The file is kept in `~/Library/Caches/pormake` on macOS, in `~/.cache/pormake` on Linux and in `%LOCALAPPDATA%\pormake` on Windows. You can control this with environment variables:

| Variable | Effect |
| --- | --- |
| `PORMAKE_CACHE_DIR` | Keep the files in this directory. Useful for preparing a cluster without internet access |
| `PORMAKE_OFFLINE=1` | Never open a connection. Nets that are already in the cache still work |

If your program cannot open a connection at all, for example Python in a web browser, obtain the file separately and pass either its path or its text content to `Database`:

```python
layers = pm.Database(rcsr_files="Downloads/2dall.txt")
hcb = layers.get_topo("hcb")
```

There are three files, `3dall.txt` (nets), `2dall.txt` (layers) and `1dall.txt` (rods), in [this folder of RCSR](https://github.com/rcsr-net/RCSR-content/tree/master/public/data). Give one of them or a list of several. Their names do not matter, because PORMAKE looks at the content. With `rcsr_files`, it neither opens a connection nor uses the cache, so it knows only the nets in these files and those of the package. If a net is in both, the one of the package is used.

A cached file is not replaced automatically, so your results do not change. `database.update_topologies()` asks RCSR for newer files. After a failed download, PORMAKE waits five minutes before it tries again; `update_topologies()` tries at once. `pm.Database(download=False)` uses only the nets of the package.

If a name does not exist, the error suggests similar ones:

```python
try:
    database.get_topo("tboo")
except KeyError as error:
    print(error)
```

```text
there is no topology 'tboo' in .../database/topologies or in RCSR. Did you mean: tbo, tbo-b, tbo-a, tbo-b3?
```

A few woven layers and rods fit two different numbers of interpenetrating nets, and RCSR does not say which is meant. The error then names both numbers, and you choose one with `copies`:

```python
try:
    database.get_topo("sql-ww")
except ValueError as error:
    print(error)

sql_ww = database.get_topo("sql-ww", copies=2)
```

```text
net sql-ww (2dall.txt): its edges are ambiguous: they fit 2 or 4 interpenetrating nets; choose with copies=2 or copies=4
```

In the terminal, `--copies 2` does the same.

14 other records of RCSR contradict themselves and cannot be used. The [Handbook](handbook/purpose.md#known-limits) lists them.

### 8. Layers

Layers such as `hcb` and `sql` are the nets of 2D COFs. They are built like any other net. A layer repeats along `a` and `b`. The distance to the next layer is not part of the net. PORMAKE puts the next layer right above, and leaves a gap of 3.4 Å between the outermost atoms. The option `gap` changes it:

```python
layer = builder.build_by_type(
    topology=hcb,
    node_bbs={0: N10},
    edge_bbs={(0, 0): database.get_bb("E14")},
    gap=3.0,
)
layer.write_cif("layer.cif")

print(layer.atoms.get_chemical_formula(), layer.atoms.cell.cellpar().round(1))
```

```text
C30H18 [ 14.9  14.9   5.8  90.   90.  120. ]
```

The c axis is longer than the gap because the benzene rings are twisted relative to each other, so this layer is not flat. The `gap` option works in the same way for 1D nets.

### 9. Orientation of linkers and nodes: MOF-5

Connection points fix the axis of a linker, but not its rotation about the axis. Some nodes, such as the Zn<sub>4</sub>O cluster of MOF-5, also fit their slot in two ways. `Builder` chooses both so that flat groups next to each other have the angle they prefer: 0 degrees for a carboxylate on a benzene ring, and about 40 degrees for two benzene rings, whose hydrogen atoms would touch otherwise.

In MOF-5, neighboring clusters are mirror images of each other. One cell of `pcu` has only one node and cannot hold this pattern. You do not have to know this. `Builder` notices it, builds on several cells as well, and returns that structure if it is clearly better:

```python
node_bbs = {0: database.get_bb("N16")}  # Zn4O(CO2)6
edge_bbs = {(0, 0): database.get_bb("E14")}  # benzene ring

MOF5 = builder.build_by_type(topology=pcu, node_bbs=node_bbs, edge_bbs=edge_bbs)
MOF5.write_cif("MOF-5.cif")

print("cells of the net:", MOF5.info["supercell"])
print("largest twist: %.0f degrees" % abs(MOF5.info["max_twist"]))
print(MOF5.atoms.get_chemical_formula(), MOF5.atoms.cell.lengths().round(1))
```

```text
cells of the net: (2, 2, 2)
largest twist: 0 degrees
C192H96O104Zn32 [25.9 25.9 25.9]
```

The clusters and rings are arranged as in the crystal, whose cell length is 25.82 Å ([COD 1516287](https://www.crystallography.net/cod/1516287.html)). It is the same structure as on `pcu * 2`: multiplying a topology repeats its cell, and `pcu * 2` is short for `pcu * (2, 2, 2)`.

A supercell is used automatically if it has at most 5000 atoms. `max_enlarged_atoms` changes this limit, and `max_enlarged_atoms=0` always keeps the cell of the net. If the limit prevents a larger cell, `info["better_supercell"]` names the one to try. The cell is not enlarged either with a custom scaler or with blocks that have open ends, and `info["better_supercell"]` names the one to try there as well.

A linker between single atoms can rotate freely, and many orientations are equally good. Then the symmetry of the net decides: `Builder` gives equivalent linkers equivalent orientations, as far as the shape of the linker allows. 2-Methylimidazolate on `sod` gets the space group of ZIF-8 in this way (I-43m), see [below](#13-bent-linkers-zif-8). The hydrogen atoms of its methyl groups follow this symmetry, too, as far as three hydrogen atoms can and as there is space for them. A linker with two different ends gets a regular order of its ends as well.

`optimize_orientation=False` leaves the orientations arbitrary, as in version 0.2. If you know better how a block should be placed, give the order of its connection points for each slot: `permutations={0: [0, 1, 2, 3, 4, 5]}`. They are never changed. `info["permutations"]` holds the ones that were used. They belong to the cells that `info["supercell"]` names, so build on these to get the same structure again:

```python
again = builder.build_by_type(
    topology=pcu * MOF5.info["supercell"],
    node_bbs=node_bbs,
    edge_bbs=edge_bbs,
    permutations=MOF5.info["permutations"],
)
print("atoms:", len(again.atoms), "strain: %.2f" % again.info["strain"])
```

```text
atoms: 424 strain: 0.00
```

### 10. More freedom by lowering the symmetry

In `pcu`, symmetry makes all nodes equivalent, so all of them get the same building block. Removing some of the symmetry splits them into several types, each with its own block. `maximal_subgroups` lists the smallest possible steps:

```python
net = pcu * 2
reductions = pm.maximal_subgroups(net)
for reduction in reductions:
    if reduction.splits:
        print(reduction)
```

```text
Fm-3m (k, index 2): 2 node types, 1 edge type
P4/mmm (t, index 3): 1 node type, 2 edge types
Im-3m (k, index 4): 2 node types, 2 edge types
```

The first one is the checkerboard: every node has only neighbors of the other type. The second one separates one direction from the other two, so that pillars can differ from layers. Slot numbers stay the same.

```python
tetragonal = pm.lower_symmetry(net, reductions[1])
tetragonal.describe(symmetry_edge_type=True)
```

```text
...
-------------------------------------------------------------------------------
Edge type information (symmetry)
-------------------------------------------------------------------------------
Edge type: -1
  slot indices: 1, 3, 5, 7, 9, 11, 13, 15, 17, 19
                21, 23, 25, 27, 29, 31
Edge type: -2
  slot indices: 2, 6, 10, 14, 18, 22, 26, 30
===============================================================================
```

Both kinds of edges join nodes of type `0`. To tell them apart, use the negative numbers in the list as keys:

```python
MOF = builder.build_by_type(
    topology=tetragonal,
    node_bbs={0: database.get_bb("N16")},
    edge_bbs={-1: database.get_bb("E14"), -2: database.get_bb("E41")},
)
print(MOF.atoms.cell.lengths().round(1))
```

```text
[33.1 25.9 25.9]
```

You can lower the symmetry of the result again. `pm.to_p1(net)` goes down to P1 in one step, and every slot gets its own type.

### 11. Rods and sheets

Give `rank_nets` one rod or sheet and, if needed, a linker. The same names work in **Find nets for your blocks** on the web page. Select a result to open it with the blocks in place.

```python
rod = database.get_bb("Zn-MOF-74")
fits = pm.rank_nets(rod, database.get_bb("dobdc-ring"))
if fits:
    best = fits[0]
    print(best.name)  # hcb
    framework = pm.PeriodicBuilder().build_by_type(best.topology, best.nodes, best.edges)
    print(pm.find_doubts(framework))
```

For rods the search needs the layers of [RCSR](#7-any-net-of-rcsr-by-name). It tries up to three 2D nets with one node type by default. Increase `n_built` to try more. A sheet needs no download. For instance, `pm.rank_nets(database.get_bb("Zn2-bdc2"), database.get_bb("dabco"))` tries a stack. An empty list means that none of the nets tried fit. For mixed nodes or rods in different directions, give the net yourself.

The metal oxide chains of MOF-74 and MIL-53 are infinite. `PeriodicBuilder` treats such a rod as a node of a *layer* net, because the rod fills the third direction itself: `hcb` for MOF-74 and `sql` for MIL-53. A sheet is a node of a simple chain, which `stack()` makes.

```python
periodic_builder = pm.PeriodicBuilder()
MOF74 = periodic_builder.build_by_type(
    topology=hcb,
    node_bbs={0: pm.load_periodic_block("Zn-MOF-74")},
    edge_bbs={(0, 0): pm.load_periodic_block("dobdc-ring")},
)
MOF74.write_cif("MOF-74.cif")

pillared = periodic_builder.build_by_type(
    topology=pm.stack(),
    node_bbs={0: pm.load_periodic_block("Zn2-bdc2")},
    edge_bbs={(0, 0): pm.load_periodic_block("dabco")},
)

for framework in (MOF74, pillared):
    print(
        framework.atoms.get_chemical_formula(),
        framework.atoms.cell.lengths().round(2),
        "largest gap: %.2f" % framework.info["max_gap"],
    )
```

```text
C24H6O18Zn6 [15.14 15.14  6.8 ] largest gap: 0.00
C22H20N2O8Zn2 [10.94 10.94  9.62] largest gap: 0.00
```

PORMAKE has 1,694 rods and 405 sheets from published crystals. `find_periodic_blocks` finds them by their elements, their number of connection points, and the net or linker that they have in crystals:

```python
import pormake as pm

for entry in pm.find_periodic_blocks(kind="rod", metals="Fe", linker="E14")[:3]:
    print(entry.name, entry.formula, entry.n_connection_points, entry.nets, entry.source, entry.hydrogen)
```

```text
R52 C4H2Fe2O10 4 ('sql',) SADMUH complete
R11 C4Fe2O10 4 ('sql',) POJTUE incomplete
R1006 C6H6Fe2N24 6 ('hxl',) ZARTAP02
```

A net and a linker of the same crystals do not always go together: many crystals have a second linker, or a rod that is bent a little. `combinations` lists those that PORMAKE can build without doubts. If you ask for a net or a linker, the blocks that can be built with it come first, and `goes_with` checks this for a single block:

```python
rod = pm.find_periodic_blocks(kind="rod", metals="Ga", net="kgm")[0]
print(rod.name, rod.nets, rod.linkers, rod.combinations)
print(rod.goes_with(net="sql", linker="E14"), rod.goes_with(net="kgm"))
```

```text
R12 ('sql', 'kgm') ('E14',) (('sql', 'E14'),)
True False
```

`database.get_bb("R1")` loads one by its name, like any other block. Each entry names the crystal that it was cut from (`source`, `doi`). They are from CoRE MOF 2019, where solvent molecules were removed, including from metal atoms.

X-rays hardly see hydrogen, so some crystals lack it. `R11` and `R52` are the same rod, but only `R52` has the hydrogen on the oxygen atoms between the iron atoms. `hydrogen` is `"complete"` for the right one if the charges of the metal atoms decide it, and `twins` names the others. The complete one comes first.

Rods can fit together in several ways that are equally good. `build` returns one of them and says so on the screen; `build_all` returns all that were found. A slow search can be limited with `seconds=60`, which raises an error after that time.

In many crystals, neighboring rods are turned in different ways, for example every other one upside down. One cell of `sql` has only one rod. If the rods do not fit there, or if a bond is bent by more than 10°, PORMAKE tries up to four cells and takes them if the blocks fit much better. `info["supercell"]` tells how many there are, as for other frameworks, and `max_enlarged_atoms=0` keeps the cell of the net:

```python
SBMOF = periodic_builder.build_by_type(
    topology=database.get_topo("sql"),
    node_bbs={0: pm.load_periodic_block("R5")},
    edge_bbs={(0, 0): database.get_bb("E14")},
)
print(SBMOF.info["supercell"], "largest bend: %.0f" % SBMOF.info["max_bend"])
```

```text
(1, 2, 1) largest bend: 3
```

A rod can also be a helix. The crystal of MOF-74 contains helices of both handednesses, so `PeriodicBuilder` may use the mirror image of a rod. `mirror=False` prevents that. Rods and sheets with a stereocenter are mirrored only if you pass `mirror=True`; otherwise, a message names the stereocenters. `info["mirrored"]` lists the nodes where the mirror image was used:

```python
print(MOF74.info["mirrored"])
```

```text
(1,)
```

Ordinary blocks can sit on the other nodes of the same net. In this layer, every second node is a rod, and the others are linkers with four connection points:

```python
sql = database.get_topo("sql") * (2, 2, 1)
rod, core = database.get_bb("Al-MIL-53"), database.get_bb("N12")
bbs = [None] * sql.n_slots
for slot, bb in zip(sql.node_indices, [rod, core, core, rod]):
    bbs[slot] = bb
branched = periodic_builder.build(sql, bbs)
print(
    branched.atoms.get_chemical_formula(),
    branched.atoms.cell.lengths().round(2),
    "largest gap: %.2f" % branched.info["max_gap"],
)
```

```text
C60H36Al4O20 [17.58 17.58  6.63] largest gap: 0.00
```

A layer says which blocks are neighbors, but not how many linkers there are per period of the rods. PORMAKE counts them from the connection points, and refuses blocks whose numbers do not agree. Sheets and ordinary blocks go together on a chain in the same way.

A rod can also lie on a 3D net, as in the literature, where MOF-74 is `etb` and MIL-53 is `sra`. Give the rod for the nodes and for the edges that it runs along. `find_strands` lists the edge classes that form infinite strands, with the connection points that a rod on them needs per period:

```python
etb, zinc = database.get_topo("etb"), database.get_bb("Zn-MOF-74")
print(pm.find_strands(etb))
MOF74 = periodic_builder.build_by_type(
    topology=etb,
    node_bbs={0: zinc},
    edge_bbs={-2: zinc, -1: database.get_bb("dobdc-ring")},
)
print(
    MOF74.atoms.get_chemical_formula(),
    MOF74.atoms.cell.lengths().round(1),
)
```

```text
{(-2,): (3,)}
C72H18O54Zn18 [26.  25.9  6.8]
```

If the strands of a net run in several directions, so do the rods. Frameworks of all these kinds also come from [crystals that you take apart](#14-taking-a-crystal-apart), with `parts.build()` and `parts.replace(...)`.

If blocks do not fit, the error names the joint that is farthest from closing, and by how much. The [example script](../example/script/6_make_rod_and_sheet_MOFs.py) shows more: longer linkers, several arrangements of the same blocks, and how to cut your own rod from a crystal structure. The [command line and the web page](#command-line-and-web-page) build with rods and sheets, too, and the page offers the strands of a net for them.

### 12. Missing linkers and clusters

`remove_linkers` and `remove_nodes` take the numbers of slots and leave their blocks out. Removing a node also removes its attached linkers. Hydrogen atoms close the ends of the neighbors, so a carboxylate becomes a formate; `cap="F"`, or a building block with one connection point, puts something else there. Metal atoms bind water rather than hydrogen: with `metal_cap=database.get_bb("C_water")`, they get water where a linker such as `E_bipyridine` was, and all other atoms still get `cap`.

```python
fcu = database.get_topo("fcu")
bbs = builder.make_bbs_by_type(
    topology=fcu,
    node_bbs={0: database.get_bb("N419")},  # Zr6 cluster
    edge_bbs={(0, 0): database.get_bb("E14")},  # benzene ring
)
UiO66 = builder.build(fcu, bbs)
no_linker = builder.build(fcu, pm.remove_linkers(fcu, bbs, [4, 9]))
no_cluster = builder.build(fcu, pm.remove_nodes(fcu, bbs, 0))

for framework in (UiO66, no_linker, no_cluster):
    print(
        framework.atoms.get_chemical_formula(),
        framework.atoms.cell.lengths().round(2),
    )
```

```text
C192H112O128Zr24 [20.72 20.72 20.72]
C180H108O128Zr24 [20.72 20.72 20.72]
C108H72O96Zr18 [20.72 20.72 20.72]
```

Everything that is not next to a defect stays where it is in the whole structure. The last framework has the missing clusters that [Cliffe et al.](https://doi.org/10.1038/ncomms5176) found in UiO-66(Hf). For defects that are farther apart, start from a larger cell such as `fcu * 2`.

`draw_linkers` and `draw_nodes` choose the slots at random. The same `seed` always gives the same ones. Here a tenth of the clusters is left out, 3 of 32:

```python
fcu = database.get_topo("fcu") * 2
bbs = builder.make_bbs_by_type(
    topology=fcu,
    node_bbs={0: database.get_bb("N419")},
    edge_bbs={(0, 0): database.get_bb("E14")},
)
nodes = pm.draw_nodes(fcu, bbs, {0: "10%"}, seed=1)
defective = builder.build(fcu, pm.remove_nodes(fcu, bbs, nodes))
```

[Rods and sheets](#11-rods-and-sheets) can have defects, too. Repeating a layer net along the rods makes them longer: `sql * (2, 1, 3)` has two rods next to each other, and three periods of each. So every linker between them has a slot of its own. A rod is always taken out as a whole, whichever of its slots you name.

```python
sql = database.get_topo("sql") * (2, 1, 3)
bbs = builder.make_bbs_by_type(
    topology=sql,
    node_bbs={0: database.get_bb("Al-MIL-53")},
    edge_bbs={(0, 0): database.get_bb("phenylene")},
)
MIL53 = periodic_builder.build(sql, bbs)
no_linker = periodic_builder.build(sql, pm.remove_linkers(sql, bbs, 2))
no_rod = periodic_builder.build(sql, pm.remove_nodes(sql, bbs, 0))

for framework in (MIL53, no_linker, no_rod):
    print(
        framework.atoms.get_chemical_formula(),
        framework.atoms.cell.lengths().round(2),
    )
```

```text
C96H60Al12O60 [21.35 11.18 19.89]
C90H58Al12O60 [21.35 11.18 19.89]
C30H24Al6O30 [21.35 11.18 19.89]
```

`remove_blocks` takes blocks out of a framework that is finished: a crystal that was [built from its parts](#14-taking-a-crystal-apart), stacked layers, interpenetrating nets, or a structure whose atoms another program has relaxed. Nothing else moves, and the caps are placed according to the present positions of the atoms. Pass `cap=None` to leave the ends open, which is the only choice if a connection point of the block stands for several bonds, as in a chelating linker. `make_supercell` makes room for a defect that is not in every cell, and `draw_blocks` chooses by the names of the blocks:

```python
large = pm.make_supercell(UiO66, (2, 1, 1))
slots = pm.draw_blocks(large, {"E14": "10%"}, seed=1)
no_linkers = pm.remove_blocks(large, slots)

print(slots)
for framework in (large, no_linkers):
    print(
        framework.atoms.get_chemical_formula(),
        framework.atoms.cell.lengths().round(2),
    )
```

```text
[13, 17, 24, 34, 43]
C384H224O256Zr48 [41.44 20.72 20.72]
C354H214O256Zr48 [41.44 20.72 20.72]
```

### 13. Bent linkers: ZIF-8

An edge of a net is a straight line, but the two bonds of an imidazolate or of the oxygen in a zeolite are at an angle. So `Builder` lets all blocks settle at the end: they move and turn as rigid bodies, and the cell changes with them, until the bonds between them have the right length and direction. `settle=False` leaves the linkers on the straight edges.

```python
sod = database.get_topo("sod")
zinc = database.get_bb("N_tetrahedral_Zn")
linker = database.get_bb("E_2-methylimidazolate")

for settle in (False, True):
    ZIF8 = builder.build_by_type(sod, {0: zinc}, {(0, 0): linker}, settle=settle)
    print(
        "cell: %.2f, Zn-N: %.2f, strain: %.2f"
        % (
            ZIF8.atoms.cell.lengths()[0],
            ZIF8.info["max_joint_length"],
            ZIF8.info["strain"],
        )
    )
print(ZIF8.info["settled_symmetry"])
```

```text
cell: 16.78, Zn-N: 1.90, strain: 1.45
cell: 16.97, Zn-N: 1.99, strain: 0.00
I-43m
```

The crystal has a cell length of 17.01 Å and the space group I-43m ([Wong-Ng et al., *Powder Diffr.* 2011, 26, 234](https://doi.org/10.1154/1.3625701)). A crystal with cobalt on half of the metal sites has 17.10 Å, with 1.99 Å from metal to nitrogen ([COD 7236367](https://www.crystallography.net/cod/7236367.html)). Blocks that fit already stay where they are, such as those of MOF-5 and UiO-66.

`N_tetrahedral_Zn` is one zinc atom. The same name with another element or coordination works too, although no such file exists: `N_octahedral_Fe`, `N_square_Cu`, `N_trigonal_prismatic_Mo`. The connection points are where the bonds of that metal atom end in crystals, so that a linker or a water molecule gets a typical bond length; `pm.single_atom("Zr", "cubic", arm=1.4)` sets another distance. A wrong name raises an error that lists the 15 geometries.

The nodes `N_tetrahedral_...` with the linkers `E_oxide` and `E_...imidazolate` build zeolites and ZIFs. Some nets have several shapes without any strain, and the crystal may have a different one than PORMAKE finds, as ZIF-4 does. If `info["folded"]` is true, the blocks do not determine the volume at all.

### 14. Taking a crystal apart

`pm.decompose` does the reverse of a build. It reads the CIF file of a crystal, finds the building blocks and the net, and accounts for every other atom in the file.

<img src="assets/decomposer.png" width="500px">

To have a file to start with, this example builds MOF-5 first:

```python
MOF5 = pm.Builder().build_by_type(
    topology=database.get_topo("pcu"),
    node_bbs={0: database.get_bb("N16")},
    edge_bbs={(0, 0): database.get_bb("E14")},
)
MOF5.write_cif("MOF-5.cif")

parts = pm.decompose("MOF-5.cif")
print(parts.summary())
```

```text
MOF-5, cut by the convention 'blocks'

Building units
  node1: C6O13Zn4 = N16, 6 connection points, 8 per cell
  linker1: C6H4 = E14, 2 connection points, 24 per cell

Nets
  framework 1: pcu (proven), also called pcu-b, pcu-z, pcu-b3, pcu-b4, pcu-b3*

Contents of the unit cell
  framework: 1 C192H96O104Zn32

Proof
  This result was not verified; call verify().
```

`verify` builds the framework again from these parts and compares it with the crystal atom by atom. The conclusion comes first. Five steps follow, so that you can see where a difference comes from:

```python
print(parts.verify())
```

```text
The blocks and the net are right: they hold every atom and every bond of the crystal exactly once, and PORMAKE builds the crystal from them, with all atoms except hydrogen within 0.5 Å. On the ideal net, with the blocks settled, all atoms except hydrogen are within 0.5 Å of the crystal.
Blocks laid back into the crystal: atoms are at most 0.00 Å from their places (0.00 Å without hydrogen, 0.00 Å root mean square).
Net compared with the bonds between the blocks: every edge is there, and connection points that meet are at most 0.00 Å apart. It is pcu.
Built on the net of the crystal: atoms are at most 0.00 Å from their places (0.00 Å without hydrogen, 0.00 Å root mean square), lengths change by up to 0.0 %.
Built on the ideal net pcu: atoms are at most 0.00 Å from their places (0.00 Å without hydrogen, 0.00 Å root mean square), lengths change by up to 0.0 %.
Built on the ideal net pcu, with the blocks settled to where the bonds between them fit best: atoms are at most 0.00 Å from their places (0.00 Å without hydrogen, 0.00 Å root mean square), lengths change by up to 0.0 %. They did not have to move.
```

In a real crystal, linkers are often turned about their axes in a way that neither the blocks nor the net determine. Both are right all the same, and `verify` says how close the atoms are without this rotation. The third and the fourth step leave the blocks where the net puts them. The last one is what `parts.build(net="ideal")` gives. It takes at most a minute; `parts.verify(seconds=10)` stops earlier and reports what it did not finish.

Replace a block to get a new material. The names are those of the summary, either `linker1` or `E14`:

```python
IRMOF10 = parts.replace({"E14": database.get_bb("E34")}).build()
IRMOF10.write_cif("IRMOF-10.cif")
print(IRMOF10.atoms.cell.lengths().round(1))

parts.write("MOF-5")
```

```text
[34.7 34.7 34.7]
```

The new material is the crystal with other blocks in it. Every unit that stays keeps its shape and orientation, interpenetrating nets keep their relative positions, and layers keep their distance. Nothing moves unless a new block pushes or pulls it, so `parts.build()` without a replacement gives the crystal itself, without the guests in its pores. With the linker of UiO-67 in UiO-66, the cell length becomes 26.84 Å; that of the published UiO-67 is 26.83 Å.

The new block is turned like the one that was there: its bonds, planes and atoms lie where the old ones were, as far as that is possible. If the crystal has mirror images of a unit, the same places get mirror images of the new block, unless it has a stereocenter. `info["mirrored"]` lists their slots.

`rank_blocks` finds the blocks that fit in the place of a unit. It compares the shapes of all blocks with the same number of connection points, builds the best 20 in the crystal, and ranks them by the strain, bond lengths and contacts of the structures. For most crystals this takes 2 to 20 seconds, and `n_built=0` only compares the shapes:

```python
for fit in parts.rank_blocks("linker1")[:4]:
    formula = fit.block.atoms.get_chemical_formula()
    print(f"{fit.name:4} {formula:9} {fit.bend:.0f}° {fit.size:.2f} {fit.strain:.2f}")
```

```text
E14  C6H4X2    0° 1.00 0.00
E151 C6H10X2   2° 1.00 0.01
E166 C5H3NX2   2° 0.98 0.02
E18  C8H6X2    0° 0.98 0.00
```

`bend` is the angle by which the bonds of the block deviate from those of the unit, `size` is its size relative to the unit (1 if they are equal), and `strain` is that of an average bond in the structure. A linker with another length fits as well if nothing is in its way, but it comes later. To compare only those that you have in mind, pass them as the second argument. Blocks whose ends are of other elements come after all others, because they need other chemistry. `fit.doubts` says what is suspicious in a structure, and `fit.refusal` why a structure could not be built. `rank_blocks` compares shapes and not charges: in ZIF-8, a neutral pyrimidine ranks as high as an imidazolate.

The cell is that of the file, with two exceptions. If the crystal has rods or sheets, it is the primitive one, which for MIL-53 is half of the centered cell in the file. And layers always repeat along the first two vectors, chains along the last one.

Where a new linker leaves too little room, nets, layers or linkers have to give way, and there is often more than one way to do so. Then the result is one of several possibilities, and which one is chosen can depend on details such as the atom order in the file.

`info["units"]` names the unit of the crystal for every slot. If a crystal has several interpenetrating nets, `build(framework=0)` builds the first one alone, which often has space for a linker that does not fit into all of them together:

```python
new = pm.decompose("COF-300.cif").replace({"linker1": database.get_bb("E14")})
seven_nets, one_net = new.build(), new.build(framework=0)
for framework in (seven_nets, one_net):
    print(round(framework.info["min_contact"], 2), sorted(set(framework.info["units"])))
```

```text
0.69 ['linker1', 'node1']
0.88 ['linker1', 'node1']
```

Here the seven nets of COF-300 come too close to each other with the shorter linker, and a warning says so.

`build(net="ideal")` leaves the crystal aside and puts the blocks on the regular net. If RCSR does not know the net, it is drawn from its connections alone.

Real crystals often lack some of their linkers or clusters. The functions of [example 12](#12-missing-linkers-and-clusters) take them out of a crystal by the same names:

```python
crystal = pm.make_supercell(parts.build(), (2, 1, 1))
slots = pm.draw_blocks(crystal, {"linker1": "25%"}, seed=1)
defective = pm.remove_blocks(crystal, slots)
print(len(slots), defective.atoms.get_chemical_formula())
```

```text
12 C312H168O208Zn64
```

`write` puts the blocks, the net and the summary into a folder. PORMAKE can read the blocks and the net again.

To continue with `Builder.build_by_type`, ask for the net and the units that belong on its types of nodes and edges:

```python
choice = parts.net.blocks_by_type
print(choice.topology.name, choice.nodes, choice.edges)

framework = pm.Builder().build_by_type(
    topology=choice.topology,
    node_bbs=choice.node_bbs,
    edge_bbs=choice.edge_bbs,
)
```

```text
pcu {0: Unit: node1 = N16, C6O13Zn4, 6 connection points, 8 per cell} {(0, 0): Unit: linker1 = E14, C6H4, 2 connection points, 24 per cell}
```

The `convention` decides where to cut. With finite blocks, all bonds to the same neighbor share one connection point, as for a chelating oxalate at one metal atom or a ligand with two carboxylates on the same cluster. A copy in another cell counts as another neighbor, so two neighbors make a linker even if it has four bonds.

For a crystal with rods or sheets, `pm.PeriodicBuilder()` has the same method. These frameworks keep one connection point per bond.

When the known net cannot take the units, `choice.is_own` is true. The net then
has the geometry of the crystal and a type for each distinct unit. Check
`choice.edges` before replacing a linker. A negative key distinguishes linkers
between the same types of nodes. Parallel or consecutive linkers can appear in
`choice.nodes` with two neighbors. The build can orient blocks differently from
the crystal. Use `parts.replace(...).build()` to keep their positions and orientations.

`parts.write("parts")` saves the types and a recipe for the files in
`decomposition.json`. If no net can describe the units, `blocks_by_type` raises
`pm.DecompositionError` with the reason.

Some options for real crystals:

- `convention` says where to cut. The same crystal has another net under another convention: MIL-53 is `sql` with rods, `bpq` with `"single-node"` and `rna` with `"all-node"`. `parts.nets()` lists them all, together with the net of the points of extension, by which frameworks with rods are usually named (`sra` for MIL-53).
- `solvent="remove"` removes terminal neutral molecules bound to a metal atom.
- `hydrogen="add"` adds missing hydrogen atoms where the shape of a carbon atom defines their place. Without it, they are only reported.
- `ambiguous="accept"` takes the most likely arrangement of a disordered crystal. Without it, `decompose` stops with a `DecompositionError` if the file leaves the arrangement open, or if its composition does not follow from the occupancies. With it, the summary begins with what is uncertain, and `parts.doubts` lists it.
- `bonds="file"` takes the bonds that a file lists as they are, and `bonds="distances"` ignores them. By default, a bond list with bond types is used, missing bonds are filled in from interatomic distances, and a warning lists the added pairs.
- `hydrogen_bonds=True` joins molecules through their hydrogen bonds if they make up no framework otherwise.

The blocks keep the bond types listed in the file. A new bond between blocks takes the type
on both connection points if they agree. Otherwise it is single. In the original crystal,
`parts.build()` uses the labels of each copy, even if they differ between rings. When a
smaller cell for rods or sheets combines different labels, the first one stays and
`parts.warnings` says so.

Read `parts.warnings` before you use a result. `decompose` refuses a crystal with a reason when it finds no answer, for example a crystal of separate molecules.

In phosphates and dense oxides, the metal atoms are joined through single atoms in every direction, so there are no clusters, rods or sheets to cut out. Every metal atom becomes a unit then, as with `convention="ligand"`, and a warning says so. The inorganic part of such a crystal is rigid. Its ligands can only be replaced with others of about the same size.

If atoms overlap in what `build` returns, `framework.info["crystal_contact"]` is the closest contact in the crystal before any replacement. An overlap that was there before is an error of the file or disorder that it does not resolve.

A `Library` takes many files apart and collects their distinct blocks. It works in a folder, remembers which file each block came from, and resumes where it left off. A file is read again if its content, the options, or the PORMAKE version changed, and any file that cannot be read is recorded with the reason:

```python
library = pm.Library("my_blocks")
library.add(["MOF-5.cif", "IRMOF-10.cif"])
print(library.summary())
```

```text
2 files: 2 done
2 of 2 were rebuilt with all atoms in place
Nets: 2 pcu
3 distinct blocks
  N16: 2 files
  E14: 1 files
  E34: 1 files
```

Reading many crystals takes hours. Several processes can each populate their own library, and `library.merge("other_blocks")` combines them at the end.

If another option would give an answer, the error has it in `options`, for example `{"ambiguous": "accept"}`, so that a script can pass it on.

The [web page](#command-line-and-web-page) takes apart one crystal at a time under **Crystal to blocks**. It offers the options for convention, solvent, hydrogen, hydrogen bonds and ambiguous files; `block` and `bonds` need Python.

The older decomposer in `pormake.experimental` is gone; the [changelog](../CHANGELOG.md#removed) says how to change a script. If you have blocks that version 0.2 extracted from a cell with angles other than 90°, extract them again: their connection points are in the wrong place.

### 15. Partial charges

Building block files can hold partial charges, which are written to the CIF file: [example](../example/notebook/test_charged.py).

### 16. Blocks with exact symmetry

Many building blocks were cut from crystals, where the positions of atoms are known to a few hundredths of an ångström. Such a paddlewheel is not an exact square, and then a framework cannot have the full symmetry of its net. `find_symmetry` reports which point group a block has within a tolerance, and how far the farthest atom is from its ideal position. With `symmetrize=True`, `Builder` uses exactly symmetric copies of all blocks. This example determines the space group with another package (`pip install spglib`):

```python
import spglib

N153 = database.get_bb("N153")  # zinc paddlewheel
print(N153.find_symmetry(0.001).symbol)
print(N153.find_symmetry().symbol, "%.2f" % N153.find_symmetry().largest_shift)

for symmetrize in (False, True):
    MOF = builder.build_by_type(
        topology=tbo, node_bbs={0: N10, 1: N153}, symmetrize=symmetrize
    )
    atoms = MOF.atoms
    crystal = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
    print(spglib.get_spacegroup(crystal, symprec=0.01))
```

```text
C2v
D4h 0.05
Cm (8)
Fm-3m (225)
```

No atom moves by more than 0.1 Å; `symmetrize=0.05` sets another limit, up to 0.5. A block whose lower symmetry is real, such as a twisted linker or a chiral one, keeps it. The option is off by default, because symmetry is all that it improves: strain and contacts can get either better or worse.
