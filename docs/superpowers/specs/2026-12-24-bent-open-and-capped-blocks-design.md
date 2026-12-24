# Design: bent linkers, open ends and caps

Date: 2026-12-24. The owner asked which porous crystals PORMAKE cannot make, and to add what
is missing. Trials showed three gaps that a small number of general rules closes.

| What | Today | Reason |
| --- | --- | --- |
| Zeolitic imidazolates, zeolites, other bent linkers | cell of ZIF-8 16.36 Å instead of 16.90, angles at Zn 96 to 127 degrees | the scaler puts every linker on the straight line between two nodes; the bend goes into the nodes |
| Hydrogen-bonded frameworks | work, if the block is the pair of acids with its hydrogen bonds | nobody knows it, no block is there |
| Missing linkers and clusters | work, with a block `X-H ... H-X` of the right length | the block has to be made by hand; a cap on one side only is refused |
| Cages and other molecules whose packing is known | refused | every `X` needs an atom |

What stays out: structures that nobody knows (prediction of a packing) and amorphous ones.

## 1. Settling: a last step that moves whole blocks

After the present pipeline, all blocks are placed and joined. A last step moves and turns
every block as a rigid body, together with the cell, until the joints are as good as they can
be.

For a joint between anchor `a` with its point `Xa` and anchor `b` with `Xb`, the blocks ask
for the same thing from both sides: `Xa` and `Xb` coincide, and the directions `a -> Xa` and
`b -> Xb` are opposite. So the misfit of a joint is its gap and its bend. Added are the
preferred twist, which `twist.py` defines, and the overlap of atoms, which `contacts.py`
defines. The weights are those that the finite and the periodic builder use already.

- A structure without misfit (MOF-5) does not change. The result is taken only if it is better.
- The net, the bonds and their images do not change, nor the hand of a block.
- A bent linker leaves open to which side it points, and the nodes turn along with it. So there
  are several minima: the search starts from several defined positions and takes the best.
  It is reproducible, and independent of the numbering and of rounding.
- If the net allows a symmetric solution of the same quality, that one is preferred.
- The cost grows about in proportion to the number of blocks.

It is a module of its own with a function that knows blocks, joints and a cell, but no
topology and no builder. `Builder.build` calls it; an option switches it off, and
`optimize_orientation=False` does, too. `info` says what it did.

How to know that it is right: real crystals. ZIF-8 (COD 7249359, 16.902 Å), qtz-Zn(mIm)2 and
other imidazolates; silica as sodalite, faujasite, LTA, chabazite, MFI, quartz and
cristobalite. The aim is cell lengths within 2 %, angles at the tetrahedral atoms within 3
degrees of the crystal, bonds within 0.02 Å. HKUST-1 becomes cubic. No structure of the usual
comparison gets worse.

## 2. Open ends

An `X` that no atom of its block is bonded to is an *open end*: the block touches its neighbor
there and no bond is made.

| Meets | Result |
| --- | --- |
| open and open | no bond. The distance is kept |
| open and bonded | the atom of the other block stays without a partner. A warning says so |

A block may consist of open ends only. As a linker it is a distance, as a node a vacancy.
Edges are turned so that open ends meet open ends where possible.

Contacts between atoms of the same placed block are the business of whoever made the block. The
builder does not report them as overlap, or every hydrogen bond would be one.

## 3. Caps

`pormake.capping`:

```python
cap_ends(linker, cap="H", ends=None)   # X-H ... H-X with the length of the linker;
                                       # ends=(0,) caps one side and leaves the other open
vacancy(node)                          # the node block with open ends only
remove_linkers(topology, bbs, slots, cap="H")   # new list of blocks
remove_nodes(topology, bbs, slots, cap="H")     # the node and its linkers, neighbors capped
```

`cap` is the symbol of one atom or a building block with one connection point, such as a
methyl or a water molecule. Lengths of the new bonds follow the convention of all blocks.
The web page offers "Remove and cap" for a slot.

## 4. New blocks

Names start with `N` or `E` as before, so that scripts that sort by the first letter go on
working, and say what the block is.

- Hydrogen-bonded pairs as linkers: carboxylic acids, amides, and the pair of
  diaminotriazines, each from published crystals or standard geometry with a source.
- Tetrahedral nodes for imidazolates and zeolites: Zn, Co, Cd; Si, Al, P, Ge, B. Their
  connection points give the usual length of the bond to N or O.
- Bent linkers: imidazolate, 2-methyl-, 2-nitro- and benzimidazolate, and O with 145 degrees,
  unless they are there already.
