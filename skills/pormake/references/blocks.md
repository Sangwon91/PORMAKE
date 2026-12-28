# Blocks and nets that are used often

Blocks whose names are only numbers. `scripts/find_blocks.py` finds the others. It does not list single metal atoms (`N_octahedral_Fe`), rods, sheets and their linkers. For these use `pm.find_periodic_blocks(kind="rod")`, with `sheet` or `linker` in place of `rod`.

## Known frameworks

| Material | Net | Nodes | Linker |
| --- | --- | --- | --- |
| MOF-5 (IRMOF-1) | `pcu` | `N16` | `E14` |
| IRMOF-10 | `pcu` | `N16` | `E34` |
| UiO-66, UiO-67 | `fcu` | `N419` | `E14`, `E34` |
| HKUST-1 | `tbo` | 0: `N10`, 1: `N409` | none |
| ZIF-8 | `sod` | `N_tetrahedral_Zn` | `E_2-methylimidazolate` |
| MOF-74 (Zn) | `hcb` | rod `Zn-MOF-74` | `dobdc-ring` |
| MIL-53 (Al) | `sql` | rod `Al-MIL-53` | `E14` |
| Zn2(bdc)2(dabco) | `pm.stack()` | sheet `Zn2-bdc2` | `dabco` |
| Zn2(bdc)2(bpy) | `pm.stack()` | sheet `Zn2-bdc2` | `E_bipyridine` |
| CTF-1 | `hcb`, then layers | `N19` | `E14` |

The nodes of a net are ordered, and `topology.unique_cn` gives the number of connection points for each type.

## Nodes

| Name | What it is | Connection points |
| --- | --- | --- |
| `N16` | Zn4O cluster of MOF-5 with its carboxylates | 6 |
| `N419` | Zr6 cluster of UiO-66 with its carboxylates | 12 |
| `N409` | copper paddlewheel with its carboxylates | 4 |
| `N10` | benzene ring, from trimesic acid | 3 |
| `N19` | triazine ring | 3 |
| `N600` | tetraphenylmethane | 4 |
| `N_octahedral_Fe` | one metal atom, for linkers that end in nitrogen. Any element works | 6 |
| `N_tetrahedral_Zn` | one tetrahedral atom, for ZIFs and zeolites | 4 |

A large acid is often a core with one linker on each edge. H3BTB, the acid of MOF-177, is `N10` with `E14` on every edge.

The other coordinations are linear, trigonal, square, square_pyramidal, trigonal_bipyramidal, trigonal_prismatic,
pentagonal_bipyramidal, cubic, square_antiprismatic, tricapped_trigonal_prismatic, cuboctahedral and icosahedral, and
bischelate for a metal atom between [two chelating groups](#two-bonds-to-each-metal).

## Linkers that end in carbon

The acid is what the literature names. The block is the part between its carboxylates.

| Name | Part of | Acid |
| --- | --- | --- |
| `E14` | benzene, 1,4 | terephthalic acid, H2bdc |
| `E92` | benzene, 1,3 | isophthalic acid |
| `E34` | biphenyl | biphenyl-4,4'-dicarboxylic acid, H2bpdc |
| `E1` | terphenyl | H2tpdc |
| `E11` | naphthalene, 2,6 | 2,6-H2ndc |
| `E25` | naphthalene, 1,4 | 1,4-H2ndc |
| `E19` | C=C, trans | fumaric acid |
| `E44` | triple bond | acetylenedicarboxylic acid |
| `E2` | diphenylacetylene | |
| `E72` | aminobenzene | 2-aminoterephthalic acid |
| `E202` | thiophene, 2,5 | |
| `E228` | tetrafluorobenzene | tetrafluoroterephthalic acid |

Isomers have the same formula. The span that `find_blocks.py` prints and the bonds that `--show` prints tell them apart.

## Linkers that end in nitrogen or oxygen

`E_pyrazine`, `E_pyrimidine`, `E_bipyridine`, `E_dipyridylacetylene`, `E_dipyridylethylene`, `E_dipyridylethane`, `E_dipyridylbenzene`,
`E_imidazolate`, `E_2-methylimidazolate`, `E_2-nitroimidazolate`, `E_benzimidazolate`, `E_dichloroimidazolate`, `E_oxide`.
They belong on metal atoms. The pyridines, from `E_pyrazine` to `E_dipyridylbenzene`, except `E_pyrimidine`, can also pillar sheets such as `Zn2-bdc2`. `E_carboxylic_acid_pair` and `E_primary_amide_pair` are two groups that hold each other by
hydrogen bonds, and end in carbon.

## Two bonds to each metal

`E_oxalate`, `E_dioxidobenzoquinone` (DHBQ), `E_fluoranilate`, `E_chloranilate`
and `E_bromanilate` hold each metal with two oxygen atoms. `E_bipyrimidine`
uses two nitrogen atoms. Use exposed metal atoms. A carboxylate cluster
such as `N16` already has oxygen atoms around its metal.

For a crystal with a chelating oxalate, try
`parts.replace({"E_oxalate": database.get_bb("E_chloranilate")}).build()`.
Check `pm.find_doubts` and the charge balance. Bipyrimidine is neutral.

For a conducting layer on `hcb`, put `N_hexaiminotriphenylene` (HITP) or
`N_hexaiminobenzene` (HIB) on the nodes and `N_bischelate_Ni` on the edges.
Other nodes are `N_hexaoxidotriphenylene` (HHTP), `N_hexaoxidobenzene` (HHB)
and `N_hexathiolatotriphenylene` (HTTP). Change the element in
`N_bischelate_Cu` to choose another metal. It has two connection points and four bonds.
`N_square_Cu` has four connection points for four different neighbors.
