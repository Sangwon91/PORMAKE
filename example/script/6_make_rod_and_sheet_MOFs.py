# %%
import pormake as pm
from pormake.blocks.periodic_block import PeriodicBlock, cut_blocks
from pormake.blocks.periodic_index import load_periodic_block
from pormake.rods_sheets.periodic_builder import PeriodicBuilder, stack

database = pm.Database()
builder = PeriodicBuilder()

# %%
# MOF-74: parallel rods on the honeycomb layer net. The rods run along the
# third cell vector, and one edge of the net holds all linkers between two
# neighboring rods. hcb and sql are downloaded from RCSR on first use.
hcb = database.get_topology("hcb")
rod = load_periodic_block("Zn-MOF-74")
rod.view()

MOF_74 = builder.build_by_type(
    topology=hcb,
    node_bbs={0: rod},
    edge_bbs={(0, 0): load_periodic_block("dobdc-ring")},
)
MOF_74.write_cif("MOF-74.cif")
MOF_74.view()

# %%
# A longer version, as in the IRMOF-74 series: the arms of this rod end in a
# ring each, and any linker of the database fits in between.
long_rod = load_periodic_block("Zn-IRMOF-74")
IRMOF_74 = builder.build_by_type(
    hcb, {0: long_rod}, {(0, 0): database.get_bb("E14")}
)
IRMOF_74.write_cif("IRMOF-74.cif")

# How well the blocks fit: largest gap (angstrom) and bend (degrees) between
# them, and the closest contact relative to the van der Waals distance.
for key in ("max_gap", "max_bend", "min_contact"):
    print(key, IRMOF_74.info[key])

# %%
# MIL-53: rods with four neighbors on the square net.
sql = database.get_topology("sql")
MIL_53 = builder.build_by_type(
    sql,
    {0: load_periodic_block("Al-MIL-53")},
    {(0, 0): load_periodic_block("phenylene")},
)
MIL_53.write_cif("MIL-53.cif")

# %%
# A pillared-layer MOF: a stack of sheets. Without a linker, blocks are bonded
# directly.
pillared = builder.build_by_type(
    stack(),
    {0: load_periodic_block("Zn2-bdc2")},
    {(0, 0): load_periodic_block("dabco")},
)
pillared.write_cif("Zn2-bdc2-dabco.cif")

# %%
# Rods often fit together in more than one way. build() returns the best fit
# and says so if another one is as good; build_all() returns every arrangement.
# Which one is the crystal? The rods of this material all have the same hand,
# and mirror=False excludes the arrangement with both.
dobpdc = load_periodic_block("Zn-dobpdc")
bbs = [dobpdc if i in hcb.node_indices else None for i in range(hcb.n_slots)]
for framework in builder.build_all(hcb, bbs):
    print(framework.atoms.cell.lengths(), framework.info["mirrored"])

one_hand = builder.build(hcb, bbs, mirror=False)
one_hand.write_cif("Zn-dobpdc.cif")

# %%
# Own rods, sheets and linkers are cut out of a crystal. Here the bonds between
# the carbon atoms of ring and carboxylate are found by their length.
crystal = MIL_53.atoms
symbols = crystal.get_chemical_symbols()
cuts = [
    (i, j)
    for i, j in MIL_53.bonds.tolist()
    if symbols[i] == symbols[j] == "C"
    and crystal.get_distance(i, j, mic=True) > 1.45
]
units = cut_blocks(crystal, cuts)
own_rod = next(unit for unit in units if isinstance(unit, PeriodicBlock))
own_linker = next(unit for unit in units if isinstance(unit, pm.BuildingBlock))
own_rod.write("my-rod.xyz")

again = builder.build_by_type(
    sql, {0: PeriodicBlock("my-rod.xyz")}, {(0, 0): own_linker}
)
print(crystal.cell.lengths(), again.atoms.cell.lengths())
