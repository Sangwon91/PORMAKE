"""Whoever uses the web page instead of Python must not miss anything.

The public functions and their options are collected from the package itself.
Each has to be found in one of two tables: with the control of the page that
offers it, or with the reason why the page does not need it.
"""

import importlib
import inspect
import pkgutil
import re
from importlib.resources import files

import pytest

import pormake as pm
from pormake import cli
from pormake.web.app import Application

#: Folders whose modules a script may import. The others offer what they have
#: themselves.
FOLDERS = (
    "platform",
    "nets",
    "blocks",
    "database",
    "assembly",
    "rods_sheets",
    "packing",
    "ranking",
)

#: Modules that nobody has to import to build a structure.
INTERNAL_MODULES = {
    "partners": "keeps the cut bonds on blocks from a crystal",
    "bond_checks": "warns about slips in the files of blocks",
    "block_defects": "refuses blocks that nothing can be built with",
    "bond_lengths": "says which bonds between blocks need a warning",
    "bond_partners": "compares bonds with the cuts in the source blocks",
    "partner_orders": "orients blocks using cut bonds for Builder",
    "__main__": "starts the command line",
    "ase_values": "says which types the cells and symbols of ASE have",
    "block_framework": "turns nets of blocks into a Framework",
    "block_file": "reads and writes files for BuildingBlock",
    "several_bonds": "pairs atoms behind the connection points",
    "block_symmetry": "finds the point group of a block for BuildingBlock",
    "atom_symmetry": "finds the operations of placed atoms for methyl_symmetry",
    "block_net": "solves nets of blocks for PeriodicBuilder and Decomposition",
    "bounded": "limits the time and memory of tasks for Library and the page",
    "choice": "finds the best turns of all nodes together for Builder",
    "cif": "writes the files behind every write_cif",
    "cli": "the command line",
    "common_period": "stretches rods and sheets for PeriodicBuilder",
    "compat": "addresses and helpers for scripts written for 0.2",
    "connectivity": "finds the edges of a net for Topology",
    "contacts": "judges overlaps for the builders",
    "expanded_net": "the unit cell of a net, and what is counted in it",
    "fits": "finds the ways to put a block on a slot for Builder",
    "input_checks": "refuses what no function can work with",
    "graph_isomorphism": "compares nets for net_identity",
    "equilibrium": "puts vertices between their neighbors for graph_isomorphism",
    "graph_walk": "follows the edges of two nets for graph_isomorphism",
    "edge_matching": "checks for net_identity that two nets are the same",
    "graph_placement": "draws nets for net_identity",
    "edge_cells": "puts linkers next to the nodes of the net",
    "edge_ends": "resolves the ends of edges for the builders",
    "equivalence": "turns linkers alike for Builder",
    "joint_types": "restores bond types when the builders join two blocks",
    "joint_net": "describes the net of the joints for settling",
    "joint_symmetry": "finds what the joints allow for settling",
    "layers": "stacks layers for Builder",
    "log": "messages in the terminal; the page shows warnings by itself",
    "metals": "tells metals from other elements",
    "methyl": "turns methyl groups out of the way for Builder",
    "methyl_symmetry": "turns equivalent methyl groups alike for Builder",
    "missing_edges": "finds edges that a source leaves out",
    "neighbor_list": "holds the neighbors of a slot for Topology",
    "net": "data that the readers of nets return",
    "net_slots": "what Topology says about its slots",
    "net_symmetry": "keeps the groups of a net for Builder",
    "operations": "groups of symmetry operations for subgroups and settling",
    "group_names": "names the groups that subgroups and settling report",
    "orientation": "chooses the turns of nodes for Builder",
    "owners": "finds the slots of atoms for Framework.atom_slots",
    "periodic_graph": "nets as net_identity compares them",
    "time_limit": "ends the search of Decomposition.verify in time",
    "poses": "turns rods and sheets for PeriodicBuilder",
    "unit_cell": "applies a space group to the nodes and edges of a net",
    "wiring": "chooses the bonds of mixed nets for PeriodicBuilder",
    "sites": "holds the connection points of a block for PeriodicBuilder",
    "periodic_joints": "joins rods and sheets for PeriodicBuilder",
    "rcsr_format": "reads the files of RCSR for Database",
    "repeats": "finds the periods of rods and sheets for PeriodicBuilder",
    "regular_nodes": "finds regular turns of nodes for Builder",
    "rigid_blocks": "moves blocks as rigid bodies for settling",
    "resting_blocks": "keeps the blocks of a crystal at rest for Design",
    "changed_net": "lets a crystal follow its new blocks for Design",
    "new_block_starts": "finds where new blocks settle for changed_net",
    "settling": "lets blocks settle for Builder",
    "space_groups": "lists symmetry operations for Topology",
    "strands": "keeps nets linked as they are for settling",
    "twist": "rates the twist of joints for Builder",
    "laying_linkers": "lays linkers on edges for Builder",
    "linker_states": "knows what linkers touch for equivalence",
    "linker_images": "maps linkers onto each other for equivalence",
    "methyl_choice": "chooses the turns of methyl groups for methyl_symmetry",
    "moving_vectors": "follows vectors of blocks for rigid_blocks",
    "atom_pairs": "lists atoms that may overlap for rigid_blocks",
    "relaxation": "finds the least strain for rigid_blocks",
    "block_periods": "follows the bonds of rods and sheets for rigid_blocks",
    "group_elements": "multiplies symmetry operations for joint_symmetry",
    "block_images": "compares blocks with their images for joint_symmetry",
    "candidates": "compares arrangements for settling",
    "leaning_linkers": "tries the sides of bent linkers for settling",
    "typed_blocks": "gives every slot its block for Builder",
    "build_input": "checks what Builder is given",
    "task": "what stays the same while Builder runs",
    "open_ends": "turns linkers with one end for Builder",
    "located_nodes": "asks the Locator for all nodes for Builder",
    "draft": "a structure that Builder is not done with",
    "assembling": "puts placed blocks together for Builder",
    "alike": "makes equivalent linkers alike for Builder",
    "arranging": "compares the turns of nodes for Builder",
    "mirroring": "decides on mirror images for Builder",
    "settled_draft": "lets a whole structure settle for Builder",
    "cells": "tries larger cells for Builder",
    "exchange": "puts caps and vacancies in place for Builder",
    "report": "writes the info and the warnings of Builder",
    "whole_framework": "finds what is cut off by draw_blocks and remove_blocks",
    "cap_places": "finds room for caps for remove_blocks and remove_nodes",
    "copying": "copies a part of a framework for packing",
    "pieces": "takes a framework apart for packing",
    "surroundings": "measures the room between pieces for packing",
    "stacked_layers": "finds and moves layers for packing",
    "interpenetration": "finds room for further nets for packing",
    "given_time": "ends the search of PeriodicBuilder in time",
    "parallel_task": "prepares parallel rods and sheets for PeriodicBuilder",
    "joint_doubts": "words the warnings of PeriodicBuilder",
    "joint_lengths": "knows how long bonds are for PeriodicBuilder",
    "layouts": "places rods and sheets in a cell for PeriodicBuilder",
    "copies": "finds equal arrangements for PeriodicBuilder",
    "refinement": "fits rods, sheets and linkers for PeriodicBuilder",
    "combining": "combines the turns of all rods for PeriodicBuilder",
    "small_cell": "goes to the smallest cell for PeriodicBuilder",
    "placed_blocks": "puts rods and sheets in their slots for PeriodicBuilder",
    "junctions": "measures the bonds of rods and sheets for PeriodicBuilder",
    "fusing": "merges rods, sheets and linkers for PeriodicBuilder",
    "making_room": "turns linkers out of the way for PeriodicBuilder",
    "arrangements": "lists all arrangements for PeriodicBuilder",
    "overlays": "lays linkers onto connection points for PeriodicBuilder",
    "pairings": "pairs up connection points for PeriodicBuilder",
    "larger_cells": "tries larger cells for PeriodicBuilder",
    "shared": "remembers joints for PeriodicBuilder",
    "parallel_framework": "makes the Framework for PeriodicBuilder",
    "small_net": "chooses the cell of a mixed net for PeriodicBuilder",
    "mixed_arrangement": "makes the Framework of a mixed net",
    "arranger": "joins the blocks of a mixed net for PeriodicBuilder",
    "along_rods": "joins blocks to parallel rods for PeriodicBuilder",
    "on_strands": "lays rods on strands for PeriodicBuilder",
    "rod_neighbors": "joins finite blocks to several rods for PeriodicBuilder",
    "rod_patterns": "finds bonds that fit one rod together for rod_neighbors",
    "web": "the page itself",
    "version": "knows the version of the package for the command and Library",
}

#: What the page offers: the id of a control, a part of its interface, or an
#: option of the command that starts it.
ON_PAGE = {
    "Builder.build": "#build",
    "Builder.build(accuracy)": "#accuracy",
    "Builder.build(gap)": "#gap",
    "Builder.build(max_enlarged_atoms)": "#enlarge",
    "Builder.build(mirror)": "#mirror",
    "Builder.build(optimize_orientation)": "#optimize",
    "Builder.build(permutations)": "#turn",
    "Builder.build(settle)": "#settle",
    "Builder.build(symmetrize)": "#symmetrize",
    "Builder.build_by_type": "#build",
    "Builder.build_by_type(edge_bbs)": "#edge-types",
    "Builder.make_bbs_by_type": "#node-types",
    "Builder.make_bbs_by_type(edge_bbs)": "#edge-types",
    "BuildingBlock": "#upload",
    "BuildingBlock.make_chiral_building_block": "#mirror-image",
    "BuildingBlock.view": "#viewer",
    "BuildingBlock.write": "#block-xyz",
    "BuildingBlock.write_cif": "#block-cif",
    "Database": "#net",
    "Database(bb_dir)": "pormake web --building-blocks",
    "Database(topo_dir)": "pormake web --nets",
    "Database.get_building_block": "#blocks",
    "Database.get_topology": "#net",
    "Database.find_topologies": "#find-nets",
    "Database.find_topologies(periodicity)": "#wanted-periodicity",
    "NetSummary": "#found-nets",
    "Database.get_topology(copies)": "#copies",
    "Database.update_topologies": "#update",
    "Decomposition": "#drop",
    "Decomposition.build": "#rebuild-start",
    "Decomposition.find": "#found-units",
    "Decomposition.nets": "#other-nets",
    "Decomposition.rank_blocks": "/api/decompositions/ranking",
    "Decomposition.rank_blocks(blocks)": "#upload",
    "Decomposition.replace": "#rebuild",
    "Decomposition.summary": "#apart-details",
    "Decomposition.verify": "#proof",
    "Decomposition.verify(seconds)": "#more-time",
    "Decomposition.write": "#save-parts",
    "Design": "#rebuild",
    "Design.build": "#rebuild-start",
    "Design.build(framework)": "#rebuild-framework",
    "Design.build(net)": "#rebuild-net",
    "Design.rank_blocks": "/api/decompositions/ranking",
    "Design.rank_blocks(blocks)": "#upload",
    "Design.rank_blocks_in_steps": "/api/decompositions/ranking",
    "Design.rank_blocks_in_steps(blocks)": "#upload",
    "Design.replace": "#rebuild",
    "Framework.view": "#viewer",
    "Framework.write_cif": "#download",
    "Locator.calculate_rmsd": "/api/topologies/fits",
    "Locator.calculate_rmsds": "/api/topologies/fits",
    "PeriodicBlock": "#upload",
    "PeriodicBlock.view": "#viewer",
    "PeriodicBlock.write": "#block-xyz",
    "PeriodicBuilder.build": "#build",
    "PeriodicBuilder.build(max_enlarged_atoms)": "#enlarge",
    "PeriodicBuilder.build(mirror)": "#mirror",
    "PeriodicBuilder.build_all": "#arrangement-rows",
    "PeriodicBuilder.build_all(max_enlarged_atoms)": "#enlarge",
    "PeriodicBuilder.build_all(mirror)": "#mirror",
    "PeriodicBuilder.build_by_type": "#build",
    "PeriodicBuilder.build_by_type(edge_bbs)": "#edge-types",
    "RcsrClient(offline)": "pormake web --offline",
    "RcsrClient.update": "#update",
    "Topology": "#net-file",
    "Topology(copies)": "#copies",
    "Topology.__mul__": "#cells",
    "Topology.describe": "#net-slots",
    "Topology.describe(slot_info)": "#net-slots",
    "Topology.describe(symmetry_edge_type)": "#edge-types",
    "Topology.from_net": "#entry",
    "Topology.from_net(copies)": "#copies",
    "Topology.view": "#viewer",
    "Topology.write_cgd": "#net-cgd",
    "Topology.write_cif": "#net-cif",
    "Topology.write_cif(scale)": "#net-scale",
    "Topology.write_cif(with_edge_atoms)": "#net-edge-atoms",
    "cap_ends(cap)": "#cap",
    "cap_ends(metal_cap)": "#metal-cap",
    "cut_blocks": "#cut",
    "decompose": "#crystal-open",
    "decompose(ambiguous)": "#ambiguous",
    "decompose(convention)": "#convention",
    "decompose(hydrogen)": "#hydrogen",
    "decompose(hydrogen_bonds)": "#hydrogen-bonds",
    "decompose(solvent)": "#solvent",
    "find_bonds": "#bond-kinds",
    "find_periodic_blocks": "#blocks",
    "find_periodic_blocks(kind)": "#blocks",
    "find_periodic_blocks(linker)": "#filter",
    "find_periodic_blocks(metals)": "#filter",
    "find_periodic_blocks(n_connection_points)": "#blocks",
    "find_periodic_blocks(net)": "#blocks",
    "PeriodicBlockEntry.goes_with": "#blocks",
    "PeriodicBlockEntry.goes_with(linker)": "#filter",
    "PeriodicBlockEntry.goes_with(net)": "#blocks",
    "find_strands": "#strand",
    "find_strands(node_types)": "#strand",
    "find_strands(periodicity)": "#strand",
    "list_strands": "#strand",
    "list_strands(periodicity)": "#strand",
    "StrandChoice": "#strand",
    "find_doubts": "#warnings",
    "describe_carbon_on_metals": "#warnings",
    "identify": "#net-identity",
    "interpenetrate": "#pack-nets",
    "interpenetrate(copies)": "#nets",
    "interpenetrate(inverted)": "#inverted",
    "load_periodic_block": "#blocks",
    "lower_symmetry": "#subgroups",
    "make_supercell": "#more-cells",
    "max_interpenetration": "#room",
    "MostCopies": "#room",
    "maximal_subgroups": "#subgroups",
    "parse_cgd": "#net-text",
    "periodic_block_names": "#blocks",
    "single_atom": "#atom",
    "rank_nets": "#blocks-wanted",
    "rank_nets(linker)": "#linker-wanted",
    "rank_nets(periodicity)": "#wanted-periodicity",
    "NetFit": "#found-nets",
    "read_cgd_nets": "#net-file",
    "draw_blocks": "#lack-amount",
    "draw_blocks(seed)": "#lack-seed",
    "draw_linkers": "#draw",
    "draw_linkers(seed)": "#seed",
    "draw_nodes": "#draw-type",
    "draw_nodes(seed)": "#seed",
    "remove_blocks": "#lack-one",
    "remove_blocks(cap)": "#lack-cap",
    "remove_blocks(metal_cap)": "#lack-metal-cap",
    "remove_linkers": "#draw",
    "remove_linkers(cap)": "#cap",
    "remove_linkers(metal_cap)": "#metal-cap",
    "remove_nodes": "#take-out",
    "remove_nodes(cap)": "#cap",
    "remove_nodes(metal_cap)": "#metal-cap",
    "stack": "#net",
    "stack_layers": "#stackings",
    "stack_layers(direction)": "#direction",
    "stack_layers(slip)": "#slip",
    "stack_layers(spacing)": "#spacing",
    "stack(n_sheets)": "#sheets",
    "to_p1": "#subgroups",
}

_OWN_OBJECTS = "takes an object that somebody programs; that needs Python"
_PART_OF_BUILD = "a step of the build, which the page runs as a whole"
_PART_OF_SEARCH = "a step of Database.find_topologies"
_ANOTHER_NAME = "an older name for the same thing"
_CHECK = "a check that loading or building runs by itself"
_HAS_A_LIMIT = "the page stops a build that takes too long by itself"
_WRAPPED = "the CIF file holds the atoms inside the cell either way"
_BY_OPTION = "an option of the page does it for all blocks of a structure"
_WHY_REMOVED = "the error about an unknown name says why a block is gone"
_FOR_PROGRAMS = "gives a program the data that the page shows"
_HOW_MANY_NETS = "more of them would take the page minutes"
_HOW_MANY_BLOCKS = "the best of the others can be built one by one"
_COLLECTS = "goes through many files for hours, in a folder that it keeps"
_OF_GRAPHS = "for graphs that a program makes; the page has nets with a file"
_WITHOUT_NETWORK = "for programs without network; the page downloads the files"

#: What the page leaves out, with the reason.
NOT_NEEDED = {
    "build_on_net": "PeriodicBuilder calls it",
    "build_on_net(mirror)": "PeriodicBuilder calls it",
    "build_on_net(seconds)": "PeriodicBuilder calls it",
    "build_on_net(wrap)": "PeriodicBuilder calls it",
    "is_mixed": "PeriodicBuilder calls it",
    "try_groups": "PeriodicBuilder calls it",
    "check_blocks": "rank_nets calls it",
    "check_block": _CHECK,
    "check_database": _CHECK,
    "check_framework": _CHECK,
    "check_normalization": _CHECK,
    "check_topology": _CHECK,
    "BlockFit": "one line of the list of blocks that suit a place",
    "Decomposition.rank_blocks(n_built)": _HOW_MANY_BLOCKS,
    "Design.rank_blocks(n_built)": _HOW_MANY_BLOCKS,
    "Design.rank_blocks_in_steps(n_built)": _HOW_MANY_BLOCKS,
    "rank_nets(database)": "the page has one database",
    "rank_nets(max_slots)": _HOW_MANY_NETS,
    "rank_nets(n_built)": _HOW_MANY_NETS,
    "rank_nets(n_stretched)": _HOW_MANY_NETS,
    "default_database": "nets are named with it unless another one is given",
    "Builder": "the page has one",
    "Builder(locator)": _OWN_OBJECTS,
    "Builder(scaler)": _OWN_OBJECTS,
    "Builder.build(wrap)": _WRAPPED,
    "BuildingBlock(local_structure_func)": _OWN_OBJECTS,
    "BuildingBlock.calculate_bonds": "done while a file is read",
    "BuildingBlock.check_bonds": _CHECK,
    "BuildingBlock.copy": _FOR_PROGRAMS,
    "BuildingBlock.find_symmetry": _BY_OPTION,
    "BuildingBlock.find_symmetry(max_shift)": _BY_OPTION,
    "BuildingBlock.from_atoms": "an added file gives the same block",
    "BuildingBlock.from_atoms(bond_types)": "an added file lists them",
    "BuildingBlock.from_atoms(joint_bonds)": "an added file marks its bonds",
    "BuildingBlock.from_atoms(bonds)": "an added file lists them",
    "BuildingBlock.local_structure": _FOR_PROGRAMS,
    "BuildingBlock.set_centroid": "builders place the blocks",
    "BuildingBlock.symmetrized": _BY_OPTION,
    "BuildingBlock.symmetrized(max_shift)": _BY_OPTION,
    "BuildingBlock.transformed": _PART_OF_BUILD,
    "BuildingBlock.transformed(shift)": _PART_OF_BUILD,
    "Database(download)": "pormake web --offline forbids the same downloads",
    "Database.get_bb": _ANOTHER_NAME,
    "Database.get_topo": _ANOTHER_NAME,
    "Database.get_topo(copies)": _ANOTHER_NAME,
    "Database.serialize": "does nothing since version 1.0",
    "Framework": "the result of a build",
    "Framework(wrap)": _WRAPPED,
    "Framework(bond_images)": "the result of a build",
    "Framework.wrap": _WRAPPED,
    "LocalStructure": "the directions of the neighbors, which the view shows",
    "LocalStructure(normalization_func)": _OWN_OBJECTS,
    "LocalStructure.normalize_positions": _PART_OF_BUILD,
    "LocalStructure.view": "the net and the blocks show the same directions",
    "LocalStructure.view(show_origin)": "the net and the blocks show the same",
    "LocalStructure.write_cif": "the files of the net and the blocks hold it",
    "Locator": _PART_OF_BUILD,
    "Locator.calculate_rmsd(max_n_slices)": "accuracy sets it for a build",
    "Locator.calculate_rmsds(max_n_slices)": "accuracy sets it for a build",
    "Locator.locate": _PART_OF_BUILD,
    "Locator.locate(max_n_slices)": _PART_OF_BUILD,
    "Locator.locate_with_permutation": _PART_OF_BUILD,
    "find_best_orientation": _PART_OF_BUILD,
    "find_best_permutation": _PART_OF_BUILD,
    "find_stand_ins": _PART_OF_BUILD,
    "find_stereocenters": _PART_OF_BUILD,
    "find_stereocenters(joint_bonds)": _PART_OF_BUILD,
    "is_periodic_file": "Database.get_building_block calls it",
    "PeriodicBlock.coincides_with": _FOR_PROGRAMS,
    "PeriodicBlock.copy": _FOR_PROGRAMS,
    "PeriodicBlockEntry": _FOR_PROGRAMS,
    "PeriodicBlockEntry.load": _FOR_PROGRAMS,
    "RemovedBlock": _WHY_REMOVED,
    "removed_blocks": _WHY_REMOVED,
    "why_removed": _WHY_REMOVED,
    "PeriodicBlock.find_anchors": _PART_OF_BUILD,
    "PeriodicBlock.fitted": _PART_OF_BUILD,
    "PeriodicBlock.from_atoms": "an added file gives the same block",
    "PeriodicBlock.from_atoms(bond_images)": "XYZ files use the nearest images. Decomposition keeps the crystal images automatically.",
    "PeriodicBlock.from_atoms(bond_types)": "an added file lists them",
    "PeriodicBlock.from_atoms(bonds)": "an added file lists them",
    "PeriodicBlock.from_atoms(may_be_open)": _PART_OF_BUILD,
    "PeriodicBlock.from_atoms(as_it_lies)": "a step of remove_blocks",
    "PeriodicBlock.transformed": _PART_OF_BUILD,
    "PeriodicBlock.transformed(shift)": _PART_OF_BUILD,
    "PeriodicBuilder": "the page has one",
    "PeriodicBuilder.build(wrap)": _WRAPPED,
    "PeriodicBuilder.build(seconds)": _HAS_A_LIMIT,
    "PeriodicBuilder.build_all(seconds)": _HAS_A_LIMIT,
    "PeriodicBuilder.build_all(wrap)": _WRAPPED,
    "from_name": "Database.get_building_block calls it",
    "single_atom(arm)": "an added file can have any distance",
    "usual_arm": "single_atom calls it",
    "nearest": _PART_OF_BUILD,
    "rotation": _PART_OF_BUILD,
    "sheet_symmetries": _PART_OF_BUILD,
    "RcsrClient": "Database has one",
    "RcsrClient(cache_dir)": "PORMAKE_CACHE_DIR sets it for the page, too",
    "RcsrClient(files)": _WITHOUT_NETWORK,
    "Database(rcsr_files)": _WITHOUT_NETWORK,
    "Database(repaired)": "for scripts that repeat an old result",
    "RcsrClient.get": "Database calls it",
    "NetFiles": _PART_OF_SEARCH,
    "NetFiles.descriptions": _PART_OF_SEARCH,
    "search": _PART_OF_SEARCH,
    "search(periodicity)": _PART_OF_SEARCH,
    "explain": "the message for a name that does not exist",
    "RcsrClient.descriptions": "Database calls it",
    "RcsrClient.descriptions(periodicity)": "Database calls it",
    "RcsrClient.names": "Database calls it",
    "RcsrClient.names(periodicity)": "the page offers all of them",
    "draw_linkers(without)": "follows from what is taken out by hand",
    "draw_nodes(without)": "follows from what is taken out by hand",
    "draw_blocks(without)": "follows from what is taken out by hand",
    "draw_among_blocks": "a step of draw_blocks",
    "draw_among_blocks(without)": "a step of draw_blocks",
    "draw_among_nodes": "a step of draw_nodes",
    "Drawn": "a step of draw_blocks and draw_nodes",
    "names_on": "a step of draw_blocks",
    "count_wanted": "a step of draw_blocks and draw_nodes",
    "in_a_row": "a step of draw_blocks and draw_nodes",
    "linkers_by_type": "a step of draw_linkers",
    "linkers_by_type(without)": "follows from what is taken out by hand",
    "as_block": "a step of remove_linkers and remove_blocks",
    "is_at_metal": "a step of remove_nodes and remove_blocks",
    "warn_of_hydrides": "a step of remove_nodes and remove_blocks",
    "measure_contact": _PART_OF_BUILD,
    "describe_overlap": _PART_OF_BUILD,
    "cap_ends": "a step of remove_linkers and remove_nodes",
    "cap_ends(ends)": "follows from what is taken out",
    "cap_ends(metal_ends)": "follows from the atoms beside what is taken out",
    "Caps": "a block remembers its caps in it",
    "Caps.mirrored": "a step of BuildingBlock.make_chiral_building_block",
    "Caps.repeated": "a step of PeriodicBlock.fitted",
    "number_caps": "a step of BuildingBlock.parts",
    "suit_caps": "a step of the builders",
    "suit_caps(ends)": "a step of the builders",
    "vacancy": "a step of remove_nodes",
    "whole_rods": "a step of remove_nodes",
    "find_refusal": "a step of remove_nodes",
    "is_gone": "a step of remove_nodes",
    "cut_blocks(names)": "the page names the blocks that somebody keeps",
    "did_you_mean": "part of the messages",
    "Scaler": _PART_OF_BUILD,
    "Scaler(length_weight)": _OWN_OBJECTS,
    "Scaler.collect_spokes": _PART_OF_BUILD,
    "Scaler.scale": _PART_OF_BUILD,
    "Scaler.scale(return_result)": _PART_OF_BUILD,
    "SymmetryReduction": "an entry in the list of subgroups",
    "Certainty": "part of the answer of identify",
    "Correspondence": _OF_GRAPHS,
    "NetIdentity": "the answer of identify",
    "SlotMap": _OF_GRAPHS,
    "file_key": "makes the index of the bundled nets",
    "fingerprint": "makes the index of the bundled nets",
    "format_cgd": "Topology.write_cgd calls it",
    "graph_from_topology": "a step of identify",
    "identify_as": "names the net of a stack of sheets",
    "is_net": "a step of Decomposition.verify",
    "is_net(nets)": "a step of Decomposition.verify",
    "identify(cell)": _OF_GRAPHS,
    "identify(nets)": "the page compares with all nets that it offers",
    "identify(positions)": _OF_GRAPHS,
    "topology_from_graph": _OF_GRAPHS,
    "topology_from_graph(cell)": _OF_GRAPHS,
    "topology_from_graph(name)": _OF_GRAPHS,
    "topology_from_graph(positions)": _OF_GRAPHS,
    "Topology(local_structure_func)": _OWN_OBJECTS,
    "Topology.calculate_properties": "done while a net is read",
    "Topology.check_coordination_numbers": _CHECK,
    "Topology.check_edge_zerosum": _CHECK,
    "Topology.check_validity": _CHECK,
    "Topology.copy": _FOR_PROGRAMS,
    "Topology.describe(file)": "the page shows it instead of printing it",
    "Topology.from_net(local_structure_func)": _OWN_OBJECTS,
    "Topology.get_edge_ends": _FOR_PROGRAMS,
    "Topology.get_edge_length": _FOR_PROGRAMS,
    "Topology.get_edge_type": _FOR_PROGRAMS,
    "Topology.get_neighbor_indices": _FOR_PROGRAMS,
    "Topology.get_node_type": _FOR_PROGRAMS,
    "Topology.local_structure": _FOR_PROGRAMS,
    "Topology.update_properties": "done while a net is read",
    "Topology.view(show_edge_centers)": "a click on an edge names its slot",
    "parse_cgd(source)": "only changes the messages",
    "has_slip": _FOR_PROGRAMS,
    "layers_per_cell": _FOR_PROGRAMS,
    "interpenetrate(shift)": "places nets by hand; the page finds the most room",
    "max_interpenetration(limit)": "no net on the page has room for more",
    "Decomposition.as_dict": _FOR_PROGRAMS,
    "Library": _COLLECTS,
    "Library.add": _COLLECTS,
    "Library.add(again)": _COLLECTS,
    "Library.add(gigabytes)": _COLLECTS,
    "Library.add(seconds)": _COLLECTS,
    "Library.add(verify)": _COLLECTS,
    "Library.merge": _COLLECTS,
    "Library.summary": _COLLECTS,
    "bond_images_of": "the CIF file says which images are bonded",
    "decompose(block)": "the page reads the first structure of a file and says so",
    "decompose(bonds)": "the page takes the bonds of a file whenever Python does",
    "decompose(database)": "the page compares with all nets that come with PORMAKE",
    "decompose(name)": "the page takes the name of the file",
}


def _public_modules():
    """Import the modules that a script may use."""
    names = {
        module.name: module.name for module in pkgutil.iter_modules(pm.__path__)
    }
    for folder in FOLDERS:
        path = getattr(pm, folder).__path__
        names |= {
            module.name: f"{folder}.{module.name}"
            for module in pkgutil.iter_modules(path)
            if module.name != "tests"
        }
    assert set(INTERNAL_MODULES) <= set(names)
    return [
        importlib.import_module(f"pormake.{names[name]}")
        for name in sorted(set(names) - set(INTERNAL_MODULES))
    ]


def _is_data(cls):
    """Tell whether nobody calls a class: it is raised or returned."""
    return issubclass(cls, Exception) or hasattr(cls, "__dataclass_fields__")


def _options(name, function):
    """Name a callable and every argument that can be left out."""
    yield name
    for parameter in inspect.signature(function).parameters.values():
        if parameter.default is not parameter.empty:
            yield f"{name}({parameter.name})"


def _methods(cls):
    """Name what a class offers, with what it takes over from others here."""
    ours = [
        base for base in cls.__mro__ if base.__module__.startswith("pormake.")
    ]
    return dict.fromkeys(name for base in ours for name in vars(base))


def _public_interface():
    """Yield the names of all public callables and of their options."""
    for module in _public_modules():
        for name, value in vars(module).items():
            if name.startswith("_") or value is getattr(pm, "log", None):
                continue
            home = getattr(value, "__module__", None) or ""
            exported = home.startswith(f"{module.__name__}.") and (
                name in getattr(module, "__all__", ())
            )
            if home != module.__name__ and not exported:
                continue
            if inspect.isfunction(value):
                yield from _options(name, value)
            elif inspect.isclass(value) and not issubclass(value, Exception):
                yield from [name] if _is_data(value) else _options(name, value)
                for method in _methods(value):
                    if method == "__mul__" or not method.startswith("_"):
                        function = getattr(value, method)
                        if callable(function):
                            yield from _options(f"{name}.{method}", function)


def test_every_option_of_python_is_accounted_for():
    """A new option cannot be forgotten: it has to enter one of the tables."""
    interface = set(_public_interface())
    accounted = set(ON_PAGE) | set(NOT_NEEDED)

    assert interface - accounted == set(), "add it to the page or say why not"
    assert accounted - interface == set(), "it is gone from Python"
    assert set(ON_PAGE).isdisjoint(NOT_NEEDED), "it is listed twice"


def test_the_controls_exist(capsys):
    """What the page is said to offer is there."""
    html = (
        files("pormake.web").joinpath("static", "index.html").read_text("utf-8")
    )
    ids = set(re.findall(r'id="([^"]+)"', html))
    routes = {pattern for _, pattern, _ in Application().routes}

    with pytest.raises(SystemExit):
        cli.main(["web", "--help"])
    options = re.findall(r"^  (--[\w-]+)", capsys.readouterr().out, re.M)
    offered = {
        *routes,
        *(f"#{each}" for each in ids),
        *(f"pormake web {option}" for option in options),
    }

    assert set(ON_PAGE.values()) <= offered


@pytest.mark.parametrize("block", ["Zn-MOF-74", "Zn2-bdc2"])
def test_the_net_search_accepts_periodic_blocks(block):
    """The same input accepts finite nodes, rods and sheets."""
    from pormake.web.rankings import check_wanted

    given = {block: pm.Database().get_bb(block)}
    assert check_wanted(given, None) == (given, None)
