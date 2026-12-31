"""Run the tests of integer arithmetic in Pyodide."""

import os
import sys

import numpy as np
import pytest
from js import process

# Exercise the change of basis for layers first. Other whole-crystal tests
# spend most of their time fitting blocks in three-dimensional crystals.
TESTS = [
    "decomposer/tests/test_whole_crystal.py::test_layers_keep_their_distance_in_a_crystal",
    "decomposer/tests/test_whole_crystal.py::test_a_stack_is_the_same_however_a_file_describes_it",
    "decomposer/tests/test_networks.py::test_a_bent_layer_fits_in_its_measured_cell",
    "decomposer/tests/test_bonding.py::test_off_center_metal_names_the_omitted_contact",
    "assembly/tests/test_joint_net.py",
    "assembly/tests/test_contacts.py",
    "assembly/tests/test_strands.py",
    "assembly/tests/test_rigid_blocks.py::test_pairs_of_atoms_have_distinct_codes_with_short_integers",
    "nets/tests/test_periodic_graph.py",
    "nets/tests/test_expanded_net.py",
    "nets/tests/test_topology.py",
    "nets/tests/test_repeats.py",
    "decomposer/tests/test_graph.py",
    "decomposer/tests/test_unit_bonds.py::test_crossings_related_by_whole_periods_share_a_joint",
    "decomposer/tests/test_hashes.py",
    "decomposer/tests/test_taking_places.py",
    "decomposer/tests/test_rods.py",
    "packing/tests/test_supercells.py",
    "rods_sheets/tests/test_larger_cells.py",
    "rods_sheets/tests/test_pairings.py::test_only_possible_ends_are_kept_when_splitting_a_linker",
    "rods_sheets/tests/test_pairings.py::test_second_orientation_fits_across_a_period",
    "assembly/tests/test_build_uio66.py",
    "assembly/tests/test_capping.py::test_caps_of_neighboring_periods_are_turned_together",
    "assembly/tests/test_capping.py::test_a_node_that_is_bonded_to_its_own_copy_can_be_removed",
    "assembly/tests/test_defects.py",
]
MINIMUM = 358


class Progress:
    passed = 0

    def pytest_runtest_logstart(self, nodeid):
        process.send(nodeid)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.passed += 1


def main():
    assert np.dtype(int).itemsize == 4
    sys.dont_write_bytecode = True
    os.chdir("/repo")
    sys.path.insert(0, "/repo/src")
    os.environ["PORMAKE_OFFLINE"] = "1"
    if not TESTS:
        raise ValueError("No browser tests selected")
    progress = Progress()
    status = pytest.main(
        [
            "-x",
            "--tb=short",
            "--strict-markers",
            "-W",
            "error::RuntimeWarning",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "-m",
            "not network",
            "--durations=10",
            *[f"src/pormake/{test}" for test in TESTS],
        ],
        plugins=[progress],
    )
    print(f"Pyodide: {progress.passed} passed (minimum {MINIMUM})")
    return int(status or progress.passed < MINIMUM)


main()
