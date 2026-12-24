"""I/O and geometry helpers shared across the PORMAKE pipeline.

This module collects the low-level utilities that translate between the
file formats PORMAKE consumes (``.cgd`` nets, building-block ``.xyz``
files) and the in-memory :class:`ase.Atoms` representation, plus small
geometric helpers used during assembly and a CIF writer for individual
molecules.

It also defines the module-level constant ``METAL_LIKE``: a list of
element symbols treated as "metal-like". It is used elsewhere to detect
which nodes correspond to metal clusters when classifying building
blocks, since metal nodes and organic linkers play different roles in a
Metal-Organic Framework.
"""

from pathlib import Path

import ase
import ase.io
import ase.neighborlist
import numpy as np
import pymatgen.core as mg
from ase.neighborlist import natural_cutoffs

from .cif import Bond, cif_path, write_cif
from .log import logger

# Metal species.
METAL_LIKE = [
    "Li",
    "Be",
    "B",
    "Na",
    "Mg",
    "Al",
    "Si",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
]


def bound_values(x, eps=1e-4):
    """Nudge fractional coordinates away from the exact cell boundary.

    Values that sit essentially at 0 or 1 are pushed inward by ``eps``.
    Fractional coordinates lying exactly on a periodic boundary cause
    ambiguous wrapping and edge-case artifacts when neighbor lists are
    rebuilt, so this clamp keeps positions strictly inside ``(0, 1)``.

    Parameters
    ----------
    x : numpy.ndarray
        Array of fractional coordinates.
    eps : float, optional
        Minimum distance to keep from the 0 and 1 boundaries.

    Returns
    -------
    numpy.ndarray
        Coordinates with values near 0 replaced by ``eps`` and values
        near 1 replaced by ``1 - eps``.
    """
    x = np.where(np.abs(x - 0) < eps, np.full_like(x, 0 + eps), x)
    x = np.where(np.abs(x - 1) < eps, np.full_like(x, 1 - eps), x)

    return x


def covalent_neighbor_list(
    atoms, scale=1.2, neglected_species=(), neglected_indices=()
):
    """Build a bonded neighbor list from scaled covalent radii.

    Wraps :func:`ase.neighborlist.neighbor_list` using per-atom cutoffs
    derived from ASE's natural (covalent) radii, scaled by ``scale`` so
    that atoms within roughly bonding distance are treated as
    neighbors. Selected species or indices can be excluded from bonding
    by zeroing their cutoff, which is useful for ignoring connection
    markers or specific atoms when inferring molecular bonds.

    Parameters
    ----------
    atoms : ase.Atoms
        Atoms to analyze.
    scale : float, optional
        Multiplier applied to each natural cutoff radius.
    neglected_species : sequence of str, optional
        Element symbols whose atoms should not form bonds.
    neglected_indices : sequence of int, optional
        Atom indices that should not form bonds.

    Returns
    -------
    tuple of numpy.ndarray
        The ``("ijD")`` neighbor-list arrays: first-atom indices,
        second-atom indices, and the distance vectors between them.
    """
    cutoffs = natural_cutoffs(atoms)
    cutoffs = [scale * c for c in cutoffs]
    # Remove radii to neglect them.
    species_indices = [
        i for i, a in enumerate(atoms) if a.symbol in neglected_species
    ]

    for i in [*neglected_indices, *species_indices]:
        cutoffs[i] = 0.0

    return ase.neighborlist.neighbor_list("ijD", atoms, cutoff=cutoffs)


def read_cgd(filename, node_symbol="C", edge_center_symbol="O"):
    """Parse a ``.cgd`` net file into an :class:`ase.Atoms` topology.

    A ``.cgd`` file describes an abstract net by its space group, cell
    parameters, symmetry-unique node positions (with coordination
    numbers), and edges. This function expands the asymmetric unit by
    the space group via :mod:`pymatgen`, places a placeholder atom at
    every node and edge center, removes symmetry-generated duplicates,
    and returns the result as an :class:`ase.Atoms` object that the rest
    of PORMAKE treats as the topology skeleton.

    Nodes are tagged with non-negative ``type`` values and edge centers
    with negative ones, and each site carries its coordination number
    ``cn`` so building blocks can later be matched by connectivity.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the ``.cgd`` net file.
    node_symbol : str, optional
        Element symbol used as a placeholder for net nodes.
    edge_center_symbol : str, optional
        Element symbol used as a placeholder for edge centers.

    Returns
    -------
    ase.Atoms
        The topology, with ``tags`` encoding site types and ``info``
        holding the space group, name, and per-site coordination
        numbers.
    """
    with open(filename) as f:
        # Neglect "CRYSTAL" and "END"
        lines = f.readlines()[1:-1]
    lines = [line for line in lines if not line.startswith("#")]

    # Get topology name.
    name = lines[0].split()[1]
    # Get spacegroup.
    spacegroup = lines[1].split()[1]

    # Get cell paremeters and expand cell lengths by 10.
    cellpar = np.array(lines[2].split()[1:], dtype=np.float32)

    # Parse node information.
    node_positions = []
    coordination_numbers = []
    for line in lines[3:]:
        tokens = line.split()

        if tokens[0] != "NODE":
            continue

        coordination_number = int(tokens[2])
        pos = [float(r) for r in tokens[3:]]
        node_positions.append(pos)
        coordination_numbers.append(coordination_number)

    node_positions = np.array(node_positions)
    # coordination_numbers = np.array(coordination_numbers)

    # Parse edge information.
    edge_center_positions = []
    for line in lines[3:]:
        tokens = line.split()

        if tokens[0] != "EDGE":
            continue

        pos_i = np.array([float(r) for r in tokens[1:4]])
        pos_j = np.array([float(r) for r in tokens[4:]])

        edge_center_pos = 0.5 * (pos_i + pos_j)
        edge_center_positions.append(edge_center_pos)

    # New feature. Read EDGE_CENTER.
    for line in lines[3:]:
        tokens = line.split()

        if tokens[0] != "EDGE_CENTER":
            continue

        edge_center_pos = np.array([float(r) for r in tokens[1:]])
        edge_center_positions.append(edge_center_pos)

    edge_center_positions = np.array(edge_center_positions)

    # Carbon for nodes, oxygen for edges.
    n_nodes = node_positions.shape[0]
    n_edges = edge_center_positions.shape[0]
    species = np.concatenate(
        [
            np.full(shape=n_nodes, fill_value=node_symbol),
            np.full(shape=n_edges, fill_value=edge_center_symbol),
        ]
    )

    coords = np.concatenate([node_positions, edge_center_positions], axis=0)

    # Pymatget can handle : indicator in spacegroup.
    # Mark symmetrically equivalent sites.
    node_types = [i for i, _ in enumerate(node_positions)]
    edge_types = [-(i + 1) for i, _ in enumerate(edge_center_positions)]
    site_properties = {
        "type": node_types + edge_types,
        "cn": coordination_numbers + [2 for _ in edge_center_positions],
    }

    # I don't know why pymatgen can't parse this spacegroup.
    if spacegroup == "Cmca":
        spacegroup = "Cmce"

    structure = mg.Structure.from_spacegroup(
        sg=spacegroup,
        lattice=mg.Lattice.from_parameters(*cellpar),
        species=species,
        coords=coords,
        site_properties=site_properties,
    )

    # Add information.
    info = {
        "spacegroup": spacegroup,
        "name": name,
        "cn": structure.site_properties["cn"],
    }

    # Cast mg.Structure to ase.Atoms
    atoms = ase.Atoms(
        symbols=[s.name for s in structure.species],
        positions=structure.cart_coords,
        cell=structure.lattice.matrix,
        tags=structure.site_properties["type"],
        pbc=True,
        info=info,
    )

    # Remove overlap
    I, J, D = ase.neighborlist.neighbor_list("ijd", atoms, cutoff=0.1)
    # Remove higher index.
    J = J[J > I]
    if len(J) > 0:
        # Save original size of atoms.
        n = len(atoms)
        removed_indices = set(J)

        del atoms[list(removed_indices)]

        cn = atoms.info["cn"]
        # Remove old cn info.
        cn = [cn[i] for i in range(n) if i not in removed_indices]

        atoms.info["cn"] = cn

        logger.debug("Overlapped positions are removed: index %s", set(J))

    return atoms


def read_building_block_xyz(bb_file):
    """Parse a building-block ``.xyz`` file into an :class:`ase.Atoms`.

    Reads an extended ``.xyz`` describing a molecular building block:
    each atom line carries an element symbol, Cartesian position, and an
    optional partial charge. Dummy ``"X"`` atoms mark the connection
    points where the fragment attaches to neighboring blocks, and their
    indices are recorded so the assembly step can align them onto a
    topology slot. Any lines beyond the atom block are parsed as bonds
    (atom-index pairs plus a bond type) for CIF export.

    Parameters
    ----------
    bb_file : str or pathlib.Path
        Path to the building-block ``.xyz`` file.

    Returns
    -------
    ase.Atoms
        The building block, whose ``info`` dict holds the connection
        point indices (``"cpi"``), name, and optional ``bonds`` and
        ``bond_types``. Per-atom partial charges are stored as the
        atoms' initial charges.
    """
    name = Path(bb_file).stem

    with Path(bb_file).open() as f:
        lines = f.readlines()

    n_atoms = int(lines[0])

    symbols = []
    positions = []
    charges = []
    connection_point_indices = []
    for i, line in enumerate(lines[2 : n_atoms + 2]):
        tokens = line.split()
        symbol = tokens[0]
        position = [float(v) for v in tokens[1:4]]
        charge = float(tokens[4]) if len(tokens) == 5 else 0.0

        symbols.append(symbol)
        positions.append(position)
        charges.append(charge)
        if symbol == "X":
            connection_point_indices.append(i)

    bonds = None
    bond_types = None
    if len(lines) > n_atoms + 2:
        logger.debug("There are bonds in building block xyz. Reading...")
        bonds = []
        bond_types = []

        for line in lines[n_atoms + 2 :]:
            tokens = line.split()
            if len(tokens) < 3:
                logger.debug("%s: len(line.split()) < 3 %s", bb_file, line)
                continue

            i = int(tokens[0])
            j = int(tokens[1])
            t = tokens[2]
            bonds.append((i, j))
            bond_types.append(t)
        bonds = np.array(bonds)

    info = {}
    info["cpi"] = connection_point_indices
    info["name"] = name
    info["bonds"] = bonds
    info["bond_types"] = bond_types

    atoms = ase.Atoms(
        symbols=symbols, positions=positions, charges=charges, info=info
    )

    return atoms


#: Former, misspelled name, kept for existing callers.
read_budiling_block_xyz = read_building_block_xyz


def write_molecule_cif(filename, atoms, bond_pairs, bond_types):
    """Write a single molecule to a P1 CIF file with bonds.

    Places the molecule, centered on its center of mass, inside a cubic
    ``P1`` cell sized to comfortably enclose it, then writes fractional
    coordinates, partial charges, and the supplied bond list. This is
    used to export an individual building block or fragment for
    inspection in crystallographic viewers.

    Parameters
    ----------
    filename : str or pathlib.Path
        Output path; a ``.cif`` suffix is enforced.
    atoms : ase.Atoms
        The molecule to write.
    bond_pairs : list of tuple of int
        Bonded atom-index pairs ``(i, j)``.
    bond_types : list of str
        Bond type for each pair, one of ``"S"``, ``"D"``, ``"T"``, or
        ``"A"`` (single, double, triple, aromatic).

    Raises
    ------
    OSError
        If the file cannot be written.
    """
    path = cif_path(filename)
    symbols = atoms.get_chemical_symbols()
    positions = atoms.get_positions()
    com = atoms.get_center_of_mass()

    box_length = 2 * np.max(np.linalg.norm(positions - com, axis=1)) + 4
    bonds = [
        Bond(
            int(i), int(j), np.linalg.norm(positions[i] - positions[j]), type=t
        )
        for (i, j), t in zip(bond_pairs, bond_types, strict=True)
    ]

    write_cif(
        path,
        name=path.stem,
        cell=[box_length] * 3 + [90.0] * 3,
        symbols=symbols,
        # The center of mass sits in the middle of the box.
        fractional=(positions - com) / box_length + 0.5,
        charges=atoms.get_initial_charges(),
        bonds=bonds,
    )
