"""Take a crystal apart and put it together again.

:func:`decompose` goes through all steps and returns a :class:`Decomposition`:
the building blocks of a crystal, the net they lie on, and everything else that is
in the crystal. :meth:`Decomposition.verify` proves the answer, and
:meth:`Decomposition.replace` starts a new material from it.
"""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Unpack, override

import ase
import numpy as np

from ..assembly.framework import Framework
from ..blocks.periodic_block import Block
from ..database import Database, check_database
from ..database.net_identity import default_database
from .contents import Content, Inventory, take_stock, without
from .crystal import Crystal, SetAside, read_crystal
from .cutting import find_cuts
from .elements import HYDROGEN
from .errors import DecompositionError
from .exchanges import BlockFit
from .extension import ExtensionNet, find_extension_net
from .framework_net import FrameworkNet
from .graph import add, copies_per_cell, reduce_cell, subtract
from .hydrogen import with_hydrogen
from .hydrogen_bonds import find_hydrogen_bonds, with_hydrogen_bonds
from .matching import Colors
from .network import find_network
from .options import (
    CONVENTIONS,
    POINTS_OF_EXTENSION,
    Ambiguous,
    Bonds,
    Convention,
    Hydrogen,
    Solvent,
    check_options,
)
from .periods import with_shortest_periods
from .proof import Proof, prove
from .recognition import recognize, recognize_without_hydrogen
from .redesign import BuildOptions, Design
from .units import Part, Unit, UnitCopy, find_units, shape_of, take_apart

# Copies of a unit that differ by more than this (angstrom) are mentioned.
_WORTH_MENTIONING = 0.1


def decompose(
    source: str | Path | ase.Atoms | Framework,
    *,
    convention: Convention = "blocks",
    block: str | int | None = None,
    bonds: Bonds = "auto",
    solvent: Solvent = "keep",
    hydrogen: Hydrogen = "report",
    hydrogen_bonds: bool = False,
    ambiguous: Ambiguous = "raise",
    database: Database | None = None,
    name: str | None = None,
) -> "Decomposition":
    """Take a crystal apart into building blocks and their net.

    Parameters
    ----------
    source : str, pathlib.Path, ase.Atoms or Framework
        A CIF file or a structure that repeats in three directions.
    convention : {"blocks", "single-node", "all-node", "ligand"}, optional
        Where linkers and nodes are separated. ``"blocks"`` cuts like the
        building blocks of PORMAKE: a cluster keeps the groups that hold its
        metal atoms, such as carboxylates. ``"single-node"`` makes one vertex
        of every inorganic and every organic unit, ``"all-node"`` one of every
        branch point (a system of fused rings is one of them), and ``"ligand"``
        cuts at the metal atoms.
    block : str or int, optional
        Data block of the CIF file, by default the first one with atoms.
    bonds : {"auto", "file", "distances"}, optional
        Whether bonds are taken from the file. By default they are if it lists
        them with their types, as files written by PORMAKE do. Additional bonds
        inferred from interatomic distances are included as well, unless the
        atoms merely collide. ``"file"`` takes the list as it is, and
        ``"distances"`` ignores it.
    solvent : {"keep", "remove"}, optional
        How to handle terminal neutral molecules coordinated to a metal atom.
        They are part of the cluster unless they are removed.
    hydrogen : {"report", "add"}, optional
        Whether to add missing hydrogen atoms whose positions follow from the
        geometry of a carbon atom. No others are added.
    hydrogen_bonds : bool, optional
        Whether hydrogen bonds between N and O are used to connect molecules
        that would not otherwise form a framework. Pairs of carboxylic acids,
        for example, become linkers.
    ambiguous : {"raise", "accept"}, optional
        What to do if the file does not determine how the atoms of a framework
        are arranged. ``"accept"`` takes the most likely arrangement and warns.
    database : Database, optional
        Known nets, by default the bundled ones and those of RCSR.
    name : str, optional
        Name of the crystal, by default that of the file.

    Returns
    -------
    Decomposition
        Blocks, nets, and what else the crystal contains.

    Raises
    ------
    DecompositionError
        If the crystal cannot be decomposed, with the reason. If it can be with
        other options, the attribute ``options`` of the error names them.

    Examples
    --------
    >>> import pormake as pm
    >>> parts = pm.decompose("HKUST-1.cif")
    >>> print(parts.summary())
    HKUST-1, cut by the convention 'blocks'
    ...
    >>> round(parts.verify().max_displacement, 1)
    0.0
    """
    check_options(
        {
            "convention": convention,
            "bonds": bonds,
            "solvent": solvent,
            "hydrogen": hydrogen,
            "hydrogen_bonds": hydrogen_bonds,
            "ambiguous": ambiguous,
        }
    )
    crystal = read_crystal(source, block=block, bonds=bonds, name=name)
    if (
        hydrogen_bonds
        and not any(piece.rank for piece in crystal.graph.whole)
        and (found := find_hydrogen_bonds(crystal))
    ):
        crystal = with_hydrogen_bonds(crystal, found)
    stock = take_stock(crystal)
    doubts = _judge_conflicts(crystal, stock, ambiguous)
    if doubts:
        stock = take_stock(crystal, certain=False)
    match solvent:
        case "keep":
            pass
        case "remove":
            if stock.solvent:
                crystal = without(
                    crystal, stock.solvent, "removed from the metal atoms"
                )
                stock = take_stock(crystal, certain=not doubts)
    match hydrogen:
        case "report":
            pass
        case "add":
            if stock.missing_hydrogen:
                crystal = with_hydrogen(crystal, stock.missing_hydrogen)
                stock = take_stock(crystal, certain=not doubts)
    return _take_apart(crystal, stock, doubts, convention, database)


def _judge_conflicts(
    crystal: Crystal, stock: Inventory, ambiguous: Ambiguous
) -> list[str]:
    """Refuse a framework whose atoms are not known, or say so.

    Returns
    -------
    list of str
        Warnings.
    """
    members = {i for piece in stock.frameworks for i in piece.cells}
    warnings = []
    for atoms, text in crystal.conflicts:
        if not members.intersection(atoms):
            crystal.notes.append(f"In the pores: {text}")
            continue
        match ambiguous:
            case "raise":
                raise DecompositionError(
                    f"The file does not tell which atoms the framework of "
                    f"{crystal.name} consists of. {text}",
                    options={"ambiguous": "accept"},
                    purpose="to take the most likely arrangement",
                )
            case "accept":
                warnings.append(text)
    return warnings


def _find_name(
    unit: Unit,
    colors: Colors,
    with_rods: bool,
    crystal: Crystal,
    parts: Sequence[Part],
) -> None:
    """Look for a unit among the bundled blocks and note the result."""
    member = unit.members[0]
    fragment = parts[member.part].fragments[member.fragment]
    shape = unit.shape
    known = recognize(shape, colors, with_rods=with_rods)
    if fragment.grouped and not known:
        # Some blocks list a separate connection point for each bond.
        shape = colors.paint(shape_of(crystal, fragment, per_bond=True))
        known = recognize(shape, colors, with_rods=with_rods)
    if known:
        best = known[0]
        # The unit stands for its mirror image, too, if the crystal contains both.
        has_both_hands = any(m.is_mirrored for m in unit.members)
        match best.form:
            case "mirrored" if not has_both_hands:
                unit.remark = f"mirror image of {best.name}"
            case "same" | "mirrored":
                unit.known_as = best.name
                unit.remark = (
                    "in another conformation" if best.is_turned else ""
                )
            case None:
                unit.remark = f"same bonds as {best.name} in another form"
    elif near := recognize_without_hydrogen(shape, colors):
        name, more = near[0]
        unit.remark = (
            f"{name} with {abs(more)} hydrogen atoms "
            f"{'less' if more > 0 else 'more'}"
        )


def _take_apart(
    crystal: Crystal,
    stock: Inventory,
    doubts: list[str],
    convention: Convention,
    database: Database | None,
) -> "Decomposition":
    """Cut a crystal and describe its parts."""
    whole = crystal
    cuts = find_cuts(crystal.graph, crystal.atoms.numbers, convention)
    parts = take_apart(crystal, cuts)
    crystal, n_cells = with_shortest_periods(crystal, parts)
    if n_cells > 1:
        cuts = find_cuts(crystal.graph, crystal.atoms.numbers, convention)
        parts = take_apart(crystal, cuts)
    colors = Colors()
    units = find_units(crystal, parts, colors)
    with_rods = any(unit.is_periodic for unit in units)
    for unit in units:
        unit.count *= n_cells
        _find_name(unit, colors, with_rods, crystal, parts)
    owners: list[dict[int, UnitCopy]] = [{} for _ in parts]
    for unit in units:
        for member in unit.members:
            owners[member.part][member.fragment] = (unit, member)
    if database is None:
        database = default_database()
    check_database(database)
    frameworks = []
    for part, owner in zip(parts, owners, strict=True):
        owned = [owner[i] for i in range(len(part.fragments))]
        frameworks.append(
            FrameworkNet(
                crystal,
                find_network(part, [unit.is_node for unit, _ in owned]),
                owned,
                copies_per_cell(part.piece.lattice),
                database,
            )
        )
    return Decomposition(
        whole,
        convention,
        units,
        frameworks,
        stock.contents,
        [
            *doubts,
            *crystal.warnings,
            *stock.warnings,
            *cuts.warnings,
            *_contacts_between_units(crystal, parts),
            *_signs_of_defects(units),
        ],
        doubts=doubts,
    )


def _signs_of_defects(units: Sequence[Unit]) -> list[str]:
    """Name clusters that are like others but hold fewer linkers."""
    alike = defaultdict(list)
    for unit in units:
        numbers = unit.block.atoms.numbers
        heavy = Counter(numbers[numbers > HYDROGEN].tolist())
        # Single metal atoms often have several coordination numbers.
        if unit.is_node and not unit.is_periodic and heavy.total() > 1:
            alike[tuple(sorted(heavy.items()))].append(unit)
    found = []
    for group in alike.values():
        whole = max(group, key=lambda unit: unit.n_connection_points)
        most = whole.n_connection_points
        found += [
            f"{unit.name} has the atoms of {whole.name} except for hydrogen, "
            f"but {unit.n_connection_points} connection points instead of "
            f"{most}. If linkers are missing there, the net is that of the "
            "crystal with its defects, not that of the framework without them."
            for unit in group
            if unit.n_connection_points < most
        ]
    return found


def _contacts_between_units(
    crystal: Crystal, parts: Sequence[Part]
) -> list[str]:
    """Name long contacts that would change the net if they were bonds."""
    owner = {
        i: (p, fragment)
        for p, part in enumerate(parts)
        for fragment in part.fragments
        for i in fragment.atoms
    }
    found: dict[tuple[str, str], float] = {}
    for i, j, image, distance in crystal.contacts:
        if i not in owner or j not in owner:
            continue
        (p, one), (q, other) = owner[i], owner[j]
        if p != q:
            continue
        if one is other:
            step = subtract(add(one.cell_of[i], image), one.cell_of[j])
            if reduce_cell(step, one.lattice) == (0, 0, 0):
                continue
        key = crystal.labels[i], crystal.labels[j]
        found[key] = min(distance, found.get(key, 9.0))
    if not found:
        return []
    listed = ", ".join(
        f"{a}-{b} {distance:.2f} Å"
        for (a, b), distance in sorted(found.items(), key=lambda x: x[1])[:4]
    )
    return [
        "Some units are a little too far apart for a bond. The net is "
        f"different if these are counted as bonds: {listed}."
    ]


@dataclass(eq=False)
class Decomposition:
    """The parts of a crystal, which :func:`pormake.decompose` returns.

    :meth:`build` reassembles them, :meth:`replace` does the same with other
    blocks, and :meth:`verify` checks whether the rebuilt structure reproduces
    the crystal.

    Attributes
    ----------
    crystal : Crystal
        Atoms and bonds as read from the file.
    convention : str
        Name of the convention used to separate nodes and linkers.
    units : list of Unit
        All distinct building units, nodes first.
    frameworks : list of FrameworkNet
        The separate frameworks with their nets. Interpenetrating ones are
        listed one by one, unless a lattice vector maps them onto each other.
    contents : list of Content
        Everything in the crystal and in the file.
    warnings : list of str
        Human-readable warnings about uncertainties in the decomposition.
    proof : Proof or None
        Result of :meth:`verify`, or ``None`` until :meth:`verify` is called.
    doubts : list of str
        Subset of ``warnings`` concerning the atomic positions themselves: how
        the chosen arrangement of a disordered framework disagrees with the
        file. Without ``ambiguous="accept"`` there are none.
    """

    crystal: Crystal
    convention: Convention
    units: list[Unit]
    frameworks: list[FrameworkNet]
    contents: list[Content]
    warnings: list[str]
    proof: Proof | None = field(default=None, repr=False)
    doubts: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        """str: Name of the crystal."""
        return self.crystal.name

    @property
    def nodes(self) -> list[Unit]:
        """list of Unit: The units on the vertices of the net."""
        return [unit for unit in self.units if unit.is_node]

    @property
    def linkers(self) -> list[Unit]:
        """list of Unit: The units that join two others."""
        return [unit for unit in self.units if not unit.is_node]

    @property
    def net(self) -> FrameworkNet:
        """FrameworkNet: The net of the first framework."""
        return self.frameworks[0]

    @property
    def n_frameworks(self) -> int:
        """int: Number of separate frameworks that fill the crystal."""
        return sum(framework.copies for framework in self.frameworks)

    @property
    def set_aside(self) -> list[SetAside]:
        """list of SetAside: Positions in the file that are not atoms."""
        return self.crystal.set_aside

    def find(self, name: str) -> list[Unit]:
        """Return the units matching a name.

        Parameters
        ----------
        name : str
            Unit name (such as ``"node1"``) or the name of an equivalent bundled
            building block.

        Returns
        -------
        list of Unit
            Matching units. Multiple units are returned if a unit occurs in
            different conformations or if several units match the same bundled
            block.

        Raises
        ------
        KeyError
            If no matching unit is found.
        """
        found = [
            unit
            for unit in self.units
            if name in (unit.name, unit.family, unit.known_as)
        ]
        if found:
            return found
        names = ", ".join(
            unit.name + (f" = {unit.known_as}" if unit.known_as else "")
            for unit in self.units
        )
        raise KeyError(f"{name!r} is not a unit of {self.name}: {names}")

    def verify(self, seconds: float = 60.0) -> Proof:
        """Build the crystal again and compare every atom.

        Parameters
        ----------
        seconds : float, optional
            Approximate time limit in seconds. Whether the blocks and net match
            the crystal is always checked; any rebuild search still running at
            the limit is stopped, and the result notes this.

        Returns
        -------
        Proof
            For each framework, whether the blocks and net match the crystal,
            and how closely the rebuilt structure matches the crystal using both
            the extracted net and the ideal net.

        Examples
        --------
        >>> import pormake as pm
        >>> parts = pm.decompose("MOF-5.cif")
        >>> parts.verify()
        Proof: reproduced, largest displacement 0.000 Å, cell change 0.00 %

        ``print(parts.verify())`` says what was compared.
        """
        if self.proof is None or (
            self.proof.is_cut and self.proof.seconds < seconds
        ):
            self.proof = prove(self.frameworks, seconds)
        return self.proof

    def nets(self) -> dict[str, FrameworkNet | ExtensionNet | str]:
        """Return the net under every convention.

        Returns
        -------
        dict
            Maps each convention name to the :class:`FrameworkNet` of the first
            framework, or to a string explaining why none could be determined.
            ``"points-of-extension"`` maps to an :class:`ExtensionNet`, which is
            commonly used to name rod-based frameworks; no building blocks are
            generated for it.
        """
        found: dict[str, FrameworkNet | ExtensionNet | str] = {}
        for convention in CONVENTIONS:
            if convention == self.convention:
                found[convention] = self.net
                continue
            try:
                other = _take_apart(
                    self.crystal,
                    Inventory(self.contents, []),
                    self.doubts,
                    convention,
                    self.net.database,
                )
            except DecompositionError as error:
                found[convention] = str(error)
            else:
                found[convention] = other.net
        try:
            found[POINTS_OF_EXTENSION] = find_extension_net(
                self.crystal, self.net.database
            )
        except DecompositionError as error:
            found[POINTS_OF_EXTENSION] = str(error)
        return found

    def replace(self, blocks: Mapping[str, Block]) -> Design:
        """Replace building units with other building blocks.

        Parameters
        ----------
        blocks : dict
            Maps a unit name (such as ``"linker1"``) or an equivalent bundled
            block name (such as ``"E14"``) to its replacement block. Each
            replacement must have the same number of connection points as the
            unit it replaces.

        Returns
        -------
        Design
            The modified material. Its method ``build`` makes the structure.

        Examples
        --------
        >>> import pormake as pm
        >>> parts = pm.decompose("MOF-5.cif")
        >>> [(unit.name, unit.known_as) for unit in parts.units]
        [('node1', 'N16'), ('linker1', 'E14')]
        >>> longer = parts.replace({"E14": pm.Database().get_bb("E34")})
        >>> longer.build().atoms.cell.lengths().round(1)
        array([34.6, 34.6, 34.6])
        """
        return Design(self, {}).replace(blocks)

    def rank_blocks(
        self,
        name: str,
        blocks: Iterable[Block] | None = None,
        *,
        n_built: int = 20,
        **options: Unpack[BuildOptions],
    ) -> list[BlockFit]:
        """Rank the blocks that could replace a unit, the best first.

        Parameters
        ----------
        name, blocks, n_built, **options
            See :meth:`Design.rank_blocks`.

        Returns
        -------
        list of BlockFit

        Examples
        --------
        >>> import pormake as pm
        >>> parts = pm.decompose("MOF-5.cif")
        >>> best = parts.rank_blocks("linker1", n_built=3)
        >>> [(fit.name, round(fit.strain, 1)) for fit in best[:3]]
        [('E151', 0.0), ('E14', 0.0), ('E72', 0.2)]
        >>> framework = parts.replace({"linker1": best[0].block}).build()
        """
        design = Design(self, {})
        return design.rank_blocks(name, blocks, n_built=n_built, **options)

    def build(self, **options: Unpack[BuildOptions]) -> Framework:
        """Build the framework from its blocks.

        Parameters
        ----------
        **options
            See :meth:`Design.build`.

        Returns
        -------
        Framework
        """
        return Design(self, {}).build(**options)

    def summary(self) -> str:
        """Return the result as text.

        Returns
        -------
        str
            Units, nets, contents, notes, warnings, and the proof.
        """
        lines = [f"{self.name}, cut by the convention {self.convention!r}"]
        if self.doubts:
            lines += ["", "It is not certain which atoms the framework has"]
            lines += [f"  {text}" for text in self.doubts]
        lines.append("")
        lines.append("Building units")
        lines += [f"  {_line_of(unit)}" for unit in self.units]
        lines += ["", "Nets"]
        for k, framework in enumerate(self.frameworks):
            text = framework.describe()
            if framework.copies > 1:
                text += f", {framework.copies} copies"
            lines.append(f"  framework {k + 1}: {text}")
            lines += [f"    {note}" for note in framework.notes]
            if framework.has_rods:
                lines.append(
                    "    Frameworks with rods are often named by their points "
                    "of extension; see nets()."
                )
        if self.n_frameworks > 1:
            lines.append(
                f"  {self.n_frameworks} separate frameworks interpenetrate or "
                "lie next to each other."
            )
        lines += ["", "Contents of the unit cell"]
        lines += [f"  {c.kind}: {c}" for c in self.contents]
        for title, texts in (
            ("Assumptions", self.crystal.notes),
            ("Warnings", [w for w in self.warnings if w not in self.doubts]),
        ):
            if texts:
                lines += ["", title, *(f"  {text}" for text in texts)]
        lines += ["", "Proof"]
        if self.proof is None:
            lines.append("  This result was not verified; call verify().")
        else:
            lines += [f"  {line}" for line in str(self.proof).splitlines()]
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        """Return the result as plain data, for example for JSON.

        Returns
        -------
        dict
        """
        # The values are what JSON knows, nested in several ways.
        data: dict[str, Any] = {
            "name": self.name,
            "convention": self.convention,
            "units": [
                {
                    "name": unit.name,
                    "kind": unit.kind,
                    "known_as": unit.known_as,
                    "remark": unit.remark,
                    "formula": unit.formula,
                    "connection_points": unit.n_connection_points,
                    "periodicity": len(unit.shape.lattice),
                    "count": unit.count,
                    "spread": round(unit.spread, 4),
                }
                for unit in self.units
            ],
            "nets": [
                {
                    "names": list(framework.names),
                    "certainty": framework.certainty,
                    "notes": list(framework.notes),
                    "periodicity": framework.periodicity,
                    "copies": framework.copies,
                    "vertices": len(framework.network.vertices),
                    "edges": len(framework.network.edges),
                }
                for framework in self.frameworks
            ],
            "contents": [
                {
                    "kind": content.kind,
                    "formula": content.formula,
                    "name": content.name,
                    "count": content.count,
                    "charge": content.charge,
                    "note": content.note,
                }
                for content in self.contents
            ],
            "notes": list(self.crystal.notes),
            "warnings": list(self.warnings),
            "doubts": list(self.doubts),
            "proof": None,
            "conclusion": self.proof.conclusion if self.proof else "",
        }
        if self.proof is not None:
            data["proof"] = [
                [
                    {
                        "kind": check.kind,
                        "net": check.net,
                        "reason": check.reason,
                        "max_displacement": _number(check.max_displacement),
                        "max_heavy_displacement": _number(
                            check.max_heavy_displacement
                        ),
                        "without_twist": _number(check.without_twist),
                        "rms_displacement": _number(check.rms_displacement),
                        "cell_change": _number(check.cell_change),
                        "is_mirrored": check.is_mirrored,
                        "is_cut": check.is_cut,
                    }
                    for check in checks
                ]
                for checks in self.proof.checks
            ]
        return data

    def write(self, folder: str | Path) -> list[Path]:
        """Write the building blocks, the nets and a summary into a folder.

        Parameters
        ----------
        folder : str or pathlib.Path
            Output directory, created if it does not exist. Existing files with
            the same names are overwritten.

        Returns
        -------
        list of pathlib.Path
            The files: one ``.xyz`` file per unit, one ``.cgd`` file per net,
            ``decomposition.json`` and ``summary.txt``. Each recipe in the JSON
            names the files for a build by type. Chains of linkers need a
            second net in which each linker has its own slot.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for unit in self.units:
            files.append(folder / f"{unit.name}.xyz")
            unit.block.write(files[-1])
        data = self.as_dict()
        for k, framework in enumerate(self.frameworks):
            try:
                topology = framework.topology
            except DecompositionError:
                continue
            files.append(folder / f"net{k + 1}.cgd")
            topology.write_cgd(files[-1])
            try:
                choice = framework.blocks_on_crystal
            except DecompositionError:
                continue
            if choice.topology is not topology:
                files.append(folder / f"net{k + 1}-by-type.cgd")
                choice.topology.write_cgd(files[-1])
            data["nets"][k]["blocks_by_type"] = {
                "topology": files[-1].name,
                "nodes": [
                    [t, f"{u.name}.xyz"] for t, u in choice.nodes.items()
                ],
                "edges": [
                    [t, f"{u.name}.xyz"] for t, u in choice.edges.items()
                ],
            }
        files.append(folder / "decomposition.json")
        text = json.dumps(data, indent=2, ensure_ascii=False)
        files[-1].write_text(text + "\n", encoding="utf-8", newline="\n")
        files.append(folder / "summary.txt")
        files[-1].write_text(
            self.summary() + "\n", encoding="utf-8", newline="\n"
        )
        return files

    @override
    def __repr__(self) -> str:
        """Return units and net in one line."""
        units = ", ".join(
            f"{unit.known_as or unit.formula} ({unit.n_connection_points} X)"
            for unit in self.units
        )
        return f"Decomposition: {self.name}, {units}, {self.net.describe()}"


def _line_of(unit: Unit) -> str:
    """Return a unit as a line of the summary."""
    text = f"{unit.name}: {unit.formula}"
    if unit.known_as:
        text += f" = {unit.known_as}"
    if unit.remark:
        text += f", {unit.remark}"
    if unit.is_periodic:
        text += {1: ", a rod", 2: ", a sheet"}[len(unit.shape.lattice)]
        text += f" with {unit.n_connection_points} connection points per period"
    else:
        text += f", {unit.n_connection_points} connection points"
    text += f", {unit.count} per cell"
    if unit.spread > _WORTH_MENTIONING:
        text += f", copies differ by up to {unit.spread:.2f} Å"
    return text


def _number(value: float) -> float | None:
    """Return a number for JSON, which has no NaN."""
    return None if np.isnan(value) else round(float(value), 4)
