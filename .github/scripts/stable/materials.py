"""Compare the usual cells of ten materials and measure the cost of each build."""

import sys
import time
from typing import NamedTuple


class Material(NamedTuple):
    """One length for cubic cells, a and c for hexagonal axes, in Å."""

    net: str
    nodes: tuple[str, ...]
    linker: str | None
    lengths: tuple[float, ...]


ZN = ("N_tetrahedral_Zn",)
SI = ("N_tetrahedral_Si",)
MATERIALS = {
    "HKUST-1": Material("tbo", ("N10", "N409"), None, (26.34,)),
    "MOF-5": Material("pcu", ("N16",), "E14", (25.82,)),
    "UiO-66": Material("fcu", ("N419",), "E14", (20.75,)),
    "UiO-67": Material("fcu", ("N419",), "E34", (26.88,)),
    "ZIF-8": Material("sod", ZN, "E_2-methylimidazolate", (17.01,)),
    "ZIF-7": Material("sod", ZN, "E_benzimidazolate", (22.99, 15.76)),
    "Co(nIm)₂": Material(
        "rho", ("N_tetrahedral_Co",), "E_2-nitroimidazolate", (29.03,)
    ),
    "Faujasite, SiO₂": Material("fau", SI, "E_oxide", (24.26,)),
    "LTA, SiO₂": Material("lta", SI, "E_oxide", (11.86,)),
    "Quartz": Material("qtz", SI, "E_oxide", (4.91, 5.41)),
}


def build(material):
    """Build using the node type order in the Handbook."""
    import pormake as pm

    db = pm.Database()
    nodes = {i: db.get_bb(n) for i, n in enumerate(material.nodes)}
    edges = {(0, 0): db.get_bb(material.linker)} if material.linker else {}
    return pm.Builder().build_by_type(db.get_topo(material.net), nodes, edges)


def measure(name):
    """Measure one build in a newly started interpreter."""
    import resource

    def peak():
        """Return peak resident bytes on macOS or Linux."""
        scale = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale

    start = time.process_time()
    import pormake as pm

    _ = pm.Builder, pm.Database

    pm.log.disable_print()
    before = peak()
    ready = time.process_time()
    framework = build(MATERIALS[name])
    elapsed = time.process_time() - ready
    memory = peak() - before
    cell = framework.atoms.cell
    if name == "ZIF-7":
        from ase.cell import Cell

        a, b, c = cell
        cell = Cell.new([a - b, b - c, (a + b + c) / 2])
    return {
        "time": elapsed,
        "memory": memory,
        "import_time": ready - start,
        "import_memory": before,
        "cell": cell.cellpar().tolist(),
    }
