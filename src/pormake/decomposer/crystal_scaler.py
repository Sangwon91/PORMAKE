"""Scale the net of a crystal by what exchanged blocks change.

:class:`~pormake.assembly.scaler.Scaler` assumes that the connection points of a node lie on
the straight lines to its neighbors. In a crystal they often do not, because linkers
are bent and nodes tilted. The lengths and angles of its net are known, however.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, override

import numpy as np
from numpy.typing import NDArray

from ..assembly.edge_ends import EdgeEnds
from ..assembly.scaler import Scaler
from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology


class CrystalScaler(Scaler):
    """Scaler that takes lengths and angles from the net itself.

    Edges become longer or shorter by the same factor as the blocks along
    them. The angles at a node stay as they are unless the node was exchanged.
    So nothing changes if all blocks are those of the crystal.

    Parameters
    ----------
    blocks : list of BuildingBlock or None
        The blocks of the crystal for all slots of its net.
    permutations : list of numpy.ndarray of int or None
        How each of them lies on its slot.
    is_kept : sequence of bool
        For every slot whether its block is still that of the crystal.
    """

    fixed_cell = True

    def __init__(
        self,
        blocks: Sequence[BuildingBlock | None],
        permutations: Sequence[NDArray[np.int64] | None],
        is_kept: Sequence[bool],
    ) -> None:
        """Store the blocks of the crystal."""
        super().__init__()
        self.is_kept = np.array(is_kept, dtype=bool)
        self.blocks = blocks
        self.permutations = permutations

    @override
    def collect_spokes(
        self,
        topology: Topology,
        edges: Sequence[EdgeEnds],
        bbs: Sequence[BuildingBlock | None],
        perms: Sequence[NDArray[np.int64] | None],
    ) -> Any:
        """Return the edges as seen from their nodes, with their targets."""
        new = super().collect_spokes(topology, edges, bbs, perms)
        old = super().collect_spokes(
            topology, edges, self.blocks, self.permutations
        )
        places = topology.atoms.positions
        there = places[new.stop] + new.image @ topology.atoms.cell.array
        vectors = there - places[new.start]
        length, wanted, before = (
            np.linalg.norm(x, axis=1, keepdims=True)
            for x in (vectors, new.wanted, old.wanted)
        )
        vectors *= wanted / before
        length *= wanted / before
        is_kept = self.is_kept[new.start][:, np.newaxis]
        return replace(
            new,
            wanted=np.where(is_kept, vectors, new.wanted / wanted * length),
            regular=vectors,
        )
