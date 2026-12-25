"""Scale the net of a crystal by what exchanged blocks change.

:class:`~pormake.assembly.scaler.Scaler` assumes that the connection points of a node lie on
the straight lines to its neighbors. In a crystal they often do not, because linkers
are bent and nodes tilted. The lengths and angles of its net are known, however.
"""

from dataclasses import replace

import numpy as np

from ..assembly.scaler import Scaler


class CrystalScaler(Scaler):
    """Scaler that takes lengths and angles from the net itself.

    Edges become longer or shorter by the same factor as the blocks along
    them. The angles at a node stay as they are unless the node was exchanged.
    So nothing changes if all blocks are those of the crystal.

    Parameters
    ----------
    slots : list of Slot
        The blocks of the crystal for all slots of its net.
    is_kept : sequence of bool
        For every slot whether its block is still that of the crystal.
    """

    def __init__(self, slots, is_kept):
        """Store the blocks of the crystal."""
        super().__init__()
        self.is_kept = np.array(is_kept, dtype=bool)
        self.blocks = [slot.block for slot in slots]
        self.permutations = [slot.permutation for slot in slots]

    def collect_spokes(self, topology, edges, bbs, perms):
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
