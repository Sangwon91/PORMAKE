import numpy as np
import pytest

from pormake.assembly.equivalence import Arrangement, _most_regular, max_energy


class TestChoice:
    @staticmethod
    def arrangement(energy, n_kinds, swapped=0, n_operations=1):
        return Arrangement(
            np.arange(6) < swapped,
            np.zeros(6),
            energy,
            n_kinds,
            n_kinds,
            n_operations,
        )

    def test_the_most_regular_one_within_the_limit(self):
        good, better, too_much = (
            self.arrangement(10, 3),
            self.arrangement(12, 1),
            self.arrangement(20, 1, n_operations=48),
        )
        limit = max_energy(10, 6)
        assert limit == pytest.approx(13.8)
        assert _most_regular([good, better, too_much], limit) is better

    def test_more_operations_are_not_worth_a_higher_energy(self):
        low, equal, high = (
            self.arrangement(10, 1, n_operations=24),
            self.arrangement(11, 1, n_operations=48),
            self.arrangement(12, 1, n_operations=96),
        )
        assert _most_regular([high, low], 20) is low
        assert _most_regular([high, low, equal], 20) is equal

    @pytest.mark.parametrize("noise", [-1e-9, 0, 1e-9])
    def test_the_first_of_equal_ones(self, noise):
        first, second = self.arrangement(10, 1), self.arrangement(10 + noise, 1)
        assert _most_regular([first, second], 10 + noise) is first

    def test_ends_are_not_swapped_without_need(self):
        kept = self.arrangement(11, 1)
        swapped = self.arrangement(10, 1, swapped=3)
        assert _most_regular([swapped, kept], 20) is kept

    def test_linkers_that_all_differ_are_not_regular(self):
        assert _most_regular([self.arrangement(1, 6)], 20) is None
        assert _most_regular([], 20) is None
