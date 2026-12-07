"""Containers Module.

This module defines the objects returned by some functions of JasmineTea. Each
container stores the raw results of a computation, and derives the other
quantities on demand, so that a single object serves every use.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from . import engine as eg

# -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CVSResult:
    """Result of a Critical Variable Selection run.

    Attributes
    ----------
    relevance : float
        Relevance :math:`H[K]` of the subsets of the last plateau, in bits.
    visited_subsets : tuple[tuple[int, ...], ...]
        Subsets visited on the last plateau of CVS, in order of visit,
        duplicates included. Each subset is a sorted tuple of column indices.
    subset_size : int
        Number of features (columns) in each subset.
    sample : ndarray of shape (N, n), dtype int
        Discrete data, with one observation per row and one variable per column.
    """

    relevance: float
    visited_subsets: tuple[tuple[int, ...], ...] = field(repr=False)
    subset_size: int
    sample: NDArray[np.integer] = field(repr=False, compare=False)

    @property
    def solutions(self) -> tuple[tuple[int, ...], ...]:
        """Distinct maximally relevant subsets."""
        return tuple(set(self.visited_subsets))

    @property
    def feature_counts(self) -> np.ndarray:
        """Number of solutions containing each variable, indexed by column."""
        indices = [i for subset in self.solutions for i in subset]
        return np.bincount(indices, minlength=self.sample.shape[1])

    def resolutions(self) -> dict[tuple[int, ...], float]:
        """Compute the resolution of each solution.

        Returns
        -------
        dict[tuple[int, ...], float]
            Dictionary associating each solution with the resolution :math:`H[s]`, in bits,
            of the sample restricted to its variables.
        """
        return {subset: eg._resolution(eg._subsampling(self.sample, subset))
                for subset in self.solutions}
