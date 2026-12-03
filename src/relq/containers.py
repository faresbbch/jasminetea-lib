"""Containers Module.

This module defines the objects returned by some functions of RelQ. Each
container stores the raw results of a computation, and derives the other
quantities on demand, so that a single object serves every use.
"""

from dataclasses import dataclass, field

import numpy as np

# -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CVSResult:
    """Result of a Critical Variable Selection run.

    Attributes
    ----------
    relevance : float
        Relevance :math:`H[K]` of the subsets of the last plateau, in bits.
    visited_subsets : tuple[tuple[int, ...], ...]
        Subsets visited on the last plateau, in order of visit, duplicates
        included. Each subset is a sorted tuple of column indices.
    n_features : int
        Total number of variables (columns) of the sample.
    """

    relevance: float
    visited_subsets: tuple[tuple[int, ...], ...] = field(repr=False)
    n_features: int

    @property
    def solutions(self) -> tuple[tuple[int, ...], ...]:
        """Distinct subsets of the last plateau, in order of first visit."""
        return tuple(dict.fromkeys(self.visited_subsets))

    @property
    def feature_counts(self) -> np.ndarray:
        """Number of solutions containing each variable, indexed by column."""
        indices = [i for subset in self.solutions for i in subset]
        return np.bincount(indices, minlength=self.n_features)