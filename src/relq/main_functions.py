"""Core functions of relq: resolution and relevance.

This module contains the core of the relq library. The functions below are meant to be used directly by the user, and their tasks focus on quantifying the relevance and the resolution of a sample, for the analysis of datasets and artificial neural networks, as defined in Marsili & Roudi (2022) or Grigolon, Franz & Marsili (2016).
"""

import numpy as np
from numpy.typing import NDArray

from . import errors as err
from . import engine as eg
from .procedures import subsampling_algorithms as ssa


def FrequencyProfile(sample: NDArray[np.integer]) -> dict[tuple[int, ...], int]:
    r"""Compute the frequency profile of a sample.

    The frequency profile associates each observed state :math:`s` with its number 
    "of occurrences :math:`k_s`.

    Parameters
    ----------
    sample : ndarray of shape (N, n), dtype int
        Discrete data, with one observation per row and one variable per column.

    Returns
    -------
    dict[tuple[int, ...], int]
        Each observed state :math:`s`, as a tuple, mapped to its number of
        occurrences :math:`k_s`.

    Raises
    ------
    TypeError
        If ``sample`` is not a numpy array, or if its dtype is not an integer type.
    ValueError
        If ``sample`` is not 2D, or has no row or no column.

    See Also
    --------
    DegeneracyProfile : Number of states observed exactly k times.

    Notes
    -----
    :math:`k_s` is the number of times the state :math:`s` is observed in the
    sample, where :math:`s^{(i)}` denotes the :math:`i`-th observation (row):

    .. math:: k_s = \sum_{i=1}^{N} \delta_{s^{(i)}, s}

    The number of occurrences of all states sum to the sample size:

    .. math:: \sum_s k_s = N

    References
    ----------
    .. [1] S. Grigolon, S. Franz and M. Marsili, "Identifying relevant positions in proteins by Critical Variable Selection", Molecular BioSystems 12(7), 2147-2158 (2016).
    .. [2] M. Marsili and Y. Roudi, "Quantifying relevance in learning and inference", Physics Reports (2022).

    Examples
    --------
    >>> import numpy as np
    >>> import relq
    >>> relq.FrequencyProfile(np.array([[0, 1], [0, 1], [1, 0]]))
    {(0, 1): 2, (1, 0): 1}
    """
    err._check_sample(sample)
    return eg._frequency_profile(sample)

def DegeneracyProfile(sample: NDArray[np.integer]) -> dict[int, int]:
    r"""Compute the degeneracy profile of a sample.

    The degeneracy profile associates each observed frequency :math:`k` with :math:`m_k`, 
    the number of distinct states that occur exactly :math:`k` times in the sample.

    Parameters
    ----------
    sample : ndarray of shape (N, n), dtype int
        Discrete data, with one observation per row and one variable per column.

    Returns
    -------
    dict[int, int]
        Each observed frequency :math:`k` mapped to the number of states
        :math:`m_k` observed exactly :math:`k` times.

    Raises
    ------
    TypeError
        If ``sample`` is not a numpy array, or if its dtype is not an integer type.
    ValueError
        If ``sample`` is not 2D, or has no row or no column.

    See Also
    --------
    FrequencyProfile : Number of occurrences :math:`k_s` of each state.
    Relevance : Entropy of the frequency classes, computed from :math:`m_k`.

    Notes
    -----
    :math:`m_k` counts states, not rows. With :math:`k_s` the number of times
    the state :math:`s` is observed:

    .. math:: m_k = \sum_s \delta_{k_s, k}

    The states observed :math:`k` times cover :math:`k \times m_k` rows of the sample,
    so that:

    .. math:: \sum_k k \times m_k = N

    and :math:`\sum_k m_k` is the number of distinct states in the sample.

    References
    ----------
    .. [1] S. Grigolon, S. Franz and M. Marsili, "Identifying relevant positions in proteins by Critical Variable Selection", Molecular BioSystems 12(7), 2147-2158 (2016).
    .. [2] M. Marsili and Y. Roudi, "Quantifying relevance in learning and inference", Physics Reports (2022).

    Examples
    --------
    Four states observed 4, 2, 1 and 1 times: two states occur once (m_1 = 2),
    one twice (m_2 = 1) and one four times (m_4 = 1).

    >>> import numpy as np
    >>> import relq
    >>> sample = np.array([[0, 0], [0, 0], [0, 0], [0, 0],
    ...                    [0, 1], [0, 1], [1, 0], [1, 1]])
    >>> relq.DegeneracyProfile(sample)
    {1: 2, 2: 1, 4: 1}
    """
    err._check_sample(sample)
    return eg._degeneracy_profile(sample)

def Relevance(sample: NDArray[np.integer]) -> float:
    r"""Compute the relevance of a sample.

    The relevance :math:`H[K]` is the entropy of the frequencies with which 
    states are observed: it measures how diverse the numbers of occurrences 
    :math:`k_s` are across states.

    Parameters
    ----------
    sample : ndarray of shape (N, n), dtype int
        Discrete data, with one observation per row and one variable per column.

    Returns
    -------
    relevance : float
        The relevance :math:`H[K]` of the sample, in bits.

    Raises
    ------
    TypeError
        If ``sample`` is not a numpy array, or if its dtype is not an integer type.
    ValueError
        If ``sample`` is not 2D, or has no row or no column.

    See Also
    --------
    Resolution : Entropy :math:`H[S]` of the states.
    ResRel : Resolution and relevance computed together.
    DegeneracyProfile : Number of states :math:`m_k` observed exactly :math:`k` times.

    Notes
    -----
    With :math:`m_k` the number of states observed exactly :math:`k` times, a
    row drawn at random from the sample belongs to a state observed :math:`k`
    times with probability :math:`k \times m_k / N`. The relevance is the
    entropy of this distribution:

    .. math:: H[K] = -\sum_k \frac{k \times m_k}{N} \log_2 \frac{k \times m_k}{N}

    It satisfies :math:`0 \leq H[K] \leq H[S]`. It is zero when all states are
    observed the same number of times, for instance when all rows are distinct.

    Logarithms are in base 2, so the relevance is expressed in bits. Marsili &
    Roudi [2]_ use natural logarithms (nats).

    References
    ----------
    .. [1] S. Grigolon, S. Franz and M. Marsili, "Identifying relevant positions
       in proteins by Critical Variable Selection", Molecular BioSystems 12(7),
       2147-2158 (2016).
    .. [2] M. Marsili and Y. Roudi, "Quantifying relevance in learning and
       inference", Physics Reports (2022).

    Examples
    --------
    Four states observed 4, 2, 1 and 1 times: the frequency classes k = 1, 2
    and 4 cover 2, 2 and 4 of the 8 rows.

    >>> import numpy as np
    >>> import relq
    >>> sample = np.array([[0, 0], [0, 0], [0, 0], [0, 0],
    ...                    [0, 1], [0, 1], [1, 0], [1, 1]])
    >>> relq.Relevance(sample)
    1.5

    All rows distinct: every state is observed once, so the relevance is zero.

    >>> relq.Relevance(np.array([[0, 1], [1, 0], [1, 1]]))
    0.0
    """
    err._check_sample(sample)
    return eg._relevance(sample)

def Resolution(sample: NDArray[np.integer]) -> float: # H_S(I) = resolution = entropy of s
    err._check_sample(sample)
    return eg._resolution(sample)

def ResRel(sample: NDArray[np.integer]) -> tuple[float, float] : # H_S(I) & H_K(I)
    
    err._check_sample(sample)
    return eg._res_rel(sample)

def CVS(sample: NDArray[np.integer], subsetSize: int=1, iterLimit: int=100, stagnationLimit: int=10, keepDuplicates: bool=False, subsetSelectorName: str='RandomFeatureReplacement'): # Critical Variable Selection algorithm
    """
    Critical Variable Selection algorithm
    """
    err._check_sample(sample)
    err._check_positive_int_parameter(stagnationLimit)
    err._check_positive_int_parameter(iterLimit)
    err._check_subsetsize(sample, subsetSize)
    err._check_function_in_module(ssa, subsetSelectorName)
    err._check_bool_parameter(keepDuplicates)
    
    subsetSelector = getattr(ssa, subsetSelectorName)

    maxRel, maxRelSubsamps = eg._cvs(sample, subsetSize, iterLimit, stagnationLimit, subsetSelector)

    if keepDuplicates:
        return maxRel, maxRelSubsamps
    else:
        return maxRel, list(set(maxRelSubsamps))
