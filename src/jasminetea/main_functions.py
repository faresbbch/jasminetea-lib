"""Public functions of JasmineTea.

This module contains the core of the JasmineTea library. The functions below are meant
to be used directly by the user, and their tasks focus on quantifying the relevance
and the resolution of a sample, for the analysis of datasets and artificial neural
networks, as defined in Marsili & Roudi (2022) or Grigolon, Franz & Marsili (2016).
"""

import numpy as np
from numpy.typing import NDArray

from . import containers as cnt
from . import engine as eg
from . import errors as err
from .procedures import subset_explorers as sxp

# -------------------------------------------------------------------------------------------------


def FrequencyProfile(sample: NDArray[np.integer]) -> dict[tuple[int, ...], int]:
    r"""Compute the frequency profile of a sample.

    The frequency profile associates each observed state :math:`s` with its number
    of occurrences :math:`k_s`.

    Parameters
    ----------
    sample : ndarray of shape (N, n), dtype int
        Discrete data, with one observation per row and one variable per column.

    Returns
    -------
    frequency_profile : dict[tuple[int, ...], int]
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

    The number of occurrences of all states sums to the sample size:

    .. math:: \sum_s k_s = N

    References
    ----------
    .. [1] S. Grigolon, S. Franz and M. Marsili, "Identifying relevant positions
       in proteins by Critical Variable Selection", Molecular BioSystems 12(7),
       2147-2158 (2016).
    .. [2] M. Marsili and Y. Roudi, "Quantifying relevance in learning and
       inference", Physics Reports (2022).

    Examples
    --------
    >>> import numpy as np
    >>> import jasminetea as jst
    >>> jst.FrequencyProfile(np.array([[0, 1], [0, 1], [1, 0]]))
    {(0, 1): 2, (1, 0): 1}
    """
    err._check_sample(sample)
    return eg._frequency_profile(sample)


# -------------------------------------------------------------------------------------------------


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
    degeneracy_profile : dict[int, int]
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
    .. [1] S. Grigolon, S. Franz and M. Marsili, "Identifying relevant positions
       in proteins by Critical Variable Selection", Molecular BioSystems 12(7),
       2147-2158 (2016).
    .. [2] M. Marsili and Y. Roudi, "Quantifying relevance in learning and
       inference", Physics Reports (2022).

    Examples
    --------
    Four states observed 4, 2, 1 and 1 times: two states occur once (m_1 = 2),
    one twice (m_2 = 1) and one four times (m_4 = 1).

    >>> import numpy as np
    >>> import jasminetea as jst
    >>> sample = np.array([[0, 0], [0, 0], [0, 0], [0, 0],
    ...                    [0, 1], [0, 1], [1, 0], [1, 1]])
    >>> jst.DegeneracyProfile(sample)
    {1: 2, 2: 1, 4: 1}
    """
    err._check_sample(sample)
    return eg._degeneracy_profile(sample)


# -------------------------------------------------------------------------------------------------


def Resolution(sample: NDArray[np.integer]) -> float:
    r"""Compute the resolution of a sample.

    The resolution :math:`H[s]` is the entropy of :math:`s^{(i)}`, the state
    of an observation :math:`i` drawn at random in the sample.

    Parameters
    ----------
    sample : ndarray of shape (N, n), dtype int
        Discrete data, with one observation per row and one variable per column.

    Returns
    -------
    resolution : float
        The resolution :math:`H[s]` of the sample, in bits.

    Raises
    ------
    TypeError
        If ``sample`` is not a numpy array, or if its dtype is not an integer type.
    ValueError
        If ``sample`` is not 2D, or has no row or no column.

    See Also
    --------
    Relevance : Entropy :math:`H[K]` of :math:`k_{s^{(i)}}`.
    ResRel : Resolution and relevance computed together.
    DegeneracyProfile : Number of states :math:`m_k` observed exactly :math:`k` times.

    Notes
    -----
    A row drawn at random from the sample belongs to a state :math:`s` with
    probability :math:`k_s / N`, with :math:`k_s` the number of occurrences of
    the state :math:`s`. The resolution is the entropy of this distribution:

    .. math::

       H[s] = -\sum_s \frac{k_s}{N} \log_2 \frac{k_s}{N} \tag{1}

    Grouping the states by their number of occurrences :math:`k`,
    with :math:`m_k` the number of states observed exactly :math:`k` times,
    gives equivalently:

    .. math::

       H[s] = -\sum_k \frac{k \times m_k}{N} \log_2 \frac{k}{N} \tag{2}

    Logarithms are in base 2, so the resolution is expressed in bits. Marsili &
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
    Four states :math:`s_1`, :math:`s_2`, :math:`s_3`, :math:`s_4` are observed
    :math:`k_{s_1} = 4`, :math:`k_{s_2} = 2`, :math:`k_{s_3} = 1`, :math:`k_{s_4} = 1`
    times.

    The first formula (1) gives:

    .. math::

       H[s] = -\left(\frac{4}{8} \log_2 \frac{4}{8}
              + \frac{2}{8} \log_2 \frac{2}{8}
              + \frac{1}{8} \log_2 \frac{1}{8}
              + \frac{1}{8} \log_2 \frac{1}{8}\right)
              = 1.75

    Knowing that the frequency class :math:`k = 1` contains the states :math:`\{s_3, s_4\}`
    and covers 2 observations, :math:`k = 2` contains the states :math:`\{s_2\}`
    and covers 2 observations, :math:`k = 4` contains the states :math:`\{s_1\}`
    and covers 4 observations, the second formula (2) allows us to compute:

    .. math::

       H[s] = -\left(\frac{2}{8} \log_2 \frac{1}{8}
              + \frac{2}{8} \log_2 \frac{2}{8}
              + \frac{4}{8} \log_2 \frac{4}{8}\right)
              = 1.75

    >>> import numpy as np
    >>> import jasminetea as jst
    >>> sample = np.array([[0, 0], [0, 0], [0, 0], [0, 0],
    ...                    [0, 1], [0, 1], [1, 0], [1, 1]])
    >>> jst.Resolution(sample)
    1.75
    """
    err._check_sample(sample)
    return eg._resolution(sample)


# -------------------------------------------------------------------------------------------------


def Relevance(sample: NDArray[np.integer]) -> float:
    r"""Compute the relevance of a sample.

    The relevance :math:`H[K]` is the entropy of :math:`k_{s^{(i)}}`, the number
    of occurrences of the state of an observation :math:`i` drawn at random in the
    sample.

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
    Resolution : Entropy :math:`H[s]` of the states.
    ResRel : Resolution and relevance computed together.
    DegeneracyProfile : Number of states :math:`m_k` observed exactly :math:`k` times.

    Notes
    -----
    With :math:`m_k` the number of states observed exactly :math:`k` times, a
    row drawn at random from the sample belongs to a state observed :math:`k`
    times with probability :math:`k \times m_k / N`. The relevance is the
    entropy of this distribution:

    .. math:: H[K] = -\sum_k \frac{k \times m_k}{N} \log_2 \frac{k \times m_k}{N}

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
    Four states :math:`s_1`, :math:`s_2`, :math:`s_3`, :math:`s_4` are observed
    :math:`k_{s_1} = 4`, :math:`k_{s_2} = 2`, :math:`k_{s_3} = 1`, :math:`k_{s_4} = 1`
    times.

    The frequency class :math:`k = 1` contains the states :math:`\{s_3, s_4\}`
    and covers 2 observations.
    The frequency class :math:`k = 2` contains the states :math:`\{s_2\}`
    and covers 2 observations.
    The frequency class :math:`k = 4` contains the states :math:`\{s_1\}`
    and covers 4 observations.

    .. math::

       H[K] = -\left(\frac{2}{8} \log_2 \frac{2}{8}
              + \frac{2}{8} \log_2 \frac{2}{8}
              + \frac{4}{8} \log_2 \frac{4}{8}\right)
              = 1.5

    >>> import numpy as np
    >>> import jasminetea as jst
    >>> sample = np.array([[0, 0], [0, 0], [0, 0], [0, 0],
    ...                    [0, 1], [0, 1], [1, 0], [1, 1]])
    >>> jst.Relevance(sample)
    1.5

    If all rows are distinct, every state is observed once, so the relevance is zero.

    >>> jst.Relevance(np.array([[0, 1], [1, 0], [1, 1]]))
    0.0
    """
    err._check_sample(sample)
    return eg._relevance(sample)


# -------------------------------------------------------------------------------------------------


def ResRel(sample: NDArray[np.integer]) -> tuple[float, float]:
    r"""Compute the resolution and the relevance of a sample.

    The resolution :math:`H[s]` is the entropy of :math:`s^{(i)}`, the state
    of an observation :math:`i` drawn at random in the sample.

    The relevance :math:`H[K]` is the entropy of :math:`k_{s^{(i)}}`, the number
    of occurrences of the state of an observation :math:`i` drawn at random in the
    sample.

    Parameters
    ----------
    sample : ndarray of shape (N, n), dtype int
        Discrete data, with one observation per row and one variable per column.

    Returns
    -------
    resolution : float
        The resolution :math:`H[s]` of the sample, in bits.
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
    Resolution : Entropy :math:`H[s]` of the states.
    Relevance : Entropy :math:`H[K]` of :math:`k_{s^{(i)}}`.
    DegeneracyProfile : Number of states :math:`m_k` observed exactly :math:`k` times.

    Notes
    -----
    **Resolution**

    A row drawn at random from the sample belongs to a state :math:`s` with
    probability :math:`k_s / N`, with :math:`k_s` the number of occurrences of
    the state :math:`s`. The resolution is the entropy of this distribution:

    .. math::

       H[s] = -\sum_s \frac{k_s}{N} \log_2 \frac{k_s}{N} \tag{1}

    Grouping the states by their number of occurrences :math:`k`,
    with :math:`m_k` the number of states observed exactly :math:`k` times,
    gives equivalently:

    .. math::

       H[s] = -\sum_k \frac{k \times m_k}{N} \log_2 \frac{k}{N} \tag{2}

    **Relevance**

    A row drawn at random from the sample belongs to a state observed :math:`k`
    times with probability :math:`k \times m_k / N`. The relevance is the
    entropy of this distribution:

    .. math::

       H[K] = -\sum_k \frac{k \times m_k}{N} \log_2 \frac{k \times m_k}{N} \tag{3}

    In practice, our algorithm uses (2) and (3) that both sum
    over :math:`k`. Using (1) would require summing over :math:`s` for the resolution
    and over :math:`k` for the relevance, which is suboptimal.

    Logarithms are in base 2, so the resolution and the relevance are expressed in bits.
    Marsili & Roudi [2]_ use natural logarithms (nats).

    References
    ----------
    .. [1] S. Grigolon, S. Franz and M. Marsili, "Identifying relevant positions
       in proteins by Critical Variable Selection", Molecular BioSystems 12(7),
       2147-2158 (2016).
    .. [2] M. Marsili and Y. Roudi, "Quantifying relevance in learning and
       inference", Physics Reports (2022).

    Examples
    --------
    Four states :math:`s_1`, :math:`s_2`, :math:`s_3`, :math:`s_4` are observed
    :math:`k_{s_1} = 4`, :math:`k_{s_2} = 2`, :math:`k_{s_3} = 1`, :math:`k_{s_4} = 1`
    times.

    The frequency class :math:`k = 1` contains the states :math:`\{s_3, s_4\}`
    and covers 2 observations.
    The frequency class :math:`k = 2` contains the states :math:`\{s_2\}`
    and covers 2 observations.
    The frequency class :math:`k = 4` contains the states :math:`\{s_1\}`
    and covers 4 observations.

    According to (2):

    .. math::

       H[s] = -\left(\frac{2}{8} \log_2 \frac{1}{8}
              + \frac{2}{8} \log_2 \frac{2}{8}
              + \frac{4}{8} \log_2 \frac{4}{8}\right)
              = 1.75

    According to (3):

    .. math::

       H[K] = -\left(\frac{2}{8} \log_2 \frac{2}{8}
              + \frac{2}{8} \log_2 \frac{2}{8}
              + \frac{4}{8} \log_2 \frac{4}{8}\right)
              = 1.5

    >>> import numpy as np
    >>> import jasminetea as jst
    >>> sample = np.array([[0, 0], [0, 0], [0, 0], [0, 0],
    ...                    [0, 1], [0, 1], [1, 0], [1, 1]])
    >>> jst.ResRel(sample)
    (1.75, 1.5)
    """
    err._check_sample(sample)
    return eg._res_rel(sample)


# -------------------------------------------------------------------------------------------------


def CVS(sample: NDArray[np.integer], subsetSize: int=1,
        iterLimit: int=100, stagnationLimit: int=10,
        subsetExplorerName: str='RandomFeatureReplacement') -> cnt.CVSResult:
    r"""Run the Critical Variable Selection algorithm.

    This heuristic algorithm searches for the subsets of variables of a given size
    (``subsetSize``) whose relevance :math:`H[K]` is maximal, following
    Grigolon, Franz & Marsili [1]_.

    Parameters
    ----------
    sample : ndarray of shape (N, n), dtype int
        Discrete data, with one observation per row and one variable per column.
    subsetSize : int, default 1
        Number of variables in each explored subset. Must be smaller than the number of
        variables :math:`n`.
    iterLimit : int, default 100
        Maximal number of subsets proposed during the search.
    stagnationLimit : int, default 10
        Maximal number of consecutive proposals that do not strictly increase the
        relevance. The search stops when this number is reached.
    subsetExplorerName : str, default 'RandomFeatureReplacement'
        Name of the function, in the module ``jasminetea.procedures.subset_explorers``,
        that proposes the next subset. ``'RandomFeatureReplacement'`` replaces one
        variable of the current subset, chosen at random, by a variable outside of it,
        also chosen at random.

    Returns
    -------
    CVSResult
        Result of the search. Its attribute ``relevance`` is the maximal relevance found,
        in bits, and its property ``solutions`` gives the distinct subsets that reach it.

    Raises
    ------
    TypeError
        If ``sample`` is not a numpy array, or if its dtype is not an integer type.
        If ``subsetSize``, ``iterLimit`` or ``stagnationLimit`` is not an integer.
        If ``subsetExplorerName`` is not a string.
    ValueError
        If ``sample`` is not 2D, or has no row or no column.
        If ``iterLimit`` or ``stagnationLimit`` is not positive.
        If ``subsetSize`` is not positive, or is not smaller than :math:`n`.
        If ``subsetExplorerName`` is not the name of an available subset explorer.

    See Also
    --------
    Relevance : Relevance :math:`H[K]` of a sample.
    CVSResult : Object returned by this function.

    Notes
    -----
    The search starts from a subset of length ``subsetSize`` drawn at random. At each
    step, the subset explorer proposes a new subset, and the relevance of the sample
    restricted to the new subset of variables is computed:

    - if the relevance increases, the new subset is accepted and the stagnation counter
      is reset to zero;
    - if the relevance is unchanged, the new subset is accepted and the stagnation counter
      increases by one;
    - if the relevance decreases, the new subset is rejected and the stagnation counter
      increases by one.

    The search stops after ``iterLimit`` proposals, or when the stagnation counter reaches
    ``stagnationLimit``. The returned solutions are the subsets visited since the last
    increase of the relevance, which all share the maximal relevance found.

    Since the search is random and local, it may stop on a local maximum: the result is
    not guaranteed to be the global maximum, and two runs can give different results.
    Grigolon, Franz & Marsili [1]_ repeat the search several times and count how often
    each variable is selected. This function performs a single search.

    References
    ----------
    .. [1] S. Grigolon, S. Franz and M. Marsili, "Identifying relevant positions
       in proteins by Critical Variable Selection", Molecular BioSystems 12(7),
       2147-2158 (2016).
    .. [2] M. Marsili and Y. Roudi, "Quantifying relevance in learning and
       inference", Physics Reports (2022).

    Examples
    --------
    >>> import random
    >>> import numpy as np
    >>> import jasminetea as jst
    >>> sample = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0],
    ...                    [0, 1, 0, 1], [0, 1, 0, 1], [1, 0, 1, 1], [1, 1, 0, 1]])
    >>> random.seed(0)  # makes the random search reproducible
    >>> result = jst.CVS(sample, subsetSize=2, stagnationLimit=30)
    >>> result
    CVSResult(relevance=1.5, subset_size=2)

    >>> result.solutions
    ((0, 1),)
    """
    err._check_sample(sample)
    err._check_positive_int_parameter(stagnationLimit)
    err._check_positive_int_parameter(iterLimit)
    err._check_subsetsize(sample, subsetSize)
    err._check_function_in_module(sxp, subsetExplorerName, searchWithoutPrefix=True)

    subsetExplorerName = '_' + subsetExplorerName #add the local function prefix
    subsetExplorer = getattr(sxp, subsetExplorerName) # retrieve the explorer function

    rel, last_plateau = eg._cvs(sample, subsetSize, iterLimit, stagnationLimit, subsetExplorer)

    return cnt.CVSResult(relevance=rel, visited_subsets=tuple(last_plateau),
                         subset_size=subsetSize, sample=sample)
