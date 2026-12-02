"""Engine Module.

This module contains low-level codes that are not meant to be called by the user.
Isolating them here keeps the main modules short and easy to read.
"""

import random as rd

import numpy as np

# -------------------------------------------------------------------------------------------------


def _subsampling(sample, subset):
    return sample[:, subset]


# -------------------------------------------------------------------------------------------------


def _frequency_profile(sample): # K(I) = {s : k_s (number of states similar to s)}

    # Unique rows (= states s) and how many times each one appears (= k_s)
    states, k_s = np.unique(sample, axis=0, return_counts=True)
    # Rows become tuples so they can be used as dictionary keys
    return dict(zip(map(tuple, states.tolist()), k_s.tolist()))


# -------------------------------------------------------------------------------------------------


def _degeneracy_profile(sample): # m(I) = {k : m_k (number of states with a frequency k)}

    # Distinct frequencies k and how many states have each one (= m_k)
    k, m_k = np.unique(list(_frequency_profile(sample).values()), return_counts=True)
    return dict(zip(k.tolist(), m_k.tolist()))


# -------------------------------------------------------------------------------------------------


def _resolution(sample): # H_S(I) = resolution = entropy of s

    m_I = _degeneracy_profile(sample)
    N = sample.shape[0]

    k = np.array(list(m_I.keys()))
    m_k = np.array(list(m_I.values()))

    q1 = k * m_k / N
    q2 = k / N
    
    return float(-(q1 * np.log2(q2)).sum()) + 0.0


# -------------------------------------------------------------------------------------------------


def _relevance(sample): # H_K(I) = relevance

    m_I = _degeneracy_profile(sample)
    N = sample.shape[0]

    k = np.array(list(m_I.keys()))
    m_k = np.array(list(m_I.values()))

    q = k * m_k / N
    
    return float(-(q * np.log2(q)).sum()) + 0.0


# -------------------------------------------------------------------------------------------------


def _res_rel(sample): # H_S(I) & H_K(I)

    m_I = _degeneracy_profile(sample)
    N = sample.shape[0]

    k = np.array(list(m_I.keys()))
    m_k = np.array(list(m_I.values()))

    q1 = k * m_k / N
    q2 = k / N

    res = float(-(q1 * np.log2(q2)).sum()) + 0.0
    rel = float(-(q1 * np.log2(q1)).sum()) + 0.0

    return res, rel


# -------------------------------------------------------------------------------------------------


def _cvs(sample, subsetSize, iterLimit, stagnationLimit, subsetSelector):

    features = range(sample.shape[1])
    subset = tuple(sorted(rd.sample(features, subsetSize)))
    subsample = _subsampling(sample, subset)
    rel = _relevance(subsample)

    i = 0
    s = 0
    last_plateau = [subset]

    while i < iterLimit and s < stagnationLimit:

        new_subset = tuple(sorted(subsetSelector(features, subset)))
        new_subsample = _subsampling(sample, new_subset)
        new_rel = _relevance(new_subsample)

        if rel > new_rel:
            s+=1

        elif rel == new_rel:
            s+=1
            last_plateau.append(new_subset)
            
            subset = new_subset
            rel = new_rel
            
        else:
            s=0
            last_plateau = [new_subset]

            subset = new_subset
            rel = new_rel

        i+=1

    return rel, last_plateau
