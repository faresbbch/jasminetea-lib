"""Tests of the public functions of JasmineTea."""

import random

import numpy as np
import pytest

import jasminetea as jst

# Reference sample: 4 states observed k_s = 4, 2, 1, 1 times
SAMPLE = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 1], [0, 1], [1, 0], [1, 1]])

# Sample where the pair of variables (0, 1) is the only one of maximal relevance
CVS_SAMPLE = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0],
                       [0, 1, 0, 1], [0, 1, 0, 1], [1, 0, 1, 1], [1, 1, 0, 1]])


# -------------------------------------------------------------------------------------------------
# Profiles


def test_frequency_profile():
    """Each state is associated with its number of occurrences k_s."""
    assert jst.FrequencyProfile(SAMPLE) == {(0, 0): 4, (0, 1): 2, (1, 0): 1, (1, 1): 1}


def test_degeneracy_profile():
    """Each k is associated with the number m_k of states observed k times."""
    assert jst.DegeneracyProfile(SAMPLE) == {1: 2, 2: 1, 4: 1}


def test_profiles_sum_to_n():
    """The sum of k_s and the sum of k * m_k both equal the number of observations."""
    n_obs = SAMPLE.shape[0]
    assert sum(jst.FrequencyProfile(SAMPLE).values()) == n_obs
    assert sum(k * m for k, m in jst.DegeneracyProfile(SAMPLE).items()) == n_obs


# -------------------------------------------------------------------------------------------------
# Resolution and relevance


def test_reference_values():
    """The reference sample has H[s] = 1.75 and H[K] = 1.5 bits."""
    assert jst.Resolution(SAMPLE) == pytest.approx(1.75)
    assert jst.Relevance(SAMPLE) == pytest.approx(1.5)


def test_resrel_matches_separate_functions():
    """ResRel gives the same values as Resolution and Relevance."""
    res, rel = jst.ResRel(SAMPLE)
    assert res == pytest.approx(jst.Resolution(SAMPLE))
    assert rel == pytest.approx(jst.Relevance(SAMPLE))


def test_single_state():
    """A sample where every observation is the same has H[s] = H[K] = 0."""
    sample = np.zeros((5, 3), dtype=int)
    assert jst.ResRel(sample) == pytest.approx((0.0, 0.0))


def test_all_states_distinct():
    """A sample where every observation is different has H[s] = log2(N) and H[K] = 0."""
    sample = np.array([[0, 1], [1, 0], [1, 1]])
    assert jst.Resolution(sample) == pytest.approx(np.log2(3))
    assert jst.Relevance(sample) == pytest.approx(0.0)


# -------------------------------------------------------------------------------------------------
# Critical Variable Selection


def test_cvs_finds_most_relevant_pair():
    """CVS finds the pair (0, 1), the only one with a relevance of 1.5 bits."""
    random.seed(0)
    result = jst.CVS(CVS_SAMPLE, subsetSize=2, stagnationLimit=30)
    assert result.relevance == pytest.approx(1.5)
    assert result.solutions == ((0, 1),)
    assert result.feature_counts.tolist() == [1, 1, 0, 0]


def test_cvs_solutions_have_the_requested_size():
    """Every solution contains subsetSize distinct variables."""
    random.seed(0)
    result = jst.CVS(CVS_SAMPLE, subsetSize=3)
    for subset in result.solutions:
        assert len(set(subset)) == 3


# -------------------------------------------------------------------------------------------------
# Input checks


@pytest.mark.parametrize("sample", [
    [[0, 1], [1, 0]],                 # not a numpy array
    np.array([[0.5, 1.0]]),           # floats
    np.array([[True, False]]),        # booleans
])
def test_invalid_sample_type(sample):
    """A sample that is not a numpy array of integers raises a TypeError."""
    with pytest.raises(TypeError):
        jst.Relevance(sample)


@pytest.mark.parametrize("sample", [
    np.array([0, 1, 1]),              # 1D
    np.empty((0, 2), dtype=int),      # no row
    np.empty((2, 0), dtype=int),      # no column
])
def test_invalid_sample_shape(sample):
    """A sample that is not 2D, or that is empty, raises a ValueError."""
    with pytest.raises(ValueError):
        jst.Relevance(sample)


def test_cvs_invalid_parameters():
    """CVS rejects an invalid subset size or an unknown subset explorer."""
    with pytest.raises(ValueError):
        jst.CVS(CVS_SAMPLE, subsetSize=5)
    with pytest.raises(ValueError):
        jst.CVS(CVS_SAMPLE, subsetSize=0)
    with pytest.raises(ValueError):
        jst.CVS(CVS_SAMPLE, subsetExplorerName="UnknownExplorer")
    with pytest.raises(TypeError):
        jst.CVS(CVS_SAMPLE, iterLimit=1.5)