"""Core functions of relq: resolution and relevance.

This module contains the core of the relq library. The functions below are meant to be used directly by the user, and their tasks focus on quantifying the relevance and the resolution of a sample, for the analysis of datasets and artificial neural networks, as defined in Marsili & Roudi (2022) or Grigolon, Franz & Marsili (2016).
"""

from . import assertions as asrt, engine as eg
from .procedures import subsampling_algorithms as ssa

def FrequencyProfile(sample): # K(I) = {state : k_s (number of states similar to s)}
    asrt.check_sample(sample)
    return eg._frequency_profile(sample)

def DegeneracyProfile(sample): # m(I) = {k : m_k (number of states with a frequency k)}
    asrt.check_sample(sample)
    return eg._degeneracy_profile(sample)

def Relevance(sample): # H_K(I) = relevance
    asrt.check_sample(sample)
    return eg._relevance(sample)

def Resolution(sample): # H_S(I) = resolution = entropy of s
    asrt.check_sample(sample)
    return eg._resolution(sample)

def ResRel(sample): # H_S(I) & H_K(I)
    
    asrt.check_sample(sample)
    return eg._res_rel(sample)

def CVS(sample, subsetSize=1, iterLimit=100, stagnationLimit=10, keepDuplicates=False, subsetSelectorName='RandomFeatureReplacement'):
    '''
    Critical Variable Selection
    '''

    asrt.check_sample(sample)
    asrt.check_positive_int_parameter(stagnationLimit)
    asrt.check_positive_int_parameter(iterLimit)
    asrt.check_subsetsize(sample, subsetSize)
    asrt.check_function_in_module(ssa, subsetSelectorName)
    asrt.check_bool_parameter(keepDuplicates)
    
    subsetSelector = getattr(ssa, subsetSelectorName)

    maxRel, maxRelSubsamps =  eg._cvs(sample, subsetSize, iterLimit, stagnationLimit, subsetSelector)

    if keepDuplicates:
        return maxRel, maxRelSubsamps
    else:
        return maxRel, list(set(maxRelSubsamps))
