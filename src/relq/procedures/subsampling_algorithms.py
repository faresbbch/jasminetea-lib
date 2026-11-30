"""Subsampling Algorithms 

This module contains the strategies used to explore subsamples, in order to trace how resolution and relevance evolve. It only produces subsamples and never computes the measures itself, so that new algorithms can be added without modifying main_functions.py.
"""

import numpy as np
import random as rd

def RandomFeatureReplacement(features, subset):

    subsetBar = list(set(features)-set(subset))

    selectIn = rd.choice(subset)
    selectOut = rd.choice(subsetBar)

    return list(set(subset)-{selectIn}|{selectOut})


