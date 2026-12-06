"""Subset Explorers Module.

Each function receives the indices of all variables and the current subset, and
returns a new subset, without modifying the one it receives. The functions never
return any measure: they only propose moves in the space of subsets, so that new
explorers can be added without changing the rest of JasmineTea.
"""

import random as rd

# -------------------------------------------------------------------------------------------------


def _RandomFeatureReplacement(features, subset):

    subsetBar = list(set(features)-set(subset))

    selectIn = rd.choice(subset)
    selectOut = rd.choice(subsetBar)

    return list(set(subset)-{selectIn}|{selectOut})
