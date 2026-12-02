"""RelQ: information-theoretic toolbox for resolution and relevance.

This file defines what the user gets with ``import relq``: it exposes
the public functions of the library.
"""

from .main_functions import CVS, DegeneracyProfile, FrequencyProfile, Relevance, Resolution, ResRel

__all__ = ["FrequencyProfile", "DegeneracyProfile", "Relevance", "Resolution", "ResRel", "CVS"]
