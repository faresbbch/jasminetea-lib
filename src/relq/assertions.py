"""Assertions Module

This module contains the functions that verify the arguments given by the user (sample, subset, parameters, etc.) before any computation. Keeping all the checks in one place means each public function validates its inputs once, with the same error messages everywhere, while the internal computing functions can skip checks and stay fast."""

import inspect
import numpy as np

def check_sample(sample):
    # Must be a numpy array
    assert isinstance(sample, np.ndarray), "sample must be a numpy array"
    # Must have exactly 2 dimensions: rows and columns
    assert sample.ndim == 2, f"sample must be 2D, not {sample.ndim}D"
    # Must contain at least one row
    assert sample.shape[0] > 0, "sample must contain at least one row"
    # Every entry must be 0 or 1
    assert np.isin(sample, [0, 1]).all(), "sample must contain only 0 and 1"

def check_subset(sample, subset):
    n = sample.shape[1]  # number of variables (columns) in sample

    # Must be a list, tuple or array of indices (not a single int)
    assert isinstance(subset, (list, tuple, np.ndarray)), "subset must be a list of column indices"
    # A numpy array of indices must have exactly 1 dimension
    if isinstance(subset, np.ndarray):
        assert subset.ndim == 1, f"subset array must be 1D, not {subset.ndim}D"
    # Must not be empty
    assert len(subset) > 0, "subset must contain at least one column"
    # Every index must be an integer
    assert all(isinstance(i, (int, np.integer)) for i in subset), "indices must be integers"
    # Every index must point to an existing column of sample (negative indices refused)
    assert all(0 <= i < n for i in subset), f"indices must be between 0 and {n - 1}"
    # No duplicates
    assert len(set(subset)) == len(subset), "subset contains duplicate indices"
    # Cannot select more columns than sample has
    assert len(subset) <= n, f"subset has {len(subset)} indices but sample has only {n} columns"
    
def check_bool_parameter(parameter):
    # Must be exactly True or False (not 0/1)
    assert isinstance(parameter, bool), "parameter must be True or False"

def check_positive_int_parameter(parameter):
    # Must be an integer >= 1 (bool excluded, since True is an int in Python)
    assert isinstance(parameter, (int, np.integer)) and not isinstance(parameter, bool), \
        "parameter must be an integer"
    assert parameter > 0, "parameter must be positive"

def check_subsetsize(sample, subsetsize):
    # Must be an integer >= 1 (bool excluded, since True is an int in Python)
    assert isinstance(subsetsize, (int, np.integer)) and not isinstance(subsetsize, bool), "subsetsize must be an integer."
    assert subsetsize > 0, "subsetsize must be positive."
    # Must be smaller than the total number of features
    assert subsetsize < sample.shape[1], f"subsetsize must be smaller than the total number of features: {sample.shape[1]}."

def check_function_in_module(module, funcName):
    # Must be a string
    assert isinstance(funcName, str), f"the name of the function must be a string, not {type(funcName).__name__}."

    # Public functions defined in this module (imported functions and internal functions starting with "_" excluded)
    available = sorted(
        name
        for name, func in inspect.getmembers(module, inspect.isfunction)
        if func.__module__ == module.__name__ and not name.startswith("_")
    )

    # The module must contain at least one public function
    assert available, f"the module {module.__name__} does not contain any public function."
    
    # Must be one of the available functions
    assert funcName in available, (
        f"{funcName!r} is not a function of {module.__name__}. "
        f"Available functions: {', '.join(available)}."
    )