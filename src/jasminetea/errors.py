"""Errors Module.

This module contains the functions that verify the arguments given by the user (sample,
subset, parameters, etc.) before any computation. Keeping all the checks in one place
means each public function validates its inputs once, with the same error messages
everywhere, while the internal computing functions can skip checks and stay fast.
"""

import inspect

import numpy as np

# -------------------------------------------------------------------------------------------------


def _check_bool_parameter(parameter):
    # Must be exactly True or False (not 0/1)
    if not isinstance(parameter, bool):
        raise TypeError("parameter must be True or False (type bool)")


# -------------------------------------------------------------------------------------------------


def _check_positive_int_parameter(parameter):
    # Must be an integer >= 1 (bool excluded, since True is an int in Python)
    if not isinstance(parameter, (int, np.integer)) or isinstance(parameter, bool):
        raise TypeError("parameter must be an integer")
    # Must be positive
    if not parameter > 0:
        raise ValueError("parameter must be positive")


# -------------------------------------------------------------------------------------------------


def _check_sample(sample):
    # Must be a numpy array
    if not isinstance(sample, np.ndarray):
        raise TypeError("sample must be a numpy array")
    # Must be 2D
    if not sample.ndim == 2:
        raise ValueError(f"sample must be 2D, not {sample.ndim}D")
    # Must contain at least one row
    if not sample.shape[0] > 0:
        raise ValueError("sample must contain at least one row")
    # Must contain at least one column
    if not sample.shape[1] > 0:
        raise ValueError("sample must contain at least one column")
    # Must contain integers (any integer dtype: int8, int32, int64...)
    if not np.isdtype(sample.dtype, "integral"):
        raise TypeError(f"sample must contain integers, not {sample.dtype}")


# -------------------------------------------------------------------------------------------------


def _check_subset(sample, subset):
    n = sample.shape[1]  # number of variables (columns) in sample

    # Must be a list, tuple or array of indices (not a single int)
    if not isinstance(subset, (list, tuple, np.ndarray)):
        raise TypeError("subset must be a list of column indices")
    # A numpy array of indices must have exactly 1 dimension
    if isinstance(subset, np.ndarray) and (not subset.ndim == 1):
        raise ValueError(f"subset array must be 1D, not {subset.ndim}D")
    # Must not be empty
    if not len(subset) > 0:
        raise ValueError("subset must contain at least one column")
    # Every index must be an integer (booleans are not accepted)
    if not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in subset):
        raise TypeError("indices must be integers (booleans are not accepted)")
    # Every index must point to an existing column of sample (negative indices refused)
    if not all(0 <= i < n for i in subset):
        raise ValueError(f"indices must be between 0 and {n - 1}")
    # No duplicates
    if not len(set(subset)) == len(subset):
        raise ValueError("subset contains duplicate indices")


# -------------------------------------------------------------------------------------------------


def _check_subsetsize(sample, subsetsize):
    # Must be an integer (bool excluded, since True is an int in Python)
    if not isinstance(subsetsize, (int, np.integer)) or isinstance(subsetsize, bool):
        raise TypeError("subsetsize must be an integer")
    # Must be strictly positive
    if not subsetsize > 0:
        raise ValueError("subsetsize must be positive")
    # Must be smaller than the total number of features
    if not subsetsize <= sample.shape[1]:
        raise ValueError("subsetsize must be smaller than the total number of features: "
                         f"{sample.shape[1]}")


# -------------------------------------------------------------------------------------------------


def _check_function_in_module(module, funcName, searchWithoutPrefix=False, prefixSize=1):

    # Take in account the prefix settings
    if searchWithoutPrefix:
        prefix=prefixSize
    else:
        prefix=0

    # List of functions defined in this module, without their prefix if searchWithoutPrefix
    # (imported functions are excluded)
    available = sorted(
        name[prefix:]
        for name, func in inspect.getmembers(module, inspect.isfunction)
        if func.__module__ == module.__name__
    )

    # Must be a string
    if not isinstance(funcName, str):
        raise TypeError(f"the name of the function must be a string, not {type(funcName).__name__}")
    # Must be one of the available functions
    if funcName not in available:
        raise ValueError(
            f"{funcName!r} is not a function of {module.__name__}. "
            f"Available functions: {', '.join(available)}."
        )
