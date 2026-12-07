# JasmineTea

JasmineTea is a Python library for measuring how much information a sample of discrete data contains about the process that generated it. It computes the resolution and the relevance of a sample (Marsili & Roudi, 2022) directly from the observed frequencies, without assuming any model of the data. It also implements Critical Variable Selection (Grigolon, Franz & Marsili, 2016), which searches for the subsets of variables whose relevance is maximal.

## Installation

```bash
pip install jasminetea
```

JasmineTea requires Python 3.11 or later, NumPy 2.0 or later, and SciPy 1.13 or later.
NumPy and SciPy are installed automatically by `pip` if needed.

## Quick start

```python
import numpy as np
import jasminetea as jst

# 8 observations (rows) of 4 binary variables (columns)
sample = np.array([[0, 0, 1, 0],
                   [0, 0, 0, 1],
                   [0, 0, 0, 1],
                   [0, 0, 0, 0],
                   [0, 1, 0, 1],
                   [0, 1, 0, 1],
                   [1, 0, 1, 1],
                   [1, 1, 0, 1]])

jst.Resolution(sample)  # 2.5
jst.Relevance(sample)   # 1.0

# Critical Variable Selection: search for the most relevant pair of variables
result = jst.CVS(sample, subsetSize=2, stagnationLimit=30)
result                  # CVSResult(relevance=1.5, subset_size=2)
result.solutions        # ((0, 1),)
result.feature_counts   # array([1, 1, 0, 0])
```

## Main functions

| Function | Description |
| --- | --- |
| `FrequencyProfile` | Compute the frequency profile of a sample. |
| `DegeneracyProfile` | Compute the degeneracy profile of a sample. |
| `Resolution` | Compute the resolution of a sample. |
| `Relevance` | Compute the relevance of a sample. |
| `ResRel` | Compute the resolution and the relevance of a sample. |
| `CVS` | Search for the subsets of variables with maximal relevance (Critical Variable Selection). |

## Why JasmineTea?

> "It is important to draw wisdom from many different places. If you take it from only one place, it becomes rigid and stale. Understanding others, the other elements and the other nations will help you become whole."
>
> — Iroh, *Avatar: The Last Airbender*

A sample drawn from only one place, where every observation is the same, teaches nothing.
But a sample where every observation is different is no better: it is mostly noise.
Relevance measures what lies between these two extremes, the part of the information that
actually tells us something about the data.

Like an infusion that extracts the essence of tea leaves, JasmineTea aims to extract the essence of data. The name is a nod to jasmine tea, a tea dear to Iroh, the fictional character quoted above.

## References

- Marsili, M., & Roudi, Y. (2022). Quantifying relevance in learning and inference.
  *Physics Reports*, 963, 1–43.
- Grigolon, S., Franz, S., & Marsili, M. (2016). Identifying relevant positions in proteins
  by Critical Variable Selection. *Molecular BioSystems*, 12(7), 2147–2158.

## Citation

```bibtex
@software{jasminetea,
  author  = {Blibeche, Farès},
  title   = {JasmineTea: information-theoretic toolbox for resolution and relevance},
  year    = {2026},
  version = {0.1.1},
  url     = {https://github.com/faresbbch/jasminetea-lib}
}
```

## Author

JasmineTea is developed by Farès Blibeche, during an internship at the Abdus Salam International Centre for Theoretical Physics (ICTP), under the supervision of Matteo Marsili.

## License

This project is licensed under the MIT License. See the [LICENSE](https://github.com/faresbbch/jasminetea-lib/blob/main/LICENSE) file for details.