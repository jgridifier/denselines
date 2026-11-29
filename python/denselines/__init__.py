"""denselines: DenseLines density chart for many time series, with a judging layer.

Method credit: Moritz & Fisher (2018), arXiv:1808.06019; original Rust implementation
at github.com/domoritz/line-density-rust.

This is an independent implementation; no source code from the original was copied.
"""
__version__ = "0.1.0"

from ._api import Result, compute, pixel_range
from ._judge import Check, Report, diagnostics, null_test

__all__ = [
    "compute",
    "pixel_range",
    "diagnostics",
    "null_test",
    "Result",
    "Check",
    "Report",
    "__version__",
]
