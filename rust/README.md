# denselines (Rust core)

Gap-safe, weighted, streaming DenseLines core (Moritz & Fisher 2018, arXiv:1808.06019).
Each series is rasterised with Bresenham, normalised per column by its own pixel count, and summed.
Series are streamed, so memory is O(threads x width x height + chunk).

The Python package lives at <https://github.com/jgridifier/denselines>.
