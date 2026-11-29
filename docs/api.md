# denselines API reference

All public symbols are importable from `denselines`. Type hints are on all functions; the
package ships `py.typed`.

```python
import denselines as dl
```

---

## compute()

```python
dl.compute(
    series,
    *,
    width: int = 200,
    height: int = 100,
    weights=None,
    xs=None,
    normalise: bool = True,
) -> Result
```

Compute the DenseLines density of a panel of time series.

**Parameters**

- `series` — array-like, shape `(N, T)` or list of 1-D arrays. Values are **pixel coordinates**;
  use `pixel_range()` to map data values first. `NaN` = absent entry.
- `width` — canvas width in pixels (typically `T` for one pixel per column).
- `height` — canvas height in pixels.
- `weights` — per-series weights, shape `(N,)`. Default: uniform.
- `xs` — pixel x-positions of vertices, shape `(T,)`. Default: evenly spaced 0 … T-1.
- `normalise` — `True` for DenseLines normalisation (each series normalised by its arc length per
  column); `False` for the unnormalised sum of binary images.

**Returns** `Result`

---

## pixel_range()

```python
dl.pixel_range(
    series,
    height: int,
    *,
    lo_q: float = 0.005,
    hi_q: float = 0.995,
    pad: float = 0.02,
) -> tuple[np.ndarray, float, float]
```

Map data values to pixel space `[0, height-1]` using the data's own quantile range.

**Returns** `(px, lo, hi)` where `px` is `float32` (NaN preserved), and `lo`, `hi` are
the data-space bounds that map to pixel row 0 and `height` respectively.

---

## diagnostics()

```python
dl.diagnostics(
    result: Result,
    *,
    series=None,
    weights=None,
    sparse_threshold: int = 5,
) -> Report
```

Inspect a DenseLines result for data-quality issues.

**Checks (all formal):**

| name | needs | pass | warn | fail |
|------|-------|------|------|------|
| `sparse_cols` | `result.live` | 0 % sparse | 0–10 % | > 10 % |
| `weight_conc` | `weights` | ≤ 20 % share | 20–50 % | > 50 % |
| `gap_frac` | `series` | ≤ 30 % NaN | 30–70 % | > 70 % |

`weight_conc` is omitted when `weights` is None; `gap_frac` is omitted when `series` is None.

---

## null_test()

```python
dl.null_test(
    series,
    *,
    B: int = 200,
    seed=None,
    width: int | None = None,
    height: int = 100,
) -> Report
```

Test whether the density has branch structure beyond a year-shuffle null.

**Checks:**

| name | type | pass | warn | fail |
|------|------|------|------|------|
| `min_data` | formal | N ≥ 500 | 50 ≤ N < 500 | N < 50 |
| `branch_lrt` | formal | p > 0.05 | 0.01 < p ≤ 0.05 | p ≤ 0.01 |
| `envelope` | informational | p > 0.05 | 0.01 < p ≤ 0.05 | p ≤ 0.01 |

The `envelope` check is not counted in the aggregate verdict. See `docs/HOW_TO_JUDGE.md` for
its known limitations with autocorrelated data.

---

## Result

```python
@dataclass(frozen=True)
class Result:
    grid: np.ndarray     # shape (height, width), float64 — density
    live: np.ndarray     # shape (width,),  uint64 — live series count per column
    wmass: np.ndarray    # shape (width,),  float64 — weight mass per column
    width: int
    height: int
    normalised: bool
```

---

## Check

```python
@dataclass(frozen=True)
class Check:
    name: str
    verdict: Literal["pass", "warn", "fail"]
    value: float
    threshold: float
    reason: str
    informational: bool = False
```

---

## Report

```python
@dataclass
class Report:
    checks: list[Check]

    @property
    def verdict(self) -> Literal["pass", "warn", "fail"]: ...
    def to_dict(self) -> dict: ...
    def __str__(self) -> str: ...
```

`verdict` is the worst verdict among formal (non-informational) checks.
