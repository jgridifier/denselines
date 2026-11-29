//! PyO3 bindings: `density` (one shot) and `Streamer` (chunked). The abi3 limited API (Python >= 3.9) has no
//! buffer protocol before 3.11, so arrays arrive as raw addresses; the Python wrapper (`denselines.api`) is the
//! only caller and guarantees dtype, C-contiguity, shape and lifetime (it keeps the arrays alive during the call).
//! Outputs are raw little-endian bytes that Python wraps with `numpy.frombuffer`.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::core::{density_opts, Density, Streamer as CoreStreamer};

/// SAFETY contract: `ptr` addresses `len` live, initialised, properly aligned `T`s for the duration of the call.
unsafe fn slice_of<'a, T>(ptr: usize, len: usize) -> PyResult<&'a [T]> {
    if ptr == 0 || ptr % std::mem::align_of::<T>() != 0 {
        return Err(PyValueError::new_err("null or misaligned array address"));
    }
    Ok(std::slice::from_raw_parts(ptr as *const T, len))
}

fn rows_of<'a>(ptr: usize, n: usize, t: usize) -> PyResult<Vec<&'a [f32]>> {
    if t == 0 { return Ok(vec![&[][..]; n]); }
    if n == 0 { return Ok(Vec::new()); }
    let all: &'a [f32] = unsafe { slice_of(ptr, n * t)? };
    Ok(all.chunks(t).collect())
}

fn opt_slice<'a, T>(ptr: usize, len: usize) -> PyResult<Option<&'a [T]>> {
    if ptr == 0 { Ok(None) } else { Ok(Some(unsafe { slice_of(ptr, len)? })) }
}

fn to_bytes<'py, T>(py: Python<'py>, v: &[T]) -> Bound<'py, PyBytes> {
    // SAFETY: plain-old-data numeric slices.
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    PyBytes::new(py, b)
}

fn pack<'py>(py: Python<'py>, d: &Density) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
    (to_bytes(py, &d.grid), to_bytes(py, &d.live), to_bytes(py, &d.wmass))
}

#[pymodule]
mod _core {
    use super::*;

    /// density(values_ptr, n, t, weights_ptr|0, xs_ptr|0, width, height[, normalise]) -> (grid, live, wmass) bytes.
    /// `values` is n x t C-contiguous float32 (NaN = absent), `weights` n float64, `xs` t float32.
    #[pyfunction]
    #[pyo3(signature = (values, n, t, weights, xs, width, height, normalise=true))]
    fn density<'py>(
        py: Python<'py>,
        values: usize,
        n: usize,
        t: usize,
        weights: usize,
        xs: usize,
        width: usize,
        height: usize,
        normalise: bool,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let rows = rows_of(values, n, t)?;
        let w = opt_slice::<f64>(weights, n)?;
        let x = opt_slice::<f32>(xs, t)?;
        let d = py.detach(|| density_opts(&rows, w, x, width, height, normalise));
        Ok(pack(py, &d))
    }

    /// Chunked accumulator: `push` any number of float32 chunks, then `finish`.
    #[pyclass]
    struct Streamer {
        inner: Option<CoreStreamer>,
    }

    #[pymethods]
    impl Streamer {
        /// `xs` is an address of `xs_len` float32 pixel positions (0 for the default vertex j at column j).
        #[new]
        #[pyo3(signature = (width, height, xs=0, xs_len=0))]
        fn new(width: usize, height: usize, xs: usize, xs_len: usize) -> PyResult<Self> {
            let inner = match opt_slice::<f32>(xs, xs_len)? {
                Some(v) => CoreStreamer::with_xs(width, height, v.to_vec()),
                None => CoreStreamer::new(width, height),
            };
            Ok(Streamer { inner: Some(inner) })
        }

        #[pyo3(signature = (values, n, t, weights=0))]
        fn push(&mut self, py: Python<'_>, values: usize, n: usize, t: usize, weights: usize) -> PyResult<()> {
            let rows = rows_of(values, n, t)?;
            let w = opt_slice::<f64>(weights, n)?;
            let st = self.inner.as_mut().ok_or_else(|| PyValueError::new_err("streamer already finished"))?;
            py.detach(|| st.push(&rows, w));
            Ok(())
        }

        fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
            let st = self.inner.take().ok_or_else(|| PyValueError::new_err("streamer already finished"))?;
            let d = st.finish();
            Ok(pack(py, &d))
        }
    }
}
