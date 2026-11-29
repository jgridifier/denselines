//! Gap-safe, weighted, streaming DenseLines core (independent implementation from the published paper).
//! Raster semantics follow the reference (line-density-rust @083890c, imageproc 0.25 BresenhamLineIter,
//! f32 error term, truncating casts, out-of-canvas pixels dropped, pixel SET not incremented). Each series'
//! pixel set is normalised per column by its own count; columns it does not cover contribute 0 (0/0 := 0).
//! Per-series weights scale the contribution. Series are streamed: no per-series image is ever stored.
use rayon::prelude::*;

pub struct Density {
    pub width: usize,
    pub height: usize,
    /// row-major (height x width) weighted density
    pub grid: Vec<f64>,
    /// n(c): number of series with >= 1 pixel in column c
    pub live: Vec<u64>,
    /// W(c): weight mass of series live in column c
    pub wmass: Vec<f64>,
}

#[inline]
fn bresenham(x0: f32, y0: f32, x1: f32, y1: f32, w: i64, h: i64, out: &mut Vec<(u32, u32)>) {
    let steep = (y1 - y0).abs() > (x1 - x0).abs();
    let (mut ax, mut ay, mut bx, mut by) = if steep { (y0, x0, y1, x1) } else { (x0, y0, x1, y1) };
    if ax > bx { std::mem::swap(&mut ax, &mut bx); std::mem::swap(&mut ay, &mut by); }
    let dx = bx - ax;
    let dy = (by - ay).abs();
    let mut err = dx / 2.0f32;
    let mut y = ay as i32 as i64;
    let ystep: i64 = if ay < by { 1 } else { -1 };
    let mut x = ax as i32 as i64;
    let end_x = bx as i32 as i64;
    while x <= end_x {
        let (px, py) = if steep { (y, x) } else { (x, y) };
        if px >= 0 && px < w && py >= 0 && py < h { out.push((px as u32, py as u32)); }
        x += 1;
        err -= dy;
        if err < 0.0 { y += ystep; err += dx; }
    }
}

struct Acc { grid: Vec<f64>, live: Vec<u64>, wmass: Vec<f64>, px: Vec<(u32, u32)>, cnt: Vec<u32> }

impl Acc {
    fn new(w: usize, h: usize) -> Self {
        Acc { grid: vec![0.0; w * h], live: vec![0; w], wmass: vec![0.0; w], px: Vec::new(), cnt: vec![0; w] }
    }
    fn add(&mut self, s: &[f32], wt: f64, xs: Option<&[f32]>, w: usize, h: usize, normalise: bool) {
        // a series is a run of finite y-pixels; NaN (absent) breaks the line: no segment touches a NaN vertex
        self.px.clear();
        for x in 0..s.len().saturating_sub(1) {
            let (a, b) = (s[x], s[x + 1]);
            if a.is_finite() && b.is_finite() {
                let (xa, xb) = match xs { Some(v) => (v[x], v[x + 1]), None => (x as f32, (x + 1) as f32) };
                bresenham(xa, a, xb, b, w as i64, h as i64, &mut self.px);
            }
        }
        if self.px.is_empty() { return; }
        self.px.sort_unstable();
        self.px.dedup();
        for &(x, _) in &self.px { self.cnt[x as usize] += 1; }
        for &(x, y) in &self.px {
            let c = if normalise { self.cnt[x as usize] as f64 } else { 1.0 };
            self.grid[y as usize * w + x as usize] += wt / c;
        }
        let mut last = u32::MAX;
        for &(x, _) in &self.px {
            if x != last { self.live[x as usize] += 1; self.wmass[x as usize] += wt; self.cnt[x as usize] = 0; last = x; }
        }
    }
    fn merge(mut self, o: Acc) -> Acc {
        for (a, b) in self.grid.iter_mut().zip(o.grid) { *a += b; }
        for (a, b) in self.live.iter_mut().zip(o.live) { *a += b; }
        for (a, b) in self.wmass.iter_mut().zip(o.wmass) { *a += b; }
        self
    }
}

/// `series[i]` holds y-pixels (vertex x = column index); f32::NAN marks an absent column.
/// `weights` defaults to 1 for every series. `xs` optionally gives the pixel x-position of each vertex
/// (shared by all series, length >= series length); default is vertex j at column j.
pub fn density<S: AsRef<[f32]> + Sync>(series: &[S], weights: Option<&[f64]>, xs: Option<&[f32]>, width: usize, height: usize) -> Density {
    density_opts(series, weights, xs, width, height, true)
}

/// As [`density`]; with `normalise = false` each series contributes its binary image (weight per pixel).
pub fn density_opts<S: AsRef<[f32]> + Sync>(series: &[S], weights: Option<&[f64]>, xs: Option<&[f32]>, width: usize, height: usize, normalise: bool) -> Density {
    let acc = series
        .par_iter()
        .enumerate()
        .fold(|| Acc::new(width, height), |mut a, (i, s)| {
            let wt = weights.map_or(1.0, |w| w[i]);
            a.add(s.as_ref(), wt, xs, width, height, normalise);
            a
        })
        .reduce(|| Acc::new(width, height), |a, b| a.merge(b));
    Density { width, height, grid: acc.grid, live: acc.live, wmass: acc.wmass }
}

/// Streaming entry point: feed chunks from any producer; memory is O(threads x width x height + chunk).
pub struct Streamer { w: usize, h: usize, xs: Option<Vec<f32>>, acc: Option<Acc> }
impl Streamer {
    pub fn new(width: usize, height: usize) -> Self { Streamer { w: width, h: height, xs: None, acc: Some(Acc::new(width, height)) } }
    /// Streamer with explicit shared vertex x-positions (pixel units).
    pub fn with_xs(width: usize, height: usize, xs: Vec<f32>) -> Self { Streamer { w: width, h: height, xs: Some(xs), acc: Some(Acc::new(width, height)) } }
    pub fn push<S: AsRef<[f32]> + Sync>(&mut self, chunk: &[S], weights: Option<&[f64]>) {
        let d = density(chunk, weights, self.xs.as_deref(), self.w, self.h);
        let a = self.acc.as_mut().unwrap();
        for (x, y) in a.grid.iter_mut().zip(d.grid) { *x += y; }
        for (x, y) in a.live.iter_mut().zip(d.live) { *x += y; }
        for (x, y) in a.wmass.iter_mut().zip(d.wmass) { *x += y; }
    }
    pub fn finish(mut self) -> Density {
        let a = self.acc.take().unwrap();
        Density { width: self.w, height: self.h, grid: a.grid, live: a.live, wmass: a.wmass }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift so tests need no extra crates.
    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut st = seed;
        move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; (st >> 11) as f64 / (1u64 << 53) as f64 }
    }
    fn walks(n: usize, w: usize, h: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut r = rng(seed);
        (0..n).map(|_| {
            let mut y = h as f64 / 2.0;
            (0..w).map(|_| { y = (y + (r() - 0.5) * 20.0).clamp(0.0, (h - 1) as f64); y.trunc() as f32 }).collect()
        }).collect()
    }
    fn colsum(d: &Density, c: usize) -> f64 { (0..d.height).map(|y| d.grid[y * d.width + c]).sum() }

    #[test]
    fn full_span_column_sums_equal_n() {
        let (n, w, h) = (200, 120, 80);
        let d = density(&walks(n, w, h, 7), None, None, w, h);
        for c in 0..w {
            assert!((colsum(&d, c) - n as f64).abs() < 1e-9, "col {c}");
            assert_eq!(d.live[c], n as u64);
            assert!((d.wmass[c] - n as f64).abs() < 1e-12);
        }
    }

    #[test]
    fn gap_case_has_no_nan_and_column_sum_drops_to_40() {
        let (w, h) = (400, 300);
        let mut data = walks(50, w, h, 11);
        for s in data.iter_mut().take(10) { for v in s.iter_mut().skip(300) { *v = f32::NAN; } }
        let d = density(&data, None, None, w, h);
        assert_eq!(d.grid.iter().filter(|v| v.is_nan()).count(), 0, "no NaN anywhere");
        for c in 0..299 { assert!((colsum(&d, c) - 50.0).abs() < 1e-9, "col {c}"); }
        for c in 300..w { assert!((colsum(&d, c) - 40.0).abs() < 1e-9, "col {c} = {}", colsum(&d, c)); assert_eq!(d.live[c], 40); }
    }

    #[test]
    fn weights_scale_column_sums() {
        let (n, w, h) = (20, 60, 50);
        let wts: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let d = density(&walks(n, w, h, 3), Some(&wts), None, w, h);
        let total: f64 = wts.iter().sum();
        for c in 0..w { assert!((colsum(&d, c) - total).abs() < 1e-8); assert!((d.wmass[c] - total).abs() < 1e-12); }
    }

    #[test]
    fn weighted_gap_mass_tracks_live_weights() {
        let (n, w, h) = (20, 100, 60);
        let mut data = walks(n, w, h, 5);
        for s in data.iter_mut().take(5) { for v in s.iter_mut().skip(40).take(20) { *v = f32::NAN; } }
        let wts: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let d = density(&data, Some(&wts), None, w, h);
        let expect: f64 = wts[5..].iter().sum();
        assert!((d.wmass[50] - expect).abs() < 1e-12);
        assert!((colsum(&d, 50) - expect).abs() < 1e-8);
        assert_eq!(d.live[50], 15);
    }

    #[test]
    fn streaming_equals_one_shot() {
        let (n, w, h) = (500, 90, 70);
        let data = walks(n, w, h, 9);
        let one = density(&data, None, None, w, h);
        let mut st = Streamer::new(w, h);
        for ch in data.chunks(77) { st.push(ch, None); }
        let s = st.finish();
        for (a, b) in one.grid.iter().zip(&s.grid) { assert!((a - b).abs() < 1e-9); }
        assert_eq!(one.live, s.live);
    }

    #[test]
    fn explicit_xs_stretches_columns() {
        // 3 vertices stretched over 9 columns: every column covered, so column sum == n
        let data = vec![vec![1.0f32, 5.0, 2.0]; 4];
        let xs = [0.0f32, 4.0, 8.0];
        let d = density(&data, None, Some(&xs), 9, 8);
        for c in 0..9 { assert!((colsum(&d, c) - 4.0).abs() < 1e-9, "col {c}"); }
    }
}
