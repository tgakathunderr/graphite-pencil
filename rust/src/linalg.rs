//! The little linear algebra the brain needs: dense row-major matrices of doubles, and the
//! vector arithmetic numpy does for it in the Python reference.

/// A dense row-major matrix.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Mat {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "matrix data does not fit its shape"
        );
        Mat { rows, cols, data }
    }

    /// Rows stacked into a matrix; every row must be as long as the first.
    pub fn from_rows(rows: &[Vec<f64>]) -> Self {
        let cols = rows.first().map_or(0, Vec::len);
        let mut data = Vec::with_capacity(rows.len() * cols);
        for r in rows {
            assert_eq!(r.len(), cols, "rows of different lengths");
            data.extend_from_slice(r);
        }
        Mat {
            rows: rows.len(),
            cols,
            data,
        }
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }

    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }

    /// `self @ x`, reading only the first `x.len()` columns.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rows)
            .map(|i| dot(&self.row(i)[..x.len()], x))
            .collect()
    }

    /// `self[:, from..from + x.len()] @ x`.
    pub fn matvec_at(&self, from: usize, x: &[f64]) -> Vec<f64> {
        (0..self.rows)
            .map(|i| dot(&self.row(i)[from..from + x.len()], x))
            .collect()
    }

    /// `self[:, live] @ x[live]`.
    pub fn matvec_live(&self, x: &[f64], live: &[usize]) -> Vec<f64> {
        // few inputs fire, so only their columns are visited
        (0..self.rows)
            .map(|i| {
                let row = self.row(i);
                live.iter().map(|&j| row[j] * x[j]).sum()
            })
            .collect()
    }

    /// `self.T @ y`, over the first `width` columns.
    pub fn tmatvec(&self, y: &[f64], width: usize) -> Vec<f64> {
        let mut out = vec![0.0; width];
        for (i, &yi) in y.iter().enumerate() {
            let row = &self.row(i)[..width];
            for (o, &w) in out.iter_mut().zip(row) {
                *o += w * yi;
            }
        }
        out
    }

    /// `xs @ self[:, from..from + k].T` for a batch `xs` of k columns.
    pub fn batch_at(&self, xs: &Mat, from: usize) -> Mat {
        let (m, k, n) = (xs.rows, xs.cols, self.rows);
        let mut out = Mat::zeros(m, n);
        if m == 0 || n == 0 {
            return out;
        }
        if k == 0 {
            return out;
        }
        assert!(from + k <= self.cols, "batch_at reaches past the matrix");
        // SAFETY: every pointer and stride below addresses only elements inside the three
        // matrices: xs is m x k (row stride k), self[:, from..from+k] read as its transpose is
        // k x n with row stride 1 and column stride self.cols, and out is m x n (row stride n).
        unsafe {
            matrixmultiply::dgemm(
                m,
                k,
                n,
                1.0,
                xs.data.as_ptr(),
                k as isize,
                1,
                self.data.as_ptr().add(from),
                1,
                self.cols as isize,
                0.0,
                out.data.as_mut_ptr(),
                n as isize,
                1,
            );
        }
        out
    }

    /// `xs @ self.T`, reading only the first `xs.cols` columns of `self`.
    pub fn batch(&self, xs: &Mat) -> Mat {
        self.batch_at(xs, 0)
    }

    /// `self.T @ other`: (cols x rows) @ (rows x other.cols).
    pub fn tmatmul(&self, other: &Mat) -> Mat {
        assert_eq!(self.rows, other.rows, "tmatmul shapes");
        let (m, k, n) = (self.cols, self.rows, other.cols);
        let mut out = Mat::zeros(m, n);
        if m == 0 || n == 0 || k == 0 {
            return out;
        }
        // SAFETY: self read as its transpose is m x k (row stride 1, column stride m), other is
        // k x n (row stride n), out is m x n (row stride n); all within their buffers.
        unsafe {
            matrixmultiply::dgemm(
                m,
                k,
                n,
                1.0,
                self.data.as_ptr(),
                1,
                m as isize,
                other.data.as_ptr(),
                n as isize,
                1,
                0.0,
                out.data.as_mut_ptr(),
                n as isize,
                1,
            );
        }
        out
    }

    pub fn scale(&mut self, s: f64) {
        self.data.iter_mut().for_each(|v| *v *= s);
    }

    /// Each row plus `v`.
    pub fn add_row(&mut self, v: &[f64]) {
        for i in 0..self.rows {
            add_in(self.row_mut(i), v);
        }
    }

    /// Columns `from..to` as a new matrix.
    pub fn cols_range(&self, from: usize, to: usize) -> Mat {
        let mut out = Mat::zeros(self.rows, to - from);
        for i in 0..self.rows {
            out.row_mut(i).copy_from_slice(&self.row(i)[from..to]);
        }
        out
    }

    /// Matrices side by side.
    pub fn hstack(parts: &[&Mat]) -> Mat {
        let rows = parts[0].rows;
        let cols = parts.iter().map(|m| m.cols).sum();
        let mut out = Mat::zeros(rows, cols);
        for i in 0..rows {
            let mut at = 0;
            for m in parts {
                assert_eq!(m.rows, rows, "hstack rows");
                out.row_mut(i)[at..at + m.cols].copy_from_slice(m.row(i));
                at += m.cols;
            }
        }
        out
    }

    pub fn abs_sum(&self) -> f64 {
        abs_sum(&self.data)
    }
}

/// A dot product over eight lanes, so the compiler can use vector instructions. Its
/// rounding differs from numpy's BLAS as one BLAS differs from another.
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f64; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let (x, y) = (&a[c * 8..c * 8 + 8], &b[c * 8..c * 8 + 8]);
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    let mut tail = 0.0;
    for i in chunks * 8..n {
        tail += a[i] * b[i];
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// `dot` in single precision.
#[inline]
pub fn dot32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f32; 16];
    let chunks = n / 16;
    for c in 0..chunks {
        let (x, y) = (&a[c * 16..c * 16 + 16], &b[c * 16..c * 16 + 16]);
        for j in 0..16 {
            acc[j] += x[j] * y[j];
        }
    }
    let mut tail = 0.0;
    for i in chunks * 16..n {
        tail += a[i] * b[i];
    }
    let mut half = [0.0f32; 8];
    for j in 0..8 {
        half[j] = acc[j] + acc[j + 8];
    }
    ((half[0] + half[4]) + (half[1] + half[5])) + ((half[2] + half[6]) + (half[3] + half[7])) + tail
}

#[inline]
pub fn add_in(a: &mut [f64], b: &[f64]) {
    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
}

/// numpy's pairwise summation, bit for bit: what `np.sum` of a contiguous array returns.
pub fn psum<T>(a: &[T]) -> T
where
    T: Copy + Default + std::ops::Add<Output = T>,
{
    let n = a.len();
    if n < 8 {
        let mut r = T::default();
        for &x in a {
            r = r + x;
        }
        r
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] = r[j] + a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res = res + a[i];
            i += 1;
        }
        res
    } else {
        let mut half = n / 2;
        half -= half % 8;
        psum(&a[..half]) + psum(&a[half..])
    }
}

pub fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    psum(v) / v.len() as f64
}

/// numpy's `var` (no correction): the mean squared distance from the mean.
pub fn var(v: &[f64]) -> f64 {
    let m = mean(v);
    let sq: Vec<f64> = v.iter().map(|x| (x - m) * (x - m)).collect();
    psum(&sq) / v.len() as f64
}

pub fn abs_sum(v: &[f64]) -> f64 {
    psum(&v.iter().map(|x| x.abs()).collect::<Vec<_>>())
}

pub fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub fn concat(parts: &[&[f64]]) -> Vec<f64> {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
    for p in parts {
        out.extend_from_slice(p);
    }
    out
}

/// `np.outer(a, b).ravel()`.
pub fn outer_flat(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(a.len() * b.len());
    for &x in a {
        out.extend(b.iter().map(|&y| x * y));
    }
    out
}

/// The index of the largest value, the first on ties (numpy's `argmax`).
pub fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] || (v[best].is_nan() && !x.is_nan() && i == 0) {
            best = i;
        }
    }
    best
}

pub fn max(v: &[f64]) -> f64 {
    v.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
}

/// numpy's softmax as `policy` computes it.
pub fn policy(preferences: &[f64]) -> Vec<f64> {
    let top = max(preferences);
    let shifted: Vec<f64> = preferences.iter().map(|p| (p - top).exp()).collect();
    let total = psum(&shifted);
    shifted.iter().map(|s| s / total).collect()
}

/// `psum` of `f(0..n)`, without gathering the values first.
pub fn psum_by(n: usize, f: &impl Fn(usize) -> f64) -> f64 {
    psum_range(0, n, f)
}

fn psum_range(from: usize, n: usize, f: &impl Fn(usize) -> f64) -> f64 {
    if n < 8 {
        let mut r = 0.0;
        for i in 0..n {
            r += f(from + i);
        }
        r
    } else if n <= 128 {
        let mut r = [0.0; 8];
        for (j, x) in r.iter_mut().enumerate() {
            *x = f(from + j);
        }
        let mut i = 8;
        while i < n - n % 8 {
            for (j, x) in r.iter_mut().enumerate() {
                *x += f(from + i + j);
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += f(from + i);
            i += 1;
        }
        res
    } else {
        let mut half = n / 2;
        half -= half % 8;
        psum_range(from, half, f) + psum_range(from + half, n - half, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_sum_by_index_matches_pairwise_sum_of_values() {
        for n in [0, 1, 7, 8, 9, 127, 128, 129, 1000] {
            let v: Vec<f64> = (0..n)
                .map(|i| ((i * 7919) % 101) as f64 * 0.1 - 3.3)
                .collect();
            assert_eq!(
                psum(&v).to_bits(),
                psum_by(n, &|i| v[i]).to_bits(),
                "n = {n}"
            );
        }
    }

    #[test]
    fn policy_is_a_distribution_favouring_the_largest() {
        let p = policy(&[1.0, 3.0, 2.0]);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(argmax(&p), 1);
    }

    #[test]
    fn variance_has_no_correction() {
        assert_eq!(var(&[1.0, 3.0]), 1.0);
    }
}
