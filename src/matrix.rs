//! A dense matrix of `f64`, with the arithmetic that the network needs.

use rand::Rng;
use std::ops::{Add, Mul, Sub};

/// A simple row-major dense matrix of f64.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// The values, one row after another.
    pub data: Vec<f64>,
}

impl Matrix {
    /// Creates a matrix from its values, one row after another.
    ///
    /// # Panics
    ///
    /// If there aren't `rows * cols` values.
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "data length {} does not match {}x{}",
            data.len(),
            rows,
            cols
        );
        Matrix { rows, cols, data }
    }

    /// Creates a matrix of zeros.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Matrix {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Random values in [-1, 1), scaled by `scale`. Use `scale = sqrt(2 / n_in)` for
    /// He initialization, or a Xavier bound for sigmoid/tanh networks.
    pub fn random(rows: usize, cols: usize, scale: f64) -> Self {
        let mut rng = rand::thread_rng();
        let data = (0..rows * cols)
            .map(|_| rng.gen_range(-1.0..1.0) * scale)
            .collect();
        Matrix { rows, cols, data }
    }

    /// Build a column vector (rows x 1) from a slice.
    pub fn from_column(values: &[f64]) -> Self {
        Matrix::new(values.len(), 1, values.to_vec())
    }

    /// The value in row `r` and column `c`.
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Changes the value in row `r` and column `c`.
    pub fn set(&mut self, r: usize, c: usize, value: f64) {
        self.data[r * self.cols + c] = value;
    }

    /// Elementwise addition.
    pub fn add(&self, other: &Matrix) -> Matrix {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        Matrix::new(
            self.rows,
            self.cols,
            self.data
                .iter()
                .zip(other.data.iter())
                .map(|(a, b)| a + b)
                .collect(),
        )
    }

    /// Elementwise subtraction.
    pub fn sub(&self, other: &Matrix) -> Matrix {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        Matrix::new(
            self.rows,
            self.cols,
            self.data
                .iter()
                .zip(other.data.iter())
                .map(|(a, b)| a - b)
                .collect(),
        )
    }

    /// Standard matrix multiplication (self * other).
    pub fn multiply(&self, other: &Matrix) -> Matrix {
        assert_eq!(
            self.cols, other.rows,
            "matmul shape mismatch: {}x{} * {}x{}",
            self.rows, self.cols, other.rows, other.cols
        );
        let mut result = Matrix::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(i, k);
                if a == 0.0 {
                    continue;
                }
                for j in 0..other.cols {
                    result.data[i * result.cols + j] += a * other.get(k, j);
                }
            }
        }
        result
    }

    /// Elementwise (Hadamard) product.
    pub fn hadamard(&self, other: &Matrix) -> Matrix {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        Matrix::new(
            self.rows,
            self.cols,
            self.data
                .iter()
                .zip(other.data.iter())
                .map(|(a, b)| a * b)
                .collect(),
        )
    }

    /// Swaps rows and columns.
    pub fn transpose(&self) -> Matrix {
        let mut result = Matrix::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                result.set(c, r, self.get(r, c));
            }
        }
        result
    }

    /// Apply a function elementwise, returning a new matrix.
    pub fn map<F: Fn(f64) -> f64>(&self, f: F) -> Matrix {
        Matrix::new(
            self.rows,
            self.cols,
            self.data.iter().map(|&x| f(x)).collect(),
        )
    }

    /// Scalar multiply.
    pub fn scale(&self, s: f64) -> Matrix {
        self.map(|x| x * s)
    }

    /// Sum of all elements.
    pub fn sum(&self) -> f64 {
        self.data.iter().sum()
    }
}

impl Add for &Matrix {
    type Output = Matrix;
    fn add(self, other: &Matrix) -> Matrix {
        self.add(other)
    }
}

impl Sub for &Matrix {
    type Output = Matrix;
    fn sub(self, other: &Matrix) -> Matrix {
        self.sub(other)
    }
}

impl Mul for &Matrix {
    type Output = Matrix;
    fn mul(self, other: &Matrix) -> Matrix {
        self.multiply(other)
    }
}

/// Tests of the matrix arithmetic.
#[cfg(test)]
mod tests {
    use super::*;

    /// Adding and subtracting work on each value.
    #[test]
    fn test_add_sub() {
        let a = Matrix::new(1, 2, vec![1.0, 2.0]);
        let b = Matrix::new(1, 2, vec![3.0, 4.0]);
        assert_eq!((&a + &b).data, vec![4.0, 6.0]);
        assert_eq!((&b - &a).data, vec![2.0, 2.0]);
    }

    /// Multiplying two 2x2 matrices gives the known result.
    #[test]
    fn test_multiply() {
        // [1 2; 3 4] * [5 6; 7 8] = [19 22; 43 50]
        let a = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::new(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
        let c = a.multiply(&b);
        assert_eq!(c.data, vec![19.0, 22.0, 43.0, 50.0]);
    }

    /// The Hadamard product multiplies each pair of values.
    #[test]
    fn test_hadamard() {
        let a = Matrix::new(1, 3, vec![1.0, 2.0, 3.0]);
        let b = Matrix::new(1, 3, vec![4.0, 5.0, 6.0]);
        assert_eq!(a.hadamard(&b).data, vec![4.0, 10.0, 18.0]);
    }

    /// Transposing a 2x3 matrix gives the 3x2 matrix with rows and columns swapped.
    #[test]
    fn test_transpose() {
        // [1 2 3; 4 5 6] -> [1 4; 2 5; 3 6]
        let a = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let t = a.transpose();
        assert_eq!(t.rows, 3);
        assert_eq!(t.cols, 2);
        assert_eq!(t.data, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    /// Scaling multiplies every value.
    #[test]
    fn test_scale() {
        let a = Matrix::new(1, 3, vec![1.0, 2.0, 3.0]);
        let s = 2.0;
        assert_eq!(a.scale(s).data, vec![2.0, 4.0, 6.0]);
    }

    /// The sum adds up every value.
    #[test]
    fn test_sum() {
        let a = Matrix::new(1, 3, vec![1.0, 2.0, 3.0]);
        assert_eq!(a.sum(), 6.0);
    }
}
