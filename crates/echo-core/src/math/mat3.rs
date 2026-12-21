use super::{Quat, Real, Vec3};
use core::ops::Mul;

/// 3×3 matrix stored row-major: `rows[r][c]`.
///
/// Terms: PH-01-002
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3<T> {
    /// Row-major entries.
    pub rows: [[T; 3]; 3],
}

impl<T: Real> Mat3<T> {
    /// Creates a matrix from rows.
    pub fn from_rows(rows: [[T; 3]; 3]) -> Self {
        Self { rows }
    }

    /// The identity matrix.
    pub fn identity() -> Self {
        let (o, z) = (T::ONE, T::ZERO);
        Self::from_rows([[o, z, z], [z, o, z], [z, z, o]])
    }

    /// Transpose.
    pub fn transpose(self) -> Self {
        let r = self.rows;
        Self::from_rows([
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ])
    }

    /// Matrix-vector product.
    pub fn mul_vec(self, v: Vec3<T>) -> Vec3<T> {
        let r = self.rows;
        Vec3::new(
            r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
            r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
            r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
        )
    }

    /// Determinant.
    pub fn determinant(self) -> T {
        let m = self.rows;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    /// Rotation matrix of a unit quaternion `q` (acts on column vectors, right-handed).
    /// The quaternion must be unit length.
    pub fn from_quat(q: Quat<T>) -> Self {
        let two = T::from_f64(2.0);
        let one = T::ONE;
        let (w, x, y, z) = (q.w, q.x, q.y, q.z);
        Self::from_rows([
            [
                one - two * (y * y + z * z),
                two * (x * y - z * w),
                two * (x * z + y * w),
            ],
            [
                two * (x * y + z * w),
                one - two * (x * x + z * z),
                two * (y * z - x * w),
            ],
            [
                two * (x * z - y * w),
                two * (y * z + x * w),
                one - two * (x * x + y * y),
            ],
        ])
    }
}

impl<T: Real> Mul for Mat3<T> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut out = [[T::ZERO; 3]; 3];
        for (r, row) in out.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = (0..3).fold(T::ZERO, |acc, k| acc + self.rows[r][k] * rhs.rows[k][c]);
            }
        }
        Self::from_rows(out)
    }
}
