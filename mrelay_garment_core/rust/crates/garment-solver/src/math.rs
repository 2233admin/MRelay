#[inline]
pub fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm2(a: [f32; 3]) -> f32 {
    dot(a, a)
}

#[inline]
pub fn norm(a: [f32; 3]) -> f32 {
    norm2(a).sqrt()
}

#[inline]
pub fn normalize_or(a: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = norm(a);
    if l > 1e-10 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        fallback
    }
}

/// Solve a symmetric 3x3 linear system `A x = b` via direct Cramer/cofactor formula.
/// Returns `None` if nearly singular.
#[inline]
pub fn solve_sym_3x3(a: [[f32; 3]; 3], b: [f32; 3]) -> Option<[f32; 3]> {
    let a00 = a[0][0] as f64;
    let a01 = a[0][1] as f64;
    let a02 = a[0][2] as f64;
    let a11 = a[1][1] as f64;
    let a12 = a[1][2] as f64;
    let a22 = a[2][2] as f64;

    let c00 = a11 * a22 - a12 * a12;
    let c01 = -(a01 * a22 - a12 * a02);
    let c02 = a01 * a12 - a11 * a02;
    let c11 = a00 * a22 - a02 * a02;
    let c12 = -(a00 * a12 - a01 * a02);
    let c22 = a00 * a11 - a01 * a01;

    let det = a00 * c00 + a01 * c01 + a02 * c02;
    if det.abs() < 1e-24 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let b0 = b[0] as f64;
    let b1 = b[1] as f64;
    let b2 = b[2] as f64;
    Some([
        ((c00 * b0 + c01 * b1 + c02 * b2) * inv) as f32,
        ((c01 * b0 + c11 * b1 + c12 * b2) * inv) as f32,
        ((c02 * b0 + c12 * b1 + c22 * b2) * inv) as f32,
    ])
}

pub type Vec3d = [f64; 3];
pub type Mat3d = [[f64; 3]; 3];

#[inline]
pub fn v3_from_f32(v: [f32; 3]) -> Vec3d {
    [v[0] as f64, v[1] as f64, v[2] as f64]
}

#[inline]
pub fn v3_to_f32(v: Vec3d) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

#[inline]
pub fn add3d(a: Vec3d, b: Vec3d) -> Vec3d {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub3d(a: Vec3d, b: Vec3d) -> Vec3d {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale3d(a: Vec3d, s: f64) -> Vec3d {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn dot3d(a: Vec3d, b: Vec3d) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3d(a: Vec3d, b: Vec3d) -> Vec3d {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm2_3d(a: Vec3d) -> f64 {
    dot3d(a, a)
}

#[inline]
pub fn norm3d(a: Vec3d) -> f64 {
    norm2_3d(a).sqrt()
}

#[inline]
pub fn mat3_zero() -> Mat3d {
    [[0.0; 3]; 3]
}

#[inline]
pub fn mat3_diag(d: f64) -> Mat3d {
    [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, d]]
}

#[inline]
pub fn mat3_add(a: Mat3d, b: Mat3d) -> Mat3d {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1], a[0][2] + b[0][2]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1], a[1][2] + b[1][2]],
        [a[2][0] + b[2][0], a[2][1] + b[2][1], a[2][2] + b[2][2]],
    ]
}

#[inline]
pub fn mat3_sub(a: Mat3d, b: Mat3d) -> Mat3d {
    [
        [a[0][0] - b[0][0], a[0][1] - b[0][1], a[0][2] - b[0][2]],
        [a[1][0] - b[1][0], a[1][1] - b[1][1], a[1][2] - b[1][2]],
        [a[2][0] - b[2][0], a[2][1] - b[2][1], a[2][2] - b[2][2]],
    ]
}

#[inline]
pub fn mat3_scale(a: Mat3d, s: f64) -> Mat3d {
    [
        [a[0][0] * s, a[0][1] * s, a[0][2] * s],
        [a[1][0] * s, a[1][1] * s, a[1][2] * s],
        [a[2][0] * s, a[2][1] * s, a[2][2] * s],
    ]
}

#[inline]
pub fn mat3_outer(u: Vec3d, v: Vec3d, s: f64) -> Mat3d {
    [
        [u[0] * v[0] * s, u[0] * v[1] * s, u[0] * v[2] * s],
        [u[1] * v[0] * s, u[1] * v[1] * s, u[1] * v[2] * s],
        [u[2] * v[0] * s, u[2] * v[1] * s, u[2] * v[2] * s],
    ]
}

#[inline]
pub fn mat3_mul_vec(a: Mat3d, v: Vec3d) -> Vec3d {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

#[inline]
pub fn mat3_mul(a: Mat3d, b: Mat3d) -> Mat3d {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

#[inline]
pub fn mat3_transpose(a: Mat3d) -> Mat3d {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// Symmetrize a 3x3 matrix `0.5 * (A + A^T)`.
#[inline]
pub fn mat3_sym(a: Mat3d) -> Mat3d {
    let a01 = 0.5 * (a[0][1] + a[1][0]);
    let a02 = 0.5 * (a[0][2] + a[2][0]);
    let a12 = 0.5 * (a[1][2] + a[2][1]);
    [[a[0][0], a01, a02], [a01, a[1][1], a12], [a02, a12, a[2][2]]]
}

/// Exact inverse of a symmetric 3x3 matrix in f64; returns `None` if singular.
#[inline]
pub fn inv_sym_3x3_f64(a: Mat3d) -> Option<Mat3d> {
    let a00 = a[0][0];
    let a01 = 0.5 * (a[0][1] + a[1][0]);
    let a02 = 0.5 * (a[0][2] + a[2][0]);
    let a11 = a[1][1];
    let a12 = 0.5 * (a[1][2] + a[2][1]);
    let a22 = a[2][2];

    let c00 = a11 * a22 - a12 * a12;
    let c01 = -(a01 * a22 - a12 * a02);
    let c02 = a01 * a12 - a11 * a02;
    let c11 = a00 * a22 - a02 * a02;
    let c12 = -(a00 * a12 - a01 * a02);
    let c22 = a00 * a11 - a01 * a01;

    let det = a00 * c00 + a01 * c01 + a02 * c02;
    if !det.is_finite() || det.abs() < 1e-30 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [c00 * inv, c01 * inv, c02 * inv],
        [c01 * inv, c11 * inv, c12 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ])
}

/// Solve symmetric 3x3 linear system `A x = b` in f64.
#[inline]
pub fn solve_sym_3x3_f64(a: Mat3d, b: Vec3d) -> Option<Vec3d> {
    let inv = inv_sym_3x3_f64(a)?;
    Some(mat3_mul_vec(inv, b))
}

/// Cyclic Jacobi eigendecomposition of a symmetric 3x3 matrix `A = V diag(evals) V^T`.
/// Columns of `V` are orthonormal eigenvectors (`V[row][col]`).
pub fn sym_3x3_eigen(a_in: Mat3d) -> ([f64; 3], Mat3d) {
    let mut a = mat3_sym(a_in);
    let mut v = mat3_diag(1.0);
    for _ in 0..8 {
        let mut max_off = 0.0_f64;
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            max_off = max_off.max(apq.abs());
            if apq.abs() < 1e-15 {
                continue;
            }
            let diff = a[q][q] - a[p][p];
            let t = if diff.abs() < 1e-30 {
                if apq >= 0.0 { 1.0 } else { -1.0 }
            } else {
                let tau = diff / (2.0 * apq);
                let sign_tau = if tau >= 0.0 { 1.0 } else { -1.0 };
                sign_tau / (tau.abs() + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];
            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
        if max_off < 1e-14 {
            break;
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// Project symmetric 3x3 matrix `A` onto the SPD cone with minimum eigenvalue `min_eig`.
#[inline]
pub fn project_sym_3x3_spd(a: Mat3d, min_eig: f64) -> Mat3d {
    let (evals, v) = sym_3x3_eigen(a);
    let mut out = mat3_zero();
    for k in 0..3 {
        let lam = if evals[k].is_finite() {
            evals[k].max(min_eig)
        } else {
            min_eig
        };
        let vk = [v[0][k], v[1][k], v[2][k]];
        out = mat3_add(out, mat3_outer(vk, vk, lam));
    }
    mat3_sym(out)
}

