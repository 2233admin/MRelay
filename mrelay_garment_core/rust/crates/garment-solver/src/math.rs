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
