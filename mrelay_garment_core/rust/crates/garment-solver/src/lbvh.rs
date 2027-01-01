use crate::math::{add, cross, dot, norm, norm2, normalize_or, scale, sub};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }

    pub fn from_points(pts: &[[f32; 3]], pad: f32) -> Self {
        let mut b = Self::empty();
        for &p in pts {
            for k in 0..3 {
                b.min[k] = b.min[k].min(p[k] - pad);
                b.max[k] = b.max[k].max(p[k] + pad);
            }
        }
        b
    }

    /// Swept AABB enclosing a moving point from `p0` to `p1` with inflation padding `pad`.
    #[inline]
    pub fn swept_segment(p0: [f32; 3], p1: [f32; 3], pad: f32) -> Self {
        Self {
            min: [
                p0[0].min(p1[0]) - pad,
                p0[1].min(p1[1]) - pad,
                p0[2].min(p1[2]) - pad,
            ],
            max: [
                p0[0].max(p1[0]) + pad,
                p0[1].max(p1[1]) + pad,
                p0[2].max(p1[2]) + pad,
            ],
        }
    }

    pub fn union(a: Self, b: Self) -> Self {
        Self {
            min: [
                a.min[0].min(b.min[0]),
                a.min[1].min(b.min[1]),
                a.min[2].min(b.min[2]),
            ],
            max: [
                a.max[0].max(b.max[0]),
                a.max[1].max(b.max[1]),
                a.max[2].max(b.max[2]),
            ],
        }
    }

    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
            && self.min[2] <= other.max[2]
            && self.max[2] >= other.min[2]
    }
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    aabb: Aabb,
    left: i32,
    right: i32,
    prim_idx: i32, // >= 0 for leaf
}

/// Morton-code Linear BVH (parallel Rayon CPU mirror of `cuda/kernels/lbvh_morton.cu`).
#[derive(Debug, Clone, Default)]
pub struct MortonLbvh {
    nodes: Vec<BvhNode>,
    root: i32,
}

#[inline]
fn expand_bits(mut v: u32) -> u32 {
    v = v.wrapping_mul(0x0001_0001) & 0xFF00_00FF;
    v = v.wrapping_mul(0x0000_0101) & 0x0F00_F00F;
    v = v.wrapping_mul(0x0000_0011) & 0xC30C_30C3;
    v = v.wrapping_mul(0x0000_0005) & 0x4924_9249;
    v
}

#[inline]
pub fn morton_3d(x: f32, y: f32, z: f32) -> u32 {
    let xx = (x.clamp(0.0, 1.0) * 1023.0) as u32;
    let yy = (y.clamp(0.0, 1.0) * 1023.0) as u32;
    let zz = (z.clamp(0.0, 1.0) * 1023.0) as u32;
    (expand_bits(xx) << 2) | (expand_bits(yy) << 1) | expand_bits(zz)
}

impl MortonLbvh {
    pub fn build(prim_aabbs: &[Aabb]) -> Self {
        let n = prim_aabbs.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                root: -1,
            };
        }
        let scene = if n >= 256 {
            prim_aabbs
                .par_iter()
                .copied()
                .reduce(Aabb::empty, Aabb::union)
        } else {
            let mut s = Aabb::empty();
            for &b in prim_aabbs {
                s = Aabb::union(s, b);
            }
            s
        };

        let extent = [
            (scene.max[0] - scene.min[0]).max(1e-5),
            (scene.max[1] - scene.min[1]).max(1e-5),
            (scene.max[2] - scene.min[2]).max(1e-5),
        ];

        let mut sorted: Vec<(u32, usize)> = if n >= 256 {
            let mut v: Vec<(u32, usize)> = prim_aabbs
                .par_iter()
                .enumerate()
                .map(|(i, b)| {
                    let cx = (0.5 * (b.min[0] + b.max[0]) - scene.min[0]) / extent[0];
                    let cy = (0.5 * (b.min[1] + b.max[1]) - scene.min[1]) / extent[1];
                    let cz = (0.5 * (b.min[2] + b.max[2]) - scene.min[2]) / extent[2];
                    (morton_3d(cx, cy, cz), i)
                })
                .collect();
            v.par_sort_unstable_by_key(|&(code, idx)| (code, idx));
            v
        } else {
            let mut v: Vec<(u32, usize)> = prim_aabbs
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let cx = (0.5 * (b.min[0] + b.max[0]) - scene.min[0]) / extent[0];
                    let cy = (0.5 * (b.min[1] + b.max[1]) - scene.min[1]) / extent[1];
                    let cz = (0.5 * (b.min[2] + b.max[2]) - scene.min[2]) / extent[2];
                    (morton_3d(cx, cy, cz), i)
                })
                .collect();
            v.sort_unstable_by_key(|&(code, idx)| (code, idx));
            v
        };

        let mut nodes = Vec::with_capacity(2 * n);
        let root = Self::build_recursive(&sorted, prim_aabbs, &mut nodes);
        let _ = &mut sorted;
        Self { nodes, root }
    }

    fn build_recursive(
        slice: &[(u32, usize)],
        prim_aabbs: &[Aabb],
        nodes: &mut Vec<BvhNode>,
    ) -> i32 {
        if slice.len() == 1 {
            let idx = nodes.len() as i32;
            let p = slice[0].1;
            nodes.push(BvhNode {
                aabb: prim_aabbs[p],
                left: -1,
                right: -1,
                prim_idx: p as i32,
            });
            return idx;
        }
        let first_code = slice[0].0;
        let last_code = slice[slice.len() - 1].0;
        let split = if first_code == last_code {
            slice.len() / 2
        } else {
            let common = (first_code ^ last_code).leading_zeros();
            let mut lo = 0usize;
            let mut hi = slice.len() - 1;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if (first_code ^ slice[mid].0).leading_zeros() > common {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            (lo + 1).clamp(1, slice.len() - 1)
        };

        let left = Self::build_recursive(&slice[..split], prim_aabbs, nodes);
        let right = Self::build_recursive(&slice[split..], prim_aabbs, nodes);
        let aabb = Aabb::union(nodes[left as usize].aabb, nodes[right as usize].aabb);
        let idx = nodes.len() as i32;
        nodes.push(BvhNode {
            aabb,
            left,
            right,
            prim_idx: -1,
        });
        idx
    }

    /// Query all primitive indices whose AABB intersects `query`, capped at `max_hits`.
    /// Returns `overflow_count` so buffer saturation is NEVER silently dropped.
    pub fn query_aabb(&self, query: &Aabb, max_hits: usize, out: &mut Vec<usize>) -> u32 {
        self.query_aabb_filtered(query, max_hits, out, |_| true)
    }

    /// Predicate-filtered AABB query (e.g. skip triangles incident to the query vertex
    /// before counting genuine contact candidates toward `max_hits`).
    pub fn query_aabb_filtered<F: Fn(usize) -> bool>(
        &self,
        query: &Aabb,
        max_hits: usize,
        out: &mut Vec<usize>,
        keep: F,
    ) -> u32 {
        out.clear();
        if self.root < 0 {
            return 0;
        }
        let mut overflow = 0u32;
        let mut stack = [0i32; 64];
        let mut sp = 0usize;
        stack[sp] = self.root;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let ni = stack[sp] as usize;
            let node = &self.nodes[ni];
            if !node.aabb.intersects(query) {
                continue;
            }
            if node.prim_idx >= 0 {
                let p = node.prim_idx as usize;
                if !keep(p) {
                    continue;
                }
                if out.len() < max_hits {
                    out.push(p);
                } else {
                    overflow += 1;
                }
            } else {
                if node.left >= 0 && sp < stack.len() {
                    stack[sp] = node.left;
                    sp += 1;
                }
                if node.right >= 0 && sp < stack.len() {
                    stack[sp] = node.right;
                    sp += 1;
                }
            }
        }
        overflow
    }
}

/// Exact closest point on triangle `(a, b, c)` returning `(closest_point, barycentric_weights, unit_normal)`.
pub fn closest_point_on_triangle(
    p: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let n = normalize_or(cross(ab, ac), [0.0, 1.0, 0.0]);
    let ap = sub(p, a);

    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0], n);
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0], n);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return (add(a, scale(ab, v)), [1.0 - v, v, 0.0], n);
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0], n);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return (add(a, scale(ac, w)), [1.0 - w, 0.0, w], n);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        let bc = sub(c, b);
        return (add(b, scale(bc, w)), [0.0, 1.0 - w, w], n);
    }

    let denom = (va + vb + vc).max(1e-12);
    let v = vb / denom;
    let w = vc / denom;
    let u = 1.0 - v - w;
    let q = add(a, add(scale(ab, v), scale(ac, w)));
    (q, [u, v, w], n)
}

/// Exact closest points between two 3D line segments `(p1, q1)` and `(p2, q2)` (Ericson).
/// Returns `(c1, c2, s, t, dist2)` where `c1 = p1 + s*(q1-p1)` and `c2 = p2 + t*(q2-p2)`.
pub fn closest_points_segments(
    p1: [f32; 3],
    q1: [f32; 3],
    p2: [f32; 3],
    q2: [f32; 3],
) -> ([f32; 3], [f32; 3], f32, f32, f32) {
    let d1 = sub(q1, p1);
    let d2 = sub(q2, p2);
    let r = sub(p1, p2);
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);

    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0, 0.0)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot(d1, r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            let mut s_val = if denom.abs() > 1e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t_val = (b * s_val + f) / e;
            if t_val < 0.0 {
                t_val = 0.0;
                s_val = (-c / a).clamp(0.0, 1.0);
            } else if t_val > 1.0 {
                t_val = 1.0;
                s_val = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s_val, t_val)
        }
    };

    let c1 = add(p1, scale(d1, s));
    let c2 = add(p2, scale(d2, t));
    let dist2 = norm2(sub(c1, c2));
    (c1, c2, s, t, dist2)
}

/// Swept-segment vs static-triangle continuous collision detection (CCD) TOI check.
/// Detects if a vertex moving linearly from `p_prev` to `p_curr` crossed through triangle `(a, b, c)`
/// (from the +normal side to the -normal side or within `radius`).
/// Returns `Some((toi, hit_point, unit_normal))` where `toi in [0.0, 1.0]`.
pub fn segment_triangle_ccd_toi(
    p_prev: [f32; 3],
    p_curr: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    radius: f32,
) -> Option<(f32, [f32; 3], [f32; 3])> {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let n_raw = cross(ab, ac);
    let n_len = norm(n_raw);
    if n_len < 1e-10 {
        return None;
    }
    let n = scale(n_raw, 1.0 / n_len);
    let d_prev = dot(sub(p_prev, a), n);
    let d_curr = dot(sub(p_curr, a), n);

    // Check if the vertex crossed from the front (or near-front) through the triangle plane
    let denom = d_prev - d_curr;
    if d_prev >= -radius * 0.5 && d_curr < radius && denom > 1e-8 {
        let toi = ((d_prev - radius) / denom).clamp(0.0, 1.0);
        let p_hit = add(scale(p_prev, 1.0 - toi), scale(p_curr, toi));
        let (cp, _bary, _) = closest_point_on_triangle(p_hit, a, b, c);
        // Project p_hit onto plane and check distance to triangle footprint
        let p_plane = sub(p_hit, scale(n, dot(sub(p_hit, a), n)));
        if norm2(sub(p_plane, cp)) <= (radius * 2.5 + 1e-4).powi(2) {
            return Some((toi, cp, n));
        }
    }
    None
}

#[inline]
pub fn dist2_pt(a: [f32; 3], b: [f32; 3]) -> f32 {
    norm2(sub(a, b))
}
