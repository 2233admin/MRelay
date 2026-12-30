//! Knitted cloth on a moving body, kept from going through itself.
//!
//! Position based dynamics (Mueller and others, 2007) in small steps (Macklin
//! and others, 2019). The points are balls, wider than the meshes between them,
//! and none of them moves more than half a ball a step, so one layer finds no
//! way through another (after Matthias Mueller, Ten Minute Physics 15).
//! Lengths are metres.

use std::collections::HashMap;

type P = [f32; 3];

const CELLS: usize = 1 << 16;
/// How far from the body its surface is still looked for.
const NEAR: f32 = 0.009;
/// The cloth rests this far off the skin.
const GAP: f32 = 0.0007;
/// Closer than this it touches.
const TOUCH: f32 = GAP + 0.0006;
/// Up to here the skin still takes it along, less and less: a leg that jerks away does not leave it behind.
const ALONG: f32 = 0.004;

fn carried(d: f32) -> f32 {
    let k = ((ALONG - d) / (ALONG - TOUCH)).clamp(0.0, 1.0);
    k * k * (3.0 - 2.0 * k)
}

#[inline(always)]
fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
fn add(a: P, b: P, k: f32) -> P {
    [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k]
}
#[inline(always)]
fn dot(a: P, b: P) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline(always)]
fn cross(a: P, b: P) -> P {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline(always)]
fn long(a: P) -> f32 {
    dot(a, a).sqrt()
}
#[inline(always)]
fn hash(i: i32, j: i32, k: i32) -> usize {
    (i.wrapping_mul(73_856_093) ^ j.wrapping_mul(19_349_663) ^ k.wrapping_mul(83_492_791)) as usize
        & (CELLS - 1)
}
#[inline(always)]
fn cell(p: P, c: f32) -> [i32; 3] {
    [
        (p[0] * c).floor() as i32,
        (p[1] * c).floor() as i32,
        (p[2] * c).floor() as i32,
    ]
}

/// How the cloth behaves.
#[derive(Clone, Copy, Debug)]
pub struct Knit {
    /// Its girth when nothing holds it open, as a share of what it was made at.
    pub snug: f32,
    /// How far apart two layers stay.
    pub thick: f32,
    /// Rubbing on the body, as a share of how hard it is pressed on.
    pub grip: f32,
    /// Slower than this (m/s) it stays where it is on the body.
    pub stick: f32,
    pub gravity: f32,
}

/// The body over one picture: where its points are at the start and at the end.
pub struct Body<'a> {
    pub from: &'a [P],
    pub to: &'a [P],
    pub tris: &'a [[u32; 3]],
}

/// What a hand has hold of, and where that is to be at the end of the picture.
pub struct Hand<'a> {
    pub points: &'a [u32],
    pub goal: &'a [P],
}

/// Something round under the cloth, on the skin: the cloth goes over it, never under.
pub struct Ball {
    pub from: P,
    pub to: P,
    pub radius: f32,
    /// Away from the skin it lies on.
    pub up: P,
}

impl Ball {
    /// How far a point has to be lifted to lie on it.
    fn lift(&self, p: P, time: f32) -> f32 {
        let d = sub(p, add(self.from, sub(self.to, self.from), time));
        let (r, high) = (self.radius + GAP, dot(d, self.up));
        let aside = dot(d, d) - high * high;
        // Beyond the other side of the skin it is another part of the cloth.
        if aside >= r * r || high < -1.6 * r {
            return 0.0;
        }
        ((r * r - aside).sqrt() - high).max(0.0)
    }
}

struct Pair {
    a: u32,
    b: u32,
    apart: f32,
}

pub struct Cloth {
    pub x: Vec<P>,
    v: Vec<P>,
    old: Vec<P>,
    rest: Vec<P>,
    ties: Vec<[u32; 2]>,
    len: Vec<f32>,
    /// Where the diagonals and the bending ties begin.
    part: [usize; 2],
    pairs: Vec<Pair>,
    seen: Vec<P>,
    /// How far the skin under each point goes in one step.
    ride: Vec<P>,
    knit: Knit,
}

/// Ties that share no point come together, so that no side is favoured.
fn coloured(mut ties: Vec<[u32; 2]>, n: usize) -> Vec<[u32; 2]> {
    ties.sort_unstable();
    let mut used = vec![0u64; n];
    let mut sets: Vec<Vec<[u32; 2]>> = Vec::new();
    for t in ties {
        let (a, b) = (t[0] as usize, t[1] as usize);
        let c = (!(used[a] | used[b])).trailing_zeros().min(63) as usize;
        used[a] |= 1 << c;
        used[b] |= 1 << c;
        if sets.len() <= c {
            sets.resize(c + 1, Vec::new());
        }
        sets[c].push(t);
    }
    sets.concat()
}

struct Skin<'a> {
    body: &'a Body<'a>,
    normals: Vec<P>,
    start: Vec<u32>,
    tris: Vec<u32>,
}

const SKIN: f32 = 1.0 / 0.012;

impl<'a> Skin<'a> {
    fn new(body: &'a Body<'a>, low: P, high: P) -> Self {
        let mut normals = vec![[0.0; 3]; body.to.len()];
        let mut put: Vec<(u32, u32)> = Vec::new();
        for (k, t) in body.tris.iter().enumerate() {
            let c = t.map(|i| body.to[i as usize]);
            let up = cross(sub(c[1], c[0]), sub(c[2], c[0]));
            for i in t {
                normals[*i as usize] = add(normals[*i as usize], up, 1.0);
            }
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for i in t {
                for p in [body.from[*i as usize], body.to[*i as usize]] {
                    for a in 0..3 {
                        lo[a] = lo[a].min(p[a] - NEAR);
                        hi[a] = hi[a].max(p[a] + NEAR);
                    }
                }
            }
            if (0..3).any(|a| lo[a] > high[a] || hi[a] < low[a]) {
                continue;
            }
            let (l, h) = (cell(lo, SKIN), cell(hi, SKIN));
            for x in l[0]..=h[0] {
                for y in l[1]..=h[1] {
                    for z in l[2]..=h[2] {
                        put.push((hash(x, y, z) as u32, k as u32));
                    }
                }
            }
        }
        put.sort_unstable();
        put.dedup();
        let mut start = vec![0u32; CELLS + 1];
        for (h, _) in &put {
            start[*h as usize + 1] += 1;
        }
        for h in 0..CELLS {
            start[h + 1] += start[h];
        }
        Skin {
            body,
            normals,
            start,
            tris: put.into_iter().map(|t| t.1).collect(),
        }
    }

    /// (distance, the way out, how far the skin moves there over the picture)
    fn at(&self, p: P, time: f32) -> Option<(f32, P, P)> {
        let c = cell(p, SKIN);
        let h = hash(c[0], c[1], c[2]);
        let (mut best, mut found) = (NEAR * NEAR, None);
        for &t in &self.tris[self.start[h] as usize..self.start[h + 1] as usize] {
            let t = self.body.tris[t as usize].map(|i| i as usize);
            let q = t.map(|i| {
                let a = self.body.from[i];
                add(a, sub(self.body.to[i], a), time)
            });
            let (w, spot) = closest(p, q);
            let off = sub(p, spot);
            let d = dot(off, off);
            if d < best {
                best = d;
                found = Some((t, w, off));
            }
        }
        let (t, w, off) = found?;
        let (mut out, mut go) = ([0.0; 3], [0.0; 3]);
        for k in 0..3 {
            let up = self.normals[t[k]];
            out = add(out, up, w[k] / long(up).max(1e-20));
            go = add(go, sub(self.body.to[t[k]], self.body.from[t[k]]), w[k]);
        }
        let l = long(out).max(1e-20);
        let out = out.map(|v| v / l);
        let d = best.sqrt() * if dot(off, out) < 0.0 { -1.0 } else { 1.0 };
        Some((d, out, go))
    }
}

/// The nearest place of a triangle (Ericson, Real-Time Collision Detection, 5.1.5).
fn closest(p: P, [a, b, c]: [P; 3]) -> (P, P) {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ([1.0, 0.0, 0.0], a);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return ([0.0, 1.0, 0.0], b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return ([1.0 - v, v, 0.0], add(a, ab, v));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return ([0.0, 0.0, 1.0], c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return ([1.0 - w, 0.0, w], add(a, ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return ([0.0, 1.0 - w, w], add(b, sub(c, b), w));
    }
    let k = 1.0 / (va + vb + vc);
    let (v, w) = (vb * k, vc * k);
    ([1.0 - v - w, v, w], add(add(a, ab, v), ac, w))
}

impl Cloth {
    /// `along` is how far each point is along the garment: it is snug across that way, not along it.
    pub fn new(points: &[P], faces: &[[u32; 4]], along: &[f32], knit: Knit) -> Self {
        let n = points.len();
        let mut near: Vec<Vec<u32>> = vec![Vec::new(); n];
        let (mut edges, mut across) = (Vec::new(), Vec::new());
        for f in faces {
            for k in 0..4 {
                let (a, b) = (f[k], f[(k + 1) % 4]);
                edges.push([a.min(b), a.max(b)]);
                near[a as usize].push(b);
                near[b as usize].push(a);
            }
            for (a, b) in [(f[0], f[2]), (f[1], f[3])] {
                across.push([a.min(b), a.max(b)]);
            }
        }
        // Over two edges, straight on: keeps the folds round.
        let mut bend = Vec::new();
        for (j, ring) in near.iter_mut().enumerate() {
            ring.sort_unstable();
            ring.dedup();
            let way = |q: u32| sub(points[q as usize], points[j]);
            for &p in ring.iter() {
                let u = way(p);
                let turn = |q: u32| {
                    let w = way(q);
                    dot(u, w) / (long(u) * long(w)).max(1e-20)
                };
                if let Some(q) = ring.iter().copied().min_by(|a, b| turn(*a).total_cmp(&turn(*b)))
                    && turn(q) < -0.8
                {
                    bend.push([p.min(q), p.max(q)]);
                }
            }
        }
        let mut ties = Vec::new();
        let mut part = [0; 2];
        for (k, mut set) in [edges, across, bend].into_iter().enumerate() {
            set.sort_unstable();
            set.dedup();
            set.retain(|t| t[0] != t[1]);
            ties.extend(coloured(set, n));
            if k < 2 {
                part[k] = ties.len();
            }
        }
        let len = ties
            .iter()
            .enumerate()
            .map(|(c, t)| {
                let (a, b) = (t[0] as usize, t[1] as usize);
                let d = long(sub(points[a], points[b])).max(1e-6);
                if c >= part[1] {
                    return d * 0.72;
                }
                let s = ((along[a] - along[b]).abs() / d).min(1.0);
                d * (knit.snug + (0.985 - knit.snug) * s * s)
            })
            .collect();
        Cloth {
            x: points.to_vec(),
            v: vec![[0.0; 3]; n],
            old: points.to_vec(),
            rest: points.to_vec(),
            ties,
            len,
            part,
            pairs: Vec::new(),
            seen: Vec::new(),
            ride: vec![[0.0; 3]; n],
            knit,
        }
    }

    pub fn set_grip(&mut self, grip: f32, stick: f32) {
        self.knit.grip = grip;
        self.knit.stick = stick;
    }

    fn slack(&self) -> f32 {
        self.knit.thick * 0.9
    }

    /// Every two balls that could meet before the points have moved by half the slack.
    fn look(&mut self) {
        let (thick, slack) = (self.knit.thick, self.slack());
        let far = thick + slack;
        let c = 1.0 / far;
        let n = self.x.len();
        let mut start = vec![0u32; CELLS + 1];
        let keys: Vec<usize> = (self.x.iter())
            .map(|p| {
                let k = cell(*p, c);
                hash(k[0], k[1], k[2])
            })
            .collect();
        for k in &keys {
            start[k + 1] += 1;
        }
        for h in 0..CELLS {
            start[h + 1] += start[h];
        }
        let (mut fill, mut order) = (start.clone(), vec![0u32; n]);
        for (p, k) in keys.iter().enumerate() {
            order[fill[*k] as usize] = p as u32;
            fill[*k] += 1;
        }
        // In the order of their cells: what is close together is then read together.
        let at: Vec<P> = order.iter().map(|p| self.x[*p as usize]).collect();
        let was: Vec<P> = order.iter().map(|p| self.rest[*p as usize]).collect();
        self.pairs.clear();
        for o in 0..n {
            let k = cell(at[o], c);
            for w in 13..27 {
                // its own cell and half of those around it: the others look back
                let h = hash(k[0] + w / 9 - 1, k[1] + w / 3 % 3 - 1, k[2] + w % 3 - 1);
                let first = if w == 13 { o + 1 } else { start[h] as usize };
                for q in first..start[h + 1] as usize {
                    let d = sub(at[o], at[q]);
                    let d2 = dot(d, d);
                    if d2 > far * far || q == o {
                        continue;
                    }
                    let r = sub(was[o], was[q]);
                    let apart = (0.8 * long(r)).min(thick);
                    if d2 < (apart + slack) * (apart + slack) {
                        let (a, b) = (order[o], order[q]);
                        self.pairs.push(Pair { a, b, apart });
                    }
                }
            }
        }
        self.seen.clone_from(&self.x);
    }

    fn stale(&self) -> bool {
        if self.seen.len() != self.x.len() {
            return true;
        }
        // What they have all moved together brings none of them closer.
        let mut mean = [0.0; 3];
        for (p, q) in self.x.iter().zip(&self.seen) {
            mean = add(mean, sub(*p, *q), 1.0 / self.x.len() as f32);
        }
        let most = (self.slack() / 2.0).powi(2);
        (self.x.iter().zip(&self.seen)).any(|(p, q)| {
            let d = sub(sub(*p, *q), mean);
            dot(d, d) > most
        })
    }

    fn apart(&mut self, free: &[f32]) {
        if self.stale() {
            self.look();
        }
        for t in &self.pairs {
            let (a, b) = (t.a as usize, t.b as usize);
            let d = sub(self.x[a], self.x[b]);
            let d2 = dot(d, d);
            if d2 >= t.apart * t.apart || d2 < 1e-16 {
                continue;
            }
            // What the hand has gives way too, only less: a hand feels the cloth it would go through.
            let (wa, wb) = (free[a].max(0.35), free[b].max(0.35));
            let l = d2.sqrt();
            let s = (t.apart - l) / l / (wa + wb);
            // And they rub: part of how the two have slid along each other is taken back.
            let slid = sub(sub(self.x[a], self.old[a]), sub(self.x[b], self.old[b]));
            let k = 0.1 / (wa + wb);
            let go = add(d.map(|v| v * s), slid, -k);
            self.x[a] = add(self.x[a], go, wa);
            self.x[b] = add(self.x[b], go, -wb);
        }
    }

    fn pull(&mut self, free: &[f32]) {
        for (c, t) in self.ties.iter().enumerate() {
            let (a, b) = (t[0] as usize, t[1] as usize);
            let w = free[a] + free[b];
            if w == 0.0 {
                continue;
            }
            let d = sub(self.x[b], self.x[a]);
            let l = long(d).max(1e-9);
            let off = l - self.len[c];
            let share = if c >= self.part[1] {
                if off > 0.0 {
                    continue;
                }
                0.2
            } else if off < 0.0 {
                0.06
            } else if c < self.part[0] {
                1.0
            } else {
                0.5
            };
            let k = share * off / l / w;
            self.x[a] = add(self.x[a], d, k * free[a]);
            self.x[b] = add(self.x[b], d, -k * free[b]);
        }
    }

    /// One picture on, `time` seconds long.
    pub fn frame(
        &mut self,
        body: &Body,
        hand: &Hand,
        balls: &[Ball],
        time: f32,
        ground: Option<f32>,
    ) {
        let n = self.x.len();
        let steps = (time * 600.0).ceil().max(1.0) as usize;
        let dt = time / steps as f32;
        let reach = (self.knit.thick * 0.5).min(dt);
        let mut free = vec![1.0f32; n];
        for p in hand.points {
            free[*p as usize] = 0.0;
        }
        let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in self.x.iter().chain(hand.goal) {
            for a in 0..3 {
                low[a] = low[a].min(p[a] - time - NEAR);
                high[a] = high[a].max(p[a] + time + NEAR);
            }
        }
        let skin = Skin::new(body, low, high);
        let threads = std::thread::available_parallelism().map_or(4, |k| k.get().min(8));
        let size = n.div_ceil(threads).max(1);
        for (x, ride) in self.x.iter().zip(&mut self.ride) {
            *ride = (skin.at(*x, 0.0)).map_or([0.0; 3], |(d, _, go)| go.map(|v| v * carried(d) / steps as f32));
        }
        for s in 0..steps {
            for p in 0..n {
                // Cloth on the skin goes along with it; only what it does besides counts as its speed.
                self.x[p] = add(self.x[p], self.ride[p], 1.0);
                self.old[p] = self.x[p];
                if free[p] > 0.0 {
                    let v = &mut self.v[p];
                    v[2] -= self.knit.gravity * dt;
                    let l = long(*v) * dt;
                    let k = (1.0 - 3.0 * dt) * if l > reach { reach / l } else { 1.0 };
                    self.x[p] = add(self.x[p], *v, k * dt);
                }
            }
            for (p, goal) in hand.points.iter().zip(hand.goal) {
                let p = *p as usize;
                let way = sub(*goal, self.x[p]);
                let l = long(way) / (steps - s) as f32;
                let k = if l > reach { reach / l } else { 1.0 };
                self.x[p] = add(self.x[p], way, k / (steps - s) as f32);
            }
            self.pull(&free);
            self.apart(&free);
            let now = (s + 1) as f32 / steps as f32;
            let (knit, skin, free) = (self.knit, &skin, &free);
            std::thread::scope(|scope| {
                let rows = (self.x.chunks_mut(size))
                    .zip(self.old.chunks(size))
                    .zip(self.v.chunks_mut(size))
                    .zip(self.ride.chunks_mut(size).zip(free.chunks(size)));
                for (((x, old), v), (ride, free)) in rows {
                    scope.spawn(move || {
                        for p in 0..x.len() {
                            ride[p] = [0.0; 3];
                            let found = skin.at(x[p], now);
                            if let Some((d, _, go)) = found {
                                ride[p] = go.map(|v| v * carried(d) / steps as f32);
                            }
                            if let Some((d, out, _)) = found
                                && d < TOUCH
                            {
                                let deep = (GAP - d).max(0.0);
                                x[p] = add(x[p], out, deep);
                                let way = sub(x[p], old[p]);
                                let along = add(way, out, -dot(way, out));
                                let l = long(along);
                                // The last bit sticks: that is where creases stay.
                                let hold = free[p] * (knit.grip * deep + knit.stick * dt);
                                let k = if l <= hold { 1.0 } else { hold / l };
                                x[p] = add(x[p], along, -k * free[p]);
                            }
                            for ball in balls {
                                let up = ball.lift(x[p], now);
                                if up > 0.0 {
                                    x[p] = add(x[p], ball.up, up);
                                }
                            }
                            if let Some(g) = ground
                                && x[p][2] < g + 0.001
                            {
                                x[p][2] = g + 0.001;
                                for a in 0..2 {
                                    x[p][a] -= (x[p][a] - old[p][a]) * 0.5;
                                }
                            }
                            // Whatever pushed it: never further in one step than half the cloth is thick.
                            let way = sub(x[p], old[p]);
                            let l = long(way);
                            let k = if l > reach { reach / l } else { 1.0 };
                            x[p] = add(old[p], way, k);
                            v[p] = way.map(|w| w * k / dt);
                        }
                    });
                }
            });
        }
    }
}

/// How many edges of the cloth pierce a face they do not belong to.
pub fn pierced(x: &[P], faces: &[[u32; 4]]) -> usize {
    let c = 1.0 / 0.008;
    let tris: Vec<[u32; 3]> = (faces.iter())
        .flat_map(|f| [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])
        .collect();
    let span = |ids: &[u32]| {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for i in ids {
            for a in 0..3 {
                lo[a] = lo[a].min(x[*i as usize][a]);
                hi[a] = hi[a].max(x[*i as usize][a]);
            }
        }
        let (l, h) = (cell(lo, c), cell(hi, c));
        let mut out = Vec::new();
        for i in l[0]..=h[0] {
            for j in l[1]..=h[1] {
                for k in l[2]..=h[2] {
                    out.push([i, j, k]);
                }
            }
        }
        out
    };
    let mut grid: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
    for (k, t) in tris.iter().enumerate() {
        for s in span(t) {
            grid.entry(s).or_default().push(k as u32);
        }
    }
    let mut edges: Vec<[u32; 2]> = (faces.iter())
        .flat_map(|f| (0..4).map(|k| [f[k].min(f[(k + 1) % 4]), f[k].max(f[(k + 1) % 4])]))
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let mut hits = 0;
    for e in edges {
        let mut near: Vec<u32> = (span(&e).iter())
            .filter_map(|s| grid.get(s))
            .flatten()
            .copied()
            .collect();
        near.sort_unstable();
        near.dedup();
        for t in near {
            let t = tris[t as usize];
            if t.iter().any(|i| e.contains(i)) {
                continue;
            }
            let [a, b, c] = t.map(|i| x[i as usize]);
            let (o, d) = (x[e[0] as usize], sub(x[e[1] as usize], x[e[0] as usize]));
            let (u, w) = (sub(b, a), sub(c, a));
            let h = cross(d, w);
            let g = dot(u, h);
            // In one plane with it: rounding alone would decide.
            if g.abs() <= 1e-3 * long(u) * long(w) * long(d) {
                continue;
            }
            let s = sub(o, a);
            let y = dot(s, h) / g;
            let q = cross(s, u);
            let z = dot(d, q) / g;
            let l = dot(w, q) / g;
            if y >= 0.0 && z >= 0.0 && y + z <= 1.0 && (0.0..=1.0).contains(&l) {
                hits += 1;
            }
        }
    }
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    const KNIT: Knit = Knit {
        snug: 0.9,
        thick: 0.0045,
        grip: 0.45,
        stick: 0.15,
        gravity: 9.81,
    };

    /// A tube of rings around z, `r` wide, from the ground up.
    fn tube(rings: usize, round: usize, r: f32, low: f32) -> (Vec<P>, Vec<[u32; 4]>, Vec<f32>) {
        let (mut x, mut f, mut s) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..rings {
            for i in 0..round {
                let a = i as f32 / round as f32 * std::f32::consts::TAU;
                x.push([r * a.cos(), r * a.sin(), low + j as f32 * 0.005]);
                s.push(j as f32 * 0.005);
                if j + 1 < rings {
                    let (p, q) = (j * round + i, j * round + (i + 1) % round);
                    f.push([p, q, q + round, p + round].map(|k| k as u32));
                }
            }
        }
        (x, f, s)
    }

    fn leg(r: f32) -> (Vec<P>, Vec<[u32; 3]>) {
        let (x, f, _) = tube(60, 48, r, 0.0);
        let t = f.iter().flat_map(|f| [[f[0], f[1], f[2]], [f[0], f[2], f[3]]]);
        (x, t.collect())
    }

    #[test]
    fn worn_cloth_stays_and_follows_the_leg() {
        let (body, tris) = leg(0.04);
        let (x, f, s) = tube(30, 50, 0.041, 0.06);
        let mut cloth = Cloth::new(&x, &f, &s, KNIT);
        let mut from = body;
        for _ in 0..24 {
            let to: Vec<P> = from.iter().map(|p| [p[0] + 0.02, p[1], p[2]]).collect();
            let none = Hand { points: &[], goal: &[] };
            cloth.frame(&Body { from: &from, to: &to, tris: &tris }, &none, &[], 1.0 / 24.0, None);
            from = to;
        }
        let off = (cloth.x.iter().zip(&x))
            .map(|(a, b)| long(sub(*a, [b[0] + 0.48, b[1], b[2]])))
            .fold(0.0, f32::max);
        assert!(off < 0.008, "{off} m from where the leg took it");
        assert_eq!(pierced(&cloth.x, &f), 0);
    }

    #[test]
    fn a_tube_pushed_together_does_not_go_through_itself() {
        let (body, tris) = leg(0.04);
        let (x, f, s) = tube(36, 50, 0.041, 0.04);
        let mut cloth = Cloth::new(&x, &f, &s, KNIT);
        let top: Vec<u32> = (35 * 50..36 * 50).collect();
        let skin = Body { from: &body, to: &body, tris: &tris };
        for k in 1..=30 {
            let down = 0.11 * k as f32 / 30.0;
            let goal: Vec<P> = (top.iter())
                .map(|p| x[*p as usize])
                .map(|p| [p[0] * 1.2, p[1] * 1.2, p[2] - down])
                .collect();
            cloth.frame(&skin, &Hand { points: &top, goal: &goal }, &[], 1.0 / 24.0, Some(0.0));
        }
        assert!(cloth.x.iter().flatten().all(|v| v.is_finite()));
        assert!((cloth.x[top[0] as usize][2] - 0.105).abs() < 0.01);
        let hits = pierced(&cloth.x, &f);
        assert_eq!(hits, 0, "edges go through the cloth");
        assert!(cloth.x.iter().all(|p| p[0].hypot(p[1]) > 0.0385));
    }

    #[test]
    fn a_ball_rolls_under_the_cloth_and_it_closes_behind_it() {
        let (body, tris) = leg(0.04);
        let (x, f, s) = tube(40, 50, 0.041, 0.04);
        let mut cloth = Cloth::new(&x, &f, &s, KNIT);
        let skin = Body { from: &body, to: &body, tris: &tris };
        let none = Hand { points: &[], goal: &[] };
        let r = 0.012;
        let at = |k: usize| [0.04 + r, 0.0, 0.02 + 0.11 * k as f32 / 36.0];
        for k in 0..36 {
            let ball = Ball { from: at(k), to: at(k + 1), radius: r, up: [1.0, 0.0, 0.0] };
            cloth.frame(&skin, &none, &[ball], 1.0 / 24.0, None);
        }
        let end = at(36);
        assert!(cloth.x.iter().all(|p| long(sub(*p, end)) > r * 0.97));
        let over = cloth.x.iter().map(|p| p[0]).fold(0.0, f32::max);
        assert!(over > 0.04 + 2.0 * r, "it is not over the ball: {over}");
        let behind = (cloth.x.iter().filter(|p| p[2] < end[2] - 0.05)).map(|p| p[0]);
        assert!(behind.fold(0.0, f32::max) < 0.045, "it stands open behind the ball");
        assert_eq!(pierced(&cloth.x, &f), 0);
    }

    #[test]
    fn a_crossing_is_seen() {
        let x = [
            [0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.01, 0.0], [0.0, 0.01, 0.0],
            [0.004, 0.003, -0.005], [0.02, 0.003, -0.005], [0.02, 0.003, 0.005], [0.004, 0.003, 0.005],
        ];
        assert_eq!(pierced(&x[..4], &[[0, 1, 2, 3]]), 0);
        assert!(pierced(&x, &[[0, 1, 2, 3], [4, 5, 6, 7]]) > 0);
    }
}
