//! Normalized polynomial weights and fractional-delay peak estimates.
use super::{Map, Q, T, quantile};
const MASK: usize = 1023;
struct Track {
    source: usize,
    alpha: f64,
    start: usize,
    kind: u8,
    energy: Vec<f64>,
    cross: Vec<f64>,
}
impl Track {
    fn new(source: usize, span: usize, start: usize, kind: u8) -> Self {
        Self {
            source,
            alpha: 1. / span as f64,
            start,
            kind,
            energy: vec![0.; MASK + 1],
            cross: vec![0.; 769],
        }
    }
    fn step(&mut self, t: usize, h: &[[f64; 4]], z: &mut [f64]) {
        if t == 0 {
            return;
        }
        let y = h[(t - 1) & MASK][self.source];
        let prev = self.energy[(t - 1) & MASK];
        self.energy[t & MASK] = prev + self.alpha * (y * y - prev);
        let a = self.energy[t & MASK] + 0.01;
        let mut sim = [0.; 769];
        let mut sums = [[[0.; 4]; 10]; 2];
        let peak = self.kind == 3;
        let sharp = self.kind == 1;
        let count = if sharp { 5 } else { 3 };
        let max = if peak { 769 } else { 768 };
        for lag in 1..=max.min(t - 1) {
            let j = t - lag;
            let cross = &mut self.cross[lag - 1];
            *cross += self.alpha * (y * h[(j - 1) & MASK][self.source] - *cross);
            let b = self.energy[j & MASK] + 0.01;
            let c = *cross / (a * b).sqrt();
            if peak {
                sim[lag - 1] = c;
                continue;
            }
            let q = 2. * *cross / (a + b);
            let [_, _, d, u] = h[j & MASK];
            let group = &mut sums[usize::from(lag > 64)];
            for (k, v) in [c, q].into_iter().enumerate() {
                let x = v * v;
                let powers = if sharp {
                    [v.abs(), x, x * x, x.powi(6), x.powi(16)]
                } else {
                    [x, x.powi(3), x.powi(9), 0., 0.]
                };
                for (i, w) in powers.iter().take(count).copied().enumerate() {
                    let s = &mut group[k * count + i];
                    s[0] += w * if v >= 0. { d } else { -d };
                    s[1] += w * u;
                    s[2] += w;
                    s[3] += w * w;
                }
            }
        }
        if peak {
            let out = &mut z[self.start..self.start + 18];
            for lag in 2..=768.min(t.saturating_sub(2)) {
                let j = t - lag;
                let (l, c, r) = (sim[lag - 2], sim[lag - 1], sim[lag]);
                if c.abs() < l.abs() || c.abs() < r.abs() {
                    continue;
                }
                let sign = if c > 0. { 1. } else { -1. };
                let curvature = sign * (2. * c - l - r);
                let delta = sign * 0.5 * (r - l) / (curvature + 1e-9);
                let grad = 0.5 * (h[(j - 1) & MASK][2] - h[(j + 1) & MASK][2]);
                let g = usize::from(lag > 32) + usize::from(lag > 192);
                for (i, w) in [c, c.powi(3), c.powi(7)].into_iter().enumerate() {
                    out[6 * g + 2 * i] += w * grad * delta;
                    out[6 * g + 2 * i + 1] += w * curvature * h[j & MASK][2];
                }
            }
            for v in out {
                *v = f64::from(v.asinh() as f32);
            }
            return;
        }
        let mut at = self.start;
        for group in sums {
            for [d, u, total, sq] in group.into_iter().take(2 * count) {
                let eps = if sharp { 1e-8 } else { 1e-6 };
                z[at] = f64::from((d / (total + eps)) as f32);
                z[at + 1] = f64::from((d / (sq + eps * eps).sqrt()) as f32);
                at += 2;
                if self.kind == 0 {
                    z[at] = f64::from((u / (total + eps)) as f32);
                    at += 1;
                }
                if !sharp {
                    z[at] = f64::from((total / (0.01 + sq.sqrt())).ln_1p() as f32);
                    at += 1;
                }
            }
        }
    }
}
pub(crate) struct Weighted {
    rows: [Vec<(usize, f64)>; 2],
    tracks: Vec<Track>,
    history: Vec<[f64; 4]>,
    t: usize,
    last: f64,
    pred: f64,
    pub(crate) warp: Map,
}
impl Weighted {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        let mode = data.first()? >> 6;
        let width = *[192, 240, 252].get(usize::from(mode))?;
        for (r, row) in rows.iter_mut().enumerate() {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            let count = if r == 0 { count & 63 } else { count };
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[i, w] in terms.as_chunks::<2>().0 {
                if usize::from(i) >= width {
                    return None;
                }
                row.push((
                    usize::from(i),
                    f64::from(w as i8) / f64::from(1u32 << shift),
                ));
            }
            data = tail;
        }
        let mut tracks = Vec::new();
        let mut add = |start: usize, size: usize, kind: u8, spans: &[usize]| {
            for source in 0..2 {
                for (i, &span) in spans.iter().enumerate() {
                    let at = start + (source * spans.len() + i) * size;
                    if rows
                        .iter()
                        .flatten()
                        .any(|(j, _)| (at..at + size).contains(j))
                    {
                        tracks.push(Track::new(source, span, at, kind));
                    }
                }
            }
        };
        match mode {
            0 => add(0, 48, 0, &[16, 64]),
            1 => add(0, 40, 1, &[8, 32, 128]),
            _ => {
                add(0, 36, 2, &[16, 64]);
                add(144, 18, 3, &[16, 64, 256]);
            }
        }
        Some((
            Self {
                rows,
                tracks,
                history: vec![[0.; 4]; MASK + 1],
                t: 0,
                last: 0.,
                pred: 0.,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    pub(crate) fn predict(&mut self, pred: i16) {
        self.pred = f64::from(pred);
        let mut z = [0.; 252];
        for track in &mut self.tracks {
            track.step(self.t, &self.history, &mut z);
        }
        let sum = |r: usize| self.rows[r].iter().map(|&(i, w)| w * z[i]).sum::<f64>();
        self.warp = Map(
            (sum(0).clamp(-0.6, 0.6) * Q as f64) as i64,
            ((-sum(1).clamp(-0.4, 0.4)).exp() * Q as f64) as i64,
            false,
            None,
        );
    }
    pub(crate) fn observe(&mut self, x: i16, lo: u32, hi: u32) {
        let phi = |v| {
            if v == 0 || v == T {
                return (0., 0.);
            }
            let z = quantile(v) as f64 / Q as f64;
            let p = (-0.5 * z * z).exp() * 0.3989422804014327;
            (p, z * p)
        };
        let (a, b) = phi(lo);
        let (c, e) = phi(hi);
        let scale = f64::from(T) / f64::from(hi - lo);
        let d = ((a - c) * scale).clamp(-5., 5.);
        let x = f64::from(x);
        self.history[self.t & MASK] = [x - self.last, x - self.pred, d, (b - e) * scale];
        self.t += 1;
        self.last = x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_headers() {
        for bad in [
            &[192, 0, 0, 0][..],
            &[33, 1],
            &[1, 0, 192, 0, 0, 0],
            &[65, 0, 240, 1, 0, 0],
            &[129, 0, 252, 1, 0, 0],
            &[0, 0, 64, 0],
        ] {
            assert!(Weighted::read(bad).is_none());
        }
    }
    #[test]
    fn python_reference_across_two_wraps() {
        for (mode, last, expected) in [
            (
                0,
                191,
                [
                    -0.7364532, 1.8115975, 2.568696, 1.6141957, 1.6571299, -4.7108483, 0.00744275,
                    2.5995214,
                ],
            ),
            (
                1,
                239,
                [
                    -0.70016885,
                    -2.6788805,
                    -3.6172996,
                    -0.12273096,
                    0.10256613,
                    -0.16532269,
                    -0.758991,
                    0.09979406,
                ],
            ),
            (
                2,
                251,
                [
                    -0.7364532,
                    -0.16531347,
                    2.0192258,
                    2.5838873,
                    2.0256755,
                    -0.24130592,
                    -0.08435097,
                    0.22807536,
                ],
            ),
        ] {
            let indices = [0, 19, 47, 71, 119, 145, 174, last];
            let mut bytes = vec![8 + mode * 64, 0];
            for i in indices {
                bytes.extend([i, 1]);
            }
            bytes.extend([0, 0, 9]);
            let (mut state, tail) = Weighted::read(&bytes).unwrap();
            assert_eq!(tail, &[9]);
            let mut prev = 0.;
            let mut z = [0.; 252];
            for t in 0..2113 {
                z.fill(0.);
                for track in &mut state.tracks {
                    track.step(t, &state.history, &mut z);
                }
                let i = t as f64;
                let x = i * (i * 0.312).sin();
                state.history[t & MASK] = [
                    x - prev,
                    x - (i * 0.07).cos(),
                    (i * 0.33).sin(),
                    (i * 0.48).cos(),
                ];
                prev = x;
            }
            for (idx, target) in indices.into_iter().zip(expected) {
                let got = z[usize::from(idx)];
                assert!(
                    (target - got).abs() < 1e-5,
                    "mode {mode} index {idx}: {got} vs {target}"
                );
            }
        }
    }
}
