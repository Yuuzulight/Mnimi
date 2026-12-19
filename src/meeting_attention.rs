//! Causal attention on normalized hidden activations. All history resets per archive.
use super::{Map, Q, T, quantile};

pub(crate) struct Attention {
    rows: [Vec<(usize, f64)>; 2],
    means: [f64; 128],
    vars: [f64; 128],
    keys: Vec<[f32; 128]>,
    targets: Vec<[f64; 2]>,
    at: usize,
    used: usize,
    size: usize,
    active: [bool; 16],
    pub(crate) warp: Map,
}

impl Attention {
    pub(crate) fn read(mut bytes: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        let mut active = [false; 16];
        let (&mode, rest) = bytes.split_first()?;
        let size = *[1024usize, 4096].get(mode as usize)?;
        bytes = rest;
        for row in &mut rows {
            let (&[count, shift], rest) = bytes.split_first_chunk::<2>()?;
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, rest) = rest.split_at_checked(usize::from(count) * 2)?;
            for pair in terms.as_chunks::<2>().0 {
                let i = pair[0] as usize;
                *active.get_mut(i / 3)? = true;
                row.push((i, f64::from(pair[1] as i8) / f64::from(1u32 << shift)));
            }
            bytes = rest;
        }
        Some((
            Self {
                rows,
                means: [0.; 128],
                vars: [1.; 128],
                keys: vec![[0.; 128]; size],
                targets: vec![[0.; 2]; size],
                at: 0,
                used: 0,
                size,
                active,
                warp: Map(0, Q, false, None),
            },
            bytes,
        ))
    }
    pub(crate) fn predict(&mut self, hidden: &[f32; 128]) {
        let mut key = [0f32; 128];
        let mut norm = 0.001f64;
        for (j, x) in hidden.iter().enumerate() {
            let v = f64::from((*x / 256.).asinh()) - self.means[j];
            self.means[j] += v / 256.;
            self.vars[j] += (v * v - self.vars[j]) / 256.;
            key[j] = (v / (0.001 + self.vars[j]).sqrt()) as f32;
            norm += f64::from(key[j] * key[j]);
        }
        for x in &mut key {
            *x /= norm.sqrt() as f32;
        }
        let mut acc = [[0.; 3]; 16];
        for (start, end, base) in [
            (1, 32, 0),
            (33, 128, 4),
            (129, 384, 8),
            (385, self.size, 12),
        ] {
            if !self.active[base..base + 4].iter().any(|x| *x) {
                continue;
            }
            for lag in start..=end.min(self.used) {
                let slot = (self.at + self.size - lag) & (self.size - 1);
                let mut lanes = [0f32; 8];
                for (a, b) in self.keys[slot]
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .zip(key.as_chunks::<8>().0)
                {
                    for j in 0..8 {
                        lanes[j] += a[j] * b[j];
                    }
                }
                let dot = lanes.iter().sum::<f32>();
                let sq = dot * dot;
                let fourth = sq * sq;
                let v = fourth * fourth;
                for (g, w) in [dot, v, v * v * dot, v * v * v * v].into_iter().enumerate() {
                    let a = &mut acc[base + g];
                    let w = f64::from(w);
                    a[0] += w * self.targets[slot][0];
                    a[1] += w * self.targets[slot][1];
                    a[2] += w * w;
                }
            }
        }
        self.keys[self.at] = key;
        let sum = |k: usize| {
            self.rows[k]
                .iter()
                .map(|&(i, w)| {
                    let a = acc[i / 3];
                    let den = (0.01 + a[2]).sqrt();
                    w * if i % 3 == 2 { den } else { a[i % 3] / den }
                })
                .sum::<f64>()
        };
        self.warp = Map(
            (sum(0).clamp(-0.6, 0.6) * Q as f64) as i64,
            ((-sum(1).clamp(-0.4, 0.4)).exp() * Q as f64) as i64,
            false,
            None,
        );
    }
    pub(crate) fn observe(&mut self, lo: u32, hi: u32) {
        let phi = |v| {
            let z = quantile(v) as f64 / Q as f64;
            let p = if v == 0 || v == T {
                0.
            } else {
                (-0.5 * z * z).exp() * 0.3989422804014327
            };
            (p, z * p)
        };
        let (a, b) = phi(lo);
        let (c, d) = phi(hi);
        let inv = f64::from(T) / f64::from(hi - lo);
        self.targets[self.at] = [((a - c) * inv).clamp(-5., 5.), (b - d) * inv * 0.5];
        self.at = (self.at + 1) & (self.size - 1);
        self.used = (self.used + 1).min(self.size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_rows_are_bounded() {
        for blob in [
            &[2, 0, 0, 0, 0][..],
            &[0, 33, 1],
            &[0, 0, 31, 0, 0],
            &[1, 1, 0, 48, 1, 0, 0],
            &[1, 1, 0, 0, 1, 1, 0],
        ] {
            assert!(Attention::read(blob).is_none());
        }
        let (_, tail) = Attention::read(&[1, 1, 4, 47, 255, 0, 0, 19]).unwrap();
        assert_eq!(tail, &[19]);
    }
    #[test]
    fn attention_reads_previous_sample_before_overwriting_slot() {
        let (mut state, _) = Attention::read(&[0, 1, 4, 36, 1, 0, 0]).unwrap();
        let mut h = [0.; 128];
        h[0] = 256.;
        state.predict(&h);
        assert_eq!(state.warp.0, 0);
        state.observe(T / 2, T);
        for _ in 1..1024 {
            state.predict(&[0.; 128]);
            state.observe(0, T);
        }
        assert_eq!(state.at, 0);
        state.predict(&h);
        assert!(state.warp.0 > 0);
        state.observe(0, T);
        state.predict(&h);
        assert_eq!(state.warp.0, 0);
    }
}
