//! Discounted regressions on normalized forecast errors minus past location scores.
use super::{Map, Q, T, quantile};

struct Track {
    start: usize,
    offset: usize,
    history: Vec<f64>,
    stats: Vec<[f64; 2]>,
    retain: f64,
}

pub(crate) struct Subtract {
    rows: [Vec<(usize, f64)>; 2],
    tracks: Vec<Track>,
    energy: [f64; 2],
    mode: usize,
    t: usize,
    pred: f64,
    pub(crate) warp: Map,
}

impl Subtract {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mode = usize::from(data.first()? >> 6);
        if mode > 1 {
            return None;
        }
        let mut rows: [Vec<_>; 2] = Default::default();
        let mut active = [false; 72];
        for (r, row) in rows.iter_mut().enumerate() {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            let count = if r == 0 { count & 63 } else { count };
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[idx, w] in terms.as_chunks::<2>().0 {
                let i = usize::from(idx);
                *active.get_mut(i / 3)? = true;
                row.push((i, f64::from(w as i8) / f64::from(1u32 << shift)));
            }
            data = tail;
        }
        let bounds = [0, 32, 256, 1024 >> mode];
        let mut tracks = Vec::new();
        for (i, used) in active.into_iter().enumerate() {
            if !used {
                continue;
            }
            let g = i / 3 % 3;
            tracks.push(Track {
                start: bounds[g],
                offset: i * 3,
                history: vec![0.; 2048],
                stats: vec![[0.; 2]; bounds[g + 1] - bounds[g]],
                retain: [0.984375, 0.9990234375, 0.99993896484375][i % 3],
            });
        }
        Some((
            Self {
                rows,
                tracks,
                energy: [0.; 2],
                mode,
                t: 0,
                pred: 0.,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    fn features(&self) -> [f64; 216] {
        let mut z = [0.; 216];
        for track in &self.tracks {
            let mut sums = [0.; 3];
            for (k, &[p, m]) in track
                .stats
                .iter()
                .take(self.t.saturating_sub(track.start))
                .enumerate()
            {
                let signal = track.history[(self.t - 1 - track.start - k) & 2047];
                let v = m + 0.5;
                let w = p / v;
                sums[0] += signal * w;
                sums[1] += signal * w * p * p / v;
                sums[2] += signal * w.abs();
            }
            for (i, s) in sums.into_iter().enumerate() {
                z[track.offset + i] = s.asinh();
            }
        }
        z
    }
    pub(crate) fn predict(&mut self, pred: i16) {
        self.pred = f64::from(pred);
        let z = self.features();
        let sum = |r: usize| self.rows[r].iter().map(|&(i, w)| z[i] * w).sum::<f64>();
        self.warp = Map(
            (sum(0).clamp(-0.6, 0.6) * Q as f64) as i64,
            ((-sum(1).clamp(-0.4, 0.4)).exp() * Q as f64) as i64,
            false,
            None,
        );
    }
    fn update(&mut self, y: f64, d: f64) {
        let norm = self.energy.map(|e| (y / (0.01 + e).sqrt()).clamp(-5., 5.));
        for (i, e) in self.energy.iter_mut().enumerate() {
            *e += (y * y - *e) / [[8., 128.], [4., 64.]][self.mode][i];
        }
        for track in &mut self.tracks {
            for (k, [p, v]) in track
                .stats
                .iter_mut()
                .take(self.t.saturating_sub(track.start))
                .enumerate()
            {
                let s = track.history[(self.t - 1 - track.start - k) & 2047];
                *p = track.retain * *p + s * d;
                *v = track.retain * *v + s * s;
            }
            let i = track.offset / 27;
            track.history[self.t & 2047] =
                norm[i / 4] - [[0.5, 0.875, 1., 1.25], [0., 0.5, 1., 1.5]][self.mode][i % 4] * d;
        }
        self.t += 1;
    }
    pub(crate) fn observe(&mut self, x: i16, lo: u32, hi: u32) {
        let phi = |v| {
            if v == 0 || v == T {
                return 0.;
            }
            let z = quantile(v) as f64 / Q as f64;
            (-0.5 * z * z).exp() * 0.3989422804014327
        };
        let d = ((phi(lo) - phi(hi)) * f64::from(T) / f64::from(hi - lo)).clamp(-5., 5.);
        self.update(f64::from(x) - self.pred, d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_rows() {
        for b in [
            &[128, 0, 0, 0][..],
            &[33, 0],
            &[1, 0, 216, 0, 0, 0],
            &[0, 31, 0, 0],
            &[0, 0, 1, 0],
        ] {
            assert!(Subtract::read(b).is_none());
        }
    }
    #[test]
    fn matches_python_after_history_wrap() {
        let indices: [u8; 14] = [0, 13, 26, 29, 44, 60, 89, 105, 113, 145, 166, 182, 193, 214];
        for (mode, expected) in [
            [
                -2.5531718730926514,
                -7.692922592163086,
                0.23216278851032257,
                -0.6907382011413574,
                0.9465250968933105,
                0.7510110139846802,
                -0.23469501733779907,
                -4.925572872161865,
                -0.10569653660058975,
                -7.800023078918457,
                4.982664585113525,
                -1.2166787385940552,
                4.688557147979736,
                -9.543527603149414,
            ],
            [
                -3.0599873065948486,
                -3.0480830669403076,
                -0.2182367742061615,
                -1.1613911390304565,
                0.437039852142334,
                0.4504971206188202,
                -0.2963073253631592,
                -4.082963466644287,
                -0.10774421691894531,
                -7.678295135498047,
                5.083062171936035,
                -1.9766217470169067,
                -3.979325771331787,
                -9.328667640686035,
            ],
        ]
        .into_iter()
        .enumerate()
        {
            let mut data = vec![(mode as u8) << 6 | 14, 0];
            for i in indices {
                data.extend([i, 1]);
            }
            data.extend([0, 0]);
            let (mut state, tail) = Subtract::read(&data).unwrap();
            assert!(tail.is_empty());
            for i in 0..2112 {
                let t = f64::from(i);
                state.update(t * (t * 0.312).sin() - (t * 0.07).cos(), (t * 0.33).sin());
            }
            let z = state.features();
            for (i, val) in indices.into_iter().zip(expected) {
                assert!((z[usize::from(i)] - val).abs() < 1e-5);
            }
        }
    }
}
