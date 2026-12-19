//! Discounted regressions on forecast disagreements and signal histories.
use super::{Map, Q, T, quantile};

struct Track {
    start: usize,
    offset: usize,
    history: Vec<f64>,
    stats: Vec<[f64; 2]>,
    retain: f64,
}

pub(crate) struct Pooled {
    rows: [Vec<(usize, f64)>; 2],
    tracks: Vec<Track>,
    energy: [f64; 8],
    last: [f64; 2],
    delta: [f64; 4],
    t: usize,
    pred: f64,
    pub(crate) warp: Map,
}

impl Pooled {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mode = usize::from(data.first()? >> 6);
        if mode > 1 {
            return None;
        }
        let mut rows: [Vec<_>; 2] = Default::default();
        let mut active = [false; 48];
        for (r, row) in rows.iter_mut().enumerate() {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            let count = if r == 0 { count & 63 } else { count };
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[idx, w] in terms.as_chunks::<2>().0 {
                let i = usize::from(idx);
                *active.get_mut(i / 4)? = true;
                row.push((i, f64::from(w as i8) / f64::from(1u32 << shift)));
            }
            data = tail;
        }
        let bounds = [0, 16, 64, 256 << (2 * mode)];
        let mut tracks = Vec::new();
        for (i, used) in active.into_iter().enumerate() {
            if !used {
                continue;
            }
            let g = i % 3;
            tracks.push(Track {
                start: bounds[g],
                offset: i * 4,
                history: vec![0.; 2048],
                stats: vec![[0.; 2]; bounds[g + 1] - bounds[g]],
                retain: [0.9921875, 0.999755859375][i / 3 % 2],
            });
        }
        Some((
            Self {
                rows,
                tracks,
                energy: [0.; 8],
                last: [0.; 2],
                delta: [0.; 4],
                t: 0,
                pred: 0.,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    fn features(&self) -> [f64; 192] {
        let mut z = [0.; 192];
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
            z[track.offset + 3] = sums[0].asinh();
            for (i, s) in sums.into_iter().enumerate() {
                z[track.offset + i] = s.asinh();
            }
        }
        z
    }
    pub(crate) fn predict(&mut self, pred: i16, forecasts: &[i16]) {
        self.pred = f64::from(pred);
        self.delta = [0, 2, 3, 6].map(|i| f64::from(forecasts[i]) - self.pred);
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
        let [a, b, c, e] = self.delta;
        let signals = [
            a,
            b,
            c,
            e,
            y - self.pred,
            y - self.last[0],
            y - 2. * self.last[0] + self.last[1],
            d,
        ];
        self.last = [y, self.last[0]];
        let mut norm = [0.; 8];
        for (i, power) in self.energy.iter_mut().enumerate() {
            let z = signals[i];
            norm[i] = (z / (0.01 + *power).sqrt()).clamp(-5., 5.);
            *power += (z * z - *power) / 32.;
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
            track.history[self.t & 2047] = norm[track.offset / 24];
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
        self.update(f64::from(x), d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_bad_rows() {
        for b in [
            &[128, 0, 0, 0][..],
            &[33, 0],
            &[1, 0, 192, 0, 0, 0],
            &[0, 31, 0, 0],
            &[0, 0, 1, 0],
        ] {
            assert!(Pooled::read(b).is_none());
        }
    }
    #[test]
    fn python_reference_after_wrap() {
        let indices: [u8; 18] = [
            0, 9, 19, 29, 38, 47, 50, 69, 84, 95, 104, 127, 138, 147, 167, 171, 186, 191,
        ];
        for (mode, expected) in [
            [
                0.32559627294540405,
                -0.06888055801391602,
                0.06141721084713936,
                -0.2127133309841156,
                -0.013272545300424099,
                -0.07920140773057938,
                -0.997546374797821,
                -9.149443626403809,
                -0.022693857550621033,
                0.2739401161670685,
                1.0896707773208618,
                0.5220850706100464,
                0.022040512412786484,
                0.25696489214897156,
                0.07466914504766464,
                -2.4954652786254883,
                -2.6149001121520996,
                -5.136648178100586,
            ],
            [
                0.32559627294540405,
                0.41799184679985046,
                0.06141721084713936,
                -0.2127133309841156,
                -0.013272545300424099,
                0.015654277056455612,
                -0.997546374797821,
                -10.736434936523438,
                -0.022693857550621033,
                1.0293818712234497,
                2.678582191467285,
                0.5220850706100464,
                0.022040512412786484,
                0.25696489214897156,
                0.29075536131858826,
                -2.4954652786254883,
                -2.6149001121520996,
                -6.727240085601807,
            ],
        ]
        .into_iter()
        .enumerate()
        {
            let mut data = vec![(mode as u8) << 6 | 18, 0];
            for i in indices {
                data.extend([i, 1]);
            }
            data.extend([0, 0]);
            let (mut model, tail) = Pooled::read(&data).unwrap();
            assert!(tail.is_empty());
            for t in 0i16..2112 {
                let bank: [i16; 11] = std::array::from_fn(|i| t % (13 + 2 * i as i16) - 8);
                model.predict(t % 31 - 15, &bank);
                model.update(f64::from(t % 43 - 21), f64::from(t % 19 - 9) / 4.);
            }
            let z = model.features();
            for (i, val) in indices.into_iter().zip(expected) {
                assert!((z[usize::from(i)] - val).abs() < 1e-5);
            }
        }
    }
}
