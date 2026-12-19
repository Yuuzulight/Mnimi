//! Sparse products of features available before each sample.
#[path = "meeting_attention.rs"]
pub(crate) mod attention;
#[path = "meeting_bands.rs"]
pub(crate) mod bands;
#[path = "meeting_beam.rs"]
pub(crate) mod beam;
#[path = "meeting_burg.rs"]
mod burg;
#[path = "meeting_hybrid.rs"]
pub(crate) mod hybrid;
#[path = "meeting_jump.rs"]
pub(crate) mod jump;
#[path = "meeting_kernel.rs"]
pub(crate) mod kernel;
#[path = "meeting_latent.rs"]
mod latent;
#[path = "meeting_online.rs"]
mod online;
#[path = "meeting_pitch.rs"]
pub(crate) mod pitch;
#[path = "meeting_pooled.rs"]
pub(crate) mod pooled;
#[path = "meeting_rotate.rs"]
pub(crate) mod rotate;
#[path = "meeting_subtract.rs"]
pub(crate) mod subtract;
#[path = "meeting_trust.rs"]
pub(crate) mod trust;
#[path = "meeting_weighted.rs"]
pub(crate) mod weighted;
use crate::meeting_stack::{normal, quantile};
const T: u32 = 1 << 30;
const Q: i64 = 1 << 24;
const WIDTH: usize = 194;
struct Extended {
    means: [[[f64; 2]; 4]; 6],
    variance: [f64; 128],
}

#[derive(Clone, Copy)]
pub(crate) struct Map(i64, i64, bool, Option<ZeroMass>);

#[derive(Clone, Copy)]
pub(crate) struct ZeroMass {
    origin: u32,
    share: u64,
}
impl ZeroMass {
    pub(crate) fn new(bytes: &[u8; 7], forecast: i16, scale: u32) -> Self {
        let s = (f64::from(scale) / 256.).max(1.);
        let z = f64::from(forecast) / s;
        let level = s.ln();
        let inputs = [1., level, level.min(1.), z, z.abs(), z * z / 4.];
        let log = inputs
            .iter()
            .zip(&bytes[1..])
            .map(|(a, &b)| a * f64::from(b as i8))
            .sum::<f64>()
            / f64::from(1u32 << bytes[0]);
        let mass = if z.abs() < 6. {
            (log.clamp(-12., 3.) - z * z / 2.).exp() / (2.506628 * s)
        } else {
            0.
        };
        Self {
            origin: (32768 + i32::from(forecast.wrapping_neg())) as u32,
            share: (mass / (1. + mass) * f64::from(T)).round() as u64,
        }
    }
    pub(crate) fn adjust(self, v: u32, symbol: u32) -> u32 {
        // Preserve one count per symbol before mixing the remaining mass.
        let a = u64::from(v - symbol);
        let b = if symbol > self.origin {
            u64::from(T - 65536)
        } else {
            0
        };
        symbol + ((a * (u64::from(T) - self.share) + b * self.share) >> 30) as u32
    }
}
impl Map {
    pub(crate) fn residual(self, value: u32, symbol: u32) -> u32 {
        let n = u64::from(T - 65536);
        let v = u64::from(value - symbol);
        if v == 0 || v == n || (self.0 == 0 && self.1 == Q) {
            return value;
        }
        self.cdf(((v * u64::from(T) + n / 2) / n) as u32, symbol)
    }
    pub(crate) fn cdf(self, v: u32, symbol: u32) -> u32 {
        let value = self.base(v, symbol);
        self.3.map_or(value, |mass| mass.adjust(value, symbol))
    }
    fn base(self, v: u32, symbol: u32) -> u32 {
        if v == 0 || v == T {
            return v;
        }
        let z = ((quantile(v) - self.0) * self.1) >> 24;
        let total = u64::from(T - 65536);
        let q = (u64::from(normal(z)) * total) >> 30;
        if !self.2 {
            return symbol + q as u32;
        }
        // Compress the outer tails symmetrically before restoring the uniform floor.
        let d = q.min(total - q);
        let m = (4 * d - 3 * d.min(131072)) * total / (4 * total - 6 * 131072);
        symbol
            + if q <= total / 2 {
                m as u32
            } else {
                (total - m) as u32
            }
    }
}

enum Tree {
    Leaf(i8),
    Branch(usize, i8, Box<[Tree; 2]>),
}
impl Tree {
    fn read(data: &mut &[u8], leaf: bool, remaining: &mut usize) -> Option<Self> {
        let (&v, tail) = data.split_first()?;
        *data = tail;
        if leaf {
            return Some(Self::Leaf(v as i8));
        }
        *remaining = remaining.checked_sub(1)?;
        let (&flags, tail) = data.split_first()?;
        *data = tail;
        if v as usize >= WIDTH || flags >= 128 || flags & 31 >= 30 {
            return None;
        }
        Some(Self::Branch(
            v as usize,
            (flags & 31) as i8 - 15,
            Box::new([
                Self::read(data, flags & 32 != 0, remaining)?,
                Self::read(data, flags & 64 != 0, remaining)?,
            ]),
        ))
    }
    fn value(&self, z: &[f64; WIDTH]) -> i32 {
        match self {
            Self::Leaf(v) => i32::from(*v),
            Self::Branch(j, t, children) => {
                children[usize::from((z[*j] * 5.).round_ties_even() > f64::from(*t))].value(z)
            }
        }
    }
}
#[derive(Default)]
struct Polarity {
    samples: [[f64; 6]; 2],
    rows: [Vec<(usize, f64)>; 2],
    seen: usize,
}
impl Polarity {
    fn adjust(&self, k: usize, s: f64) -> f64 {
        self.rows[k]
            .iter()
            .map(|&(idx, w)| {
                let lag = idx % 6;
                if lag >= self.seen {
                    return 0.;
                }
                let y = self.samples[idx / 120][lag];
                let sign = if y == 0. { 0. } else { y.signum() };
                let val = match (idx % 120) / 12 {
                    0 => sign,
                    1 => sign / (y.abs() + 1.),
                    2 => sign * y.abs().ln_1p(),
                    3 => f64::from(y == 0.),
                    4 => f64::from(y > 0.) / (y.abs() + 1.),
                    5 => f64::from(y < 0.) / (y.abs() + 1.),
                    6 => sign * (y.abs() / 8.).min(1.),
                    a => sign * f64::from(y.abs() == (a - 6) as f64),
                };
                w * if idx % 12 >= 6 { val / s } else { val }
            })
            .sum()
    }
}
pub(crate) struct Mixture {
    pub(crate) online: Option<Box<online::Online>>,
    pub(crate) parameters: [f32; 17],
    rows: [Vec<(usize, usize, f64)>; 2],
}
impl Mixture {
    fn features(&self, p: f64, s: f64) -> [f32; 36] {
        let a = &self.parameters;
        let mut z = [0f32; 36];
        z[0] = 1.;
        z[1] = s.ln() as f32;
        z[2] = (p / s).asinh() as f32;
        for i in 0..4 {
            let (m, t, w) = (a[i * 3], a[i * 3 + 1], a[i * 3 + 2]);
            let j = 3 + i * 7;
            z[j..j + 7].copy_from_slice(&[
                m / s as f32,
                t / s as f32,
                w,
                (w + 1e-6).ln(),
                ((t + 0.01) / s as f32).ln(),
                m * w / s as f32,
                t * w / s as f32,
            ]);
        }
        for (k, v) in [4096., 4096., 65536., 65536., 4096.]
            .into_iter()
            .enumerate()
        {
            z[31 + k] = a[12 + k] / v;
        }
        for x in &mut z[1..] {
            *x = x.asinh().clamp(-4., 4.);
        }
        z
    }
    fn predict(&self, z: &[f32; 36]) -> [f64; 2] {
        std::array::from_fn(|k| {
            self.rows[k]
                .iter()
                .map(|&(i, j, w)| f64::from(z[i]) * f64::from(z[j]) * w)
                .sum()
        })
    }
}
pub(crate) struct Pairs {
    pub(crate) mixture: Option<Box<Mixture>>,
    burg: Option<burg::Bank>,
    latent: Option<latent::Bank>,
    polarity: Option<Box<Polarity>>,
    tails: bool,
    trees: Option<Box<[Vec<Tree>; 2]>>,
    extra: Option<Box<Extended>>,
    rows: [Vec<(usize, usize, f64)>; 2],
    last: [f64; 7],
    third: f64,
    means: [[f64; 5]; 7],
    history: [f64; 128],
    pos: usize,
}

impl Pairs {
    pub(crate) fn use_compensated_burg(&mut self) -> Option<()> {
        self.burg.as_mut()?.compensated = true;
        Some(())
    }

    pub(crate) fn read_version(mut data: &[u8], version: u8) -> Option<(Self, &[u8])> {
        if version == 100 {
            let (coeff, rest) = data.split_first_chunk::<7>()?;
            if !(4..=6).contains(&coeff[0]) {
                return None;
            }
            let (mut pairs, tail) = Self::read_version(rest, 99)?;
            pairs.mixture.as_mut()?.online.as_mut()?.zero = Some(*coeff);
            return Some((pairs, tail));
        }
        if matches!(version, 96..=99) {
            let (online, rest) = online::Online::read(data, version)?;
            let (mut pairs, tail) = Self::read_version(rest, 95)?;
            pairs.mixture.as_mut()?.online = Some(Box::new(online));
            return Some((pairs, tail));
        }
        if version == 95 {
            let (&base, rest) = data.split_first()?;
            if !(92..=94).contains(&base) {
                return None;
            }
            data = rest;
            let mut rows: [Vec<(usize, usize, f64)>; 2] = Default::default();
            for row in &mut rows {
                let (&[count, shift], rest) = data.split_first_chunk::<2>()?;
                if count > 32 || shift > 30 {
                    return None;
                }
                let (raw, rest) = rest.split_at_checked(3 * usize::from(count))?;
                for &[i, j, w] in raw.as_chunks::<3>().0 {
                    if i.max(j) >= 36 {
                        return None;
                    }
                    row.push((
                        usize::from(i),
                        usize::from(j),
                        f64::from(w as i8) / f64::from(1u32 << shift),
                    ));
                }
                data = rest;
            }
            let (mut pairs, tail) = Self::read_version(data, base)?;
            pairs.mixture = Some(Box::new(Mixture {
                online: None,
                parameters: [0.; 17],
                rows,
            }));
            return Some((pairs, tail));
        }
        if version == 94 {
            let (&base, data) = data.split_first()?;
            if !matches!(base, 92 | 93) {
                return None;
            }
            let (bank, rest) = burg::Bank::read(data)?;
            let (mut pairs, tail) = Self::read_version(rest, base)?;
            pairs.burg = Some(bank);
            return Some((pairs, tail));
        }
        if version == 93 {
            let (bank, rest) = latent::Bank::read(data)?;
            let (mut pairs, tail) = Self::read_version(rest, 92)?;
            pairs.latent = Some(bank);
            return Some((pairs, tail));
        }
        if version == 92 {
            let (&mode, tail) = data.split_first()?;
            if !(1..=3).contains(&mode) {
                return None;
            }
            data = tail;
            let mut state = Polarity::default();
            if mode & 2 != 0 {
                for row in &mut state.rows {
                    let (&[count, shift], rest) = data.split_first_chunk::<2>()?;
                    if count > 32 || shift > 30 {
                        return None;
                    }
                    let (terms, rest) = rest.split_at_checked(2 * usize::from(count))?;
                    for &[j, k] in terms.as_chunks::<2>().0 {
                        if j >= 240 {
                            return None;
                        }
                        row.push((
                            usize::from(j),
                            f64::from(k as i8) / f64::from(1u32 << shift),
                        ));
                    }
                    data = rest;
                }
            }
            let (mut model, tail) = Self::read_version(data, 91)?;
            model.tails = mode & 1 != 0;
            model.polarity = (mode & 2 != 0).then(|| Box::new(state));
            return Some((model, tail));
        }
        if version != 91 {
            return Self::read(data, version == 89);
        }
        let mut trees: [Vec<Tree>; 2] = Default::default();
        for row in &mut trees {
            let (&count, tail) = data.split_first()?;
            data = tail;
            if count > 8 {
                return None;
            }
            for _ in 0..count {
                row.push(Tree::read(&mut data, false, &mut 5)?);
            }
        }
        let (mut model, tail) = Self::read(data, true)?;
        model.trees = Some(Box::new(trees));
        Some((model, tail))
    }

    pub(crate) fn read(mut data: &[u8], expanded: bool) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        for row in &mut rows {
            let (&[count, shift], rest) = data.split_first_chunk::<2>()?;
            if count > 32 || shift > 30 {
                return None;
            }
            let (bytes, remaining) = rest.split_at_checked(3 * usize::from(count))?;
            for &[i, j, v] in bytes.as_chunks::<3>().0 {
                if usize::from(i.max(j)) >= if expanded { WIDTH } else { 94 } {
                    return None;
                }
                row.push((
                    usize::from(i),
                    usize::from(j),
                    f64::from(v as i8) / f64::from(1u32 << shift),
                ));
            }
            data = remaining;
        }
        Some((
            Self {
                mixture: None,
                burg: None,
                latent: None,
                polarity: None,
                tails: false,
                trees: None,
                extra: expanded.then(|| {
                    Box::new(Extended {
                        means: [[[0.; 2]; 4]; 6],
                        variance: [0.; 128],
                    })
                }),
                rows,
                last: [0.; 7],
                third: 0.,
                means: [[0.; 5]; 7],
                history: [0.; 128],
                pos: 0,
            },
            data,
        ))
    }
    pub(crate) fn predict(
        &mut self,
        p: i16,
        scale: u32,
        alt: &[i16],
        details: &[[i32; 4]; 11],
    ) -> Map {
        let forecast = p;
        let level = scale;
        let p = f64::from(p);
        let s = (f64::from(scale) / 256.).max(1.);
        let last = self.last[0];
        let mut z = [0.; WIDTH];
        z[..10].copy_from_slice(&[
            1.,
            s.ln(),
            p / s,
            (p - last) / s,
            (p - last - self.last[1]) / s,
            p,
            last,
            p - last,
            f64::from(p == 0.),
            f64::from(last == 0.),
        ]);
        for (k, [a, b, c, d, e]) in self.means.iter().copied().enumerate() {
            let (fast, mid, slow) = (c + 0.25, d + 0.25, e + 0.25);
            let start = 10 + k * 7;
            z[start..start + 7].copy_from_slice(&[
                self.last[k] / mid,
                a / mid,
                b / mid,
                (fast / mid).ln(),
                (mid / slow).ln(),
                (mid / s).ln(),
                (slow / s).ln(),
            ]);
        }
        let mean = alt.iter().map(|v| f64::from(*v)).sum::<f64>() / 11.;
        let mut variance = 0.;
        for (i, v) in alt.iter().take(11).enumerate() {
            let x = f64::from(*v);
            z[59 + i] = (x - p) / s;
            z[70 + i] = z[59 + i].abs();
            variance += (x - mean) * (x - mean);
        }
        z[81] = (variance / 11.).sqrt() / s;
        z[82] = (mean - p) / s;
        for (i, k) in [2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128].iter().enumerate() {
            z[83 + i] = self.history[(self.pos + 128 - k) % 128];
        }
        let end = if let Some(extra) = &self.extra {
            for (i, (row, &forecast)) in details.iter().zip(alt).enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    let diff = f64::from(v) / 256. - f64::from(forecast);
                    z[94 + 11 * j + i] = (if j == 0 { diff.clamp(-0.5, 0.5) } else { diff }) / s;
                }
            }
            for (k, &[a, b]) in extra.means.iter().flatten().enumerate() {
                z[138 + 2 * k] = a / (b + 0.25);
                z[139 + 2 * k] = ((b + 0.25) / s).ln();
            }
            for (i, k) in [1, 2, 4, 8, 16, 32, 64, 128].iter().enumerate() {
                z[186 + i] = extra.variance[(self.pos + 128 - k) % 128];
            }
            WIDTH
        } else {
            94
        };
        for v in &mut z[1..end] {
            *v = v.asinh().clamp(-3., 3.);
        }
        let dot = |k: usize| {
            self.rows[k]
                .iter()
                .map(|&(i, j, w)| z[i] * z[j] * w)
                .sum::<f64>()
        };
        if let Some(trees) = &self.trees {
            let correction = |k: usize| {
                f64::from(trees[k].iter().map(|tree| tree.value(&z)).sum::<i32>()) / 512.
            };
            let scale = (-dot(1).clamp(-0.4, 0.4)).exp();
            let shift = dot(0).clamp(-0.65, 0.65) + correction(0).clamp(-0.65, 0.65) / scale;
            let scale = scale * (-correction(1).clamp(-0.4, 0.4)).exp();
            let (shift, scale) = if let Some(pol) = &self.polarity {
                (
                    shift + pol.adjust(0, s).clamp(-0.65, 0.65) / scale,
                    scale * (-pol.adjust(1, s).clamp(-0.4, 0.4)).exp(),
                )
            } else {
                (shift, scale)
            };
            let shift = if let Some(bank) = &mut self.latent {
                shift + bank.predict(p, s) / scale
            } else {
                shift
            };
            let (shift, scale) = if let Some(bank) = &mut self.burg {
                let [mu, log] = bank.predict(p, s);
                (
                    shift + mu.clamp(-0.6, 0.6) / scale,
                    scale * (-log.clamp(-0.4, 0.4)).exp(),
                )
            } else {
                (shift, scale)
            };
            let (shift, scale) = if let Some(mix) = &mut self.mixture {
                let z = mix.features(p, s);
                let [mu, log] = mix.predict(&z);
                if let Some(online) = &mut mix.online {
                    let prior_shift = shift + mu.clamp(-0.65, 0.65) / scale;
                    let prior_scale = scale * (-log.clamp(-0.4, 0.4)).exp();
                    online.prior = Map(
                        (prior_shift * Q as f64) as i64,
                        (prior_scale * Q as f64) as i64,
                        self.tails,
                        None,
                    );
                    let [delta, width] = online.predict(&z[1..], alt, details, s);
                    return Map(
                        ((prior_shift + delta.clamp(-0.6, 0.6) / prior_scale) * Q as f64) as i64,
                        (prior_scale * (-width.clamp(-0.4, 0.4)).exp() * Q as f64) as i64,
                        self.tails,
                        online
                            .zero
                            .as_ref()
                            .map(|coeff| ZeroMass::new(coeff, forecast, level)),
                    );
                }
                (
                    shift + mu.clamp(-0.65, 0.65) / scale,
                    scale * (-log.clamp(-0.4, 0.4)).exp(),
                )
            } else {
                (shift, scale)
            };
            return Map(
                (shift * Q as f64) as i64,
                (scale * Q as f64) as i64,
                self.tails,
                None,
            );
        }
        Map(
            (dot(0).clamp(-0.65, 0.65) * Q as f64) as i64,
            ((-dot(1).clamp(-0.4, 0.4)).exp() * Q as f64) as i64,
            false,
            None,
        )
    }
    pub(crate) fn observe(&mut self, sample: i16, forecast: i16, lo: u32, hi: u32) {
        let phi = |v| {
            let z = quantile(v) as f64 / Q as f64;
            let p = if v == 0 || v == T {
                0.
            } else {
                (-0.5 * z * z).exp() * 0.3989422804014327
            };
            (p, z * p)
        };
        if let Some(online) = self.mixture.as_mut().and_then(|m| m.online.as_mut()) {
            let symbol = (i32::from(sample.wrapping_sub(forecast)) + 32768) as u32;
            let lower = online.prior.cdf(lo, symbol);
            let upper = online.prior.cdf(hi, symbol + 1);
            let (a, b) = phi(lower);
            let (c, d) = phi(upper);
            let factor = f64::from(T) / f64::from(upper - lower);
            online.observe([((a - c) * factor).clamp(-5., 5.), (b - d) * factor / 2.]);
        }
        let (a, b) = phi(lo);
        let (c, d) = phi(hi);
        let factor = f64::from(T) / f64::from(hi - lo);
        let score = ((a - c) * factor).clamp(-5., 5.);
        let x = f64::from(sample);
        if let Some(bank) = &mut self.burg {
            bank.observe(x);
        }
        if let Some(bank) = &mut self.latent {
            bank.observe(x);
        }
        let first = x - self.last[0];
        if let Some(pol) = &mut self.polarity {
            for (row, v) in pol.samples.iter_mut().zip([x, first]) {
                row.rotate_right(1);
                row[0] = v;
            }
            pol.seen += 1;
        }
        let second = first - self.last[1];
        let third = second - self.last[2];
        self.last = [
            x,
            first,
            second,
            third - self.third,
            x - f64::from(forecast),
            score,
            (b - d) * factor,
        ];
        self.third = third;
        if let Some(extra) = &mut self.extra {
            extra.variance[self.pos] = self.last[6];
            for (row, k) in extra.means.iter_mut().zip([0, 1, 2, 4, 5, 6]) {
                let y = self.last[k];
                for (pair, n) in row.iter_mut().zip([4., 16., 64., 256.]) {
                    pair[0] += (y - pair[0]) / n;
                    pair[1] += (y.abs() - pair[1]) / n;
                }
            }
        }
        self.history[self.pos] = score;
        self.pos = (self.pos + 1) % 128;
        for (row, y) in self.means.iter_mut().zip(self.last) {
            for (k, n) in [4., 16., 8., 64., 512.].into_iter().enumerate() {
                row[k] += ((if k < 2 { y } else { y.abs() }) - row[k]) / n;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_adjustment_preserves_all_symbols() {
        for (offset, scale) in [(0, Q), (-3 * Q, Q / 3), (3 * Q, Q * 3)] {
            let map = Map(offset, scale, true, None);
            let mut last = map.cdf(0, 0);
            assert_eq!(last, 0);
            for i in 1..=65536 {
                let next = map.cdf(i * (T / 65536), i);
                assert!(next > last);
                last = next;
            }
            assert_eq!(last, T);
        }
    }

    #[test]
    fn unseen_lags_do_not_count_as_zero_samples() {
        let mut p = Polarity::default();
        p.rows[0].extend([(36, 1.), (41, 2.), (162, 4.)]);
        assert_eq!(p.adjust(0, 2.), 0.);
        p.seen = 1;
        assert_eq!(p.adjust(0, 2.), 3.);
        p.seen = 6;
        assert_eq!(p.adjust(0, 2.), 5.);
    }
}

#[test]
fn zero_mass_keeps_integer_floor_at_wrapping_boundaries() {
    for p in [i16::MIN, -32767, -1, 0, 1, i16::MAX] {
        for scale in [1, 256, u32::MAX] {
            let mass = ZeroMass::new(&[4, 127, 0, 0, 0, 0, 0], p, scale);
            let mut last = 0;
            assert_eq!(mass.adjust(0, 0), 0);
            for i in 1..=65536 {
                let raw = if i < 32768 { i } else { i + T - 65536 };
                let next = mass.adjust(raw, i);
                assert!(next > last);
                last = next;
            }
            assert_eq!(last, T);
        }
    }
}
