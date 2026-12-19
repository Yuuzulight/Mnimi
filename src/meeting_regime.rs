//! Three-state conditional scale mixture. The two outer states have
//! narrower and wider normal scores. The middle one keeps the original CDF.
use crate::meeting_stack::{normal, quantile};
const T: u64 = 1 << 30;
const N: u64 = T - 65536;
const P: u64 = 1 << 24;
#[derive(Clone)]
pub(crate) struct Regime {
    pub(crate) compensated_burg: bool,
    pub(crate) pooled: bool,
    pub(crate) subtract: bool,
    pub(crate) trust: bool,
    pub(crate) weighted: bool,
    pub(crate) kernel: bool,
    pub(crate) rotate: bool,
    pub(crate) bands: bool,
    pub(crate) jump: bool,
    pub(crate) hybrid: bool,
    pub(crate) joint: bool,
    pub(crate) beam: bool,
    pub(crate) pitch: bool,
    pub(crate) attention: bool,
    pub(crate) cross: bool,
    state: [u64; 2],
    prior: u64,
    shift: u8,
    factors: [i64; 2],
}
impl Regime {
    pub(crate) fn new(id: u8) -> Option<Self> {
        // Reciprocal scale pairs in Q16. Integer constants are format data.
        let factors = *[
            [67195, 63918],
            [68896, 62340],
            [72429, 59300],
            [80047, 53656],
            [97770, 43931],
        ]
        .get(usize::from(id >> 5))?;
        let shift = 1 + (id & 7) * 2;
        let prior = P >> (2 + ((id >> 3) & 3) * 2);
        Some(Self {
            compensated_burg: false,
            pooled: false,
            subtract: false,
            trust: false,
            weighted: false,
            kernel: false,
            rotate: false,
            bands: false,
            jump: false,
            hybrid: false,
            joint: false,
            beam: false,
            pitch: false,
            attention: false,
            cross: false,
            state: [prior; 2],
            prior,
            shift,
            factors,
        })
    }
    pub(crate) fn edges(&self, x: u32, sym: u32) -> [u32; 3] {
        let v = u64::from(x - sym);
        if v == 0 || v == N {
            return [x; 3];
        }
        let q = quantile(((v * T + N / 2) / N) as u32);
        let alt = self
            .factors
            .map(|k| sym + ((u64::from(normal((q * k) >> 16)) * N + T / 2) >> 30) as u32);
        [alt[0], alt[1], self.blend([alt[0], alt[1], x], x)]
    }
    pub(crate) fn blend(&self, alt: [u32; 3], x: u32) -> u32 {
        let [a, b] = self.state;
        let mix =
            (a * u64::from(alt[0]) + b * u64::from(alt[1]) + (P - a - b) * u64::from(x) + P / 2)
                / P;
        mix as u32
    }
    pub(crate) fn update(&mut self, lo: [u32; 3], hi: [u32; 3], base: u32) {
        let mass: [u64; 2] = std::array::from_fn(|i| self.state[i] * u64::from(hi[i] - lo[i]));
        let den = mass[0] + mass[1] + (P - self.state[0] - self.state[1]) * u64::from(base);
        for (a, m) in self.state.iter_mut().zip(mass) {
            let post = (u128::from(m) * u128::from(P) / u128::from(den)) as u64;
            *a = (post * ((1 << self.shift) - 1) + self.prior) >> self.shift;
        }
    }
}
#[test]
fn ordered_interval_floor() {
    for id in 0..160 {
        let mut r = Regime::new(id).unwrap();
        let mut prev = [0; 3];
        for i in 1..=256 {
            let x = i << 22;
            let edge = r.edges(x, i * 256);
            assert!(edge.iter().zip(prev).all(|(a, b)| *a > b));
            prev = edge;
        }
        assert_eq!(prev, [T as u32; 3]);
        for _ in 0..256 {
            r.update([0; 3], [1, T as u32 - 65535, 1], 1);
            assert!(r.state.iter().sum::<u64>() < P);
        }
    }
    assert!(Regime::new(160).is_none());
}
