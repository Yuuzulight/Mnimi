//! Recursive forecasts with alternative hypotheses for rounding to integer PCM.
const MODES: [(f64, f64); 6] = [
    (0., 0.),
    (0.5, 0.),
    (0.5, 1.),
    (0.5, 4.),
    (0., 1.),
    (0., 4.),
];
struct Filter {
    id: usize,
    cov: Vec<f64>,
    x: Vec<f64>,
    w: Vec<f64>,
    gain: Vec<f64>,
    den: f64,
    pred: f64,
}
impl Filter {
    fn new(id: usize) -> Self {
        let n = if id < 6 { 12 } else { 24 };
        let mut cov = vec![0.; n * n];
        for j in 0..n {
            cov[j * (n + 1)] = 1.;
        }
        Self {
            id,
            cov,
            x: vec![0.; n],
            w: vec![0.; n],
            gain: vec![0.; n],
            den: 1.,
            pred: 0.,
        }
    }
    fn predict(&mut self, p: f64, s: f64) -> [f32; 3] {
        let n = self.x.len();
        self.den = s * s;
        self.pred = 0.;
        for (j, row) in self.cov.chunks_exact_mut(n).enumerate() {
            row[j] += if n == 12 { 1e-5 } else { 1e-7 };
            self.gain[j] = row.iter().zip(&self.x).map(|(r, x)| r * x).sum();
            self.den += self.gain[j] * self.x[j];
            self.pred += self.w[j] * self.x[j];
        }
        [
            ((self.pred - p) / s) as f32,
            ((self.pred / s).tanh() / s) as f32,
            (self.den / (s * s)).ln() as f32,
        ]
    }
    fn observe(&mut self, x: f64) {
        let (step, noise) = MODES[self.id % 6];
        let half = if x == 0. { 0.5 + step } else { 0.5 };
        let center = if x == 0. { 0. } else { x + step * x.signum() };
        let r = noise * half * half;
        let value = center + ((self.pred - center) * r / (3. * self.den + r)).clamp(-half, half);
        for (j, row) in self.cov.chunks_exact_mut(self.x.len()).enumerate() {
            let g = self.gain[j] / self.den;
            self.w[j] += g * (value - self.pred);
            for (c, a) in row.iter_mut().zip(&self.gain) {
                *c -= g * a;
            }
        }
        self.x.rotate_right(1);
        self.x[0] = value;
    }
}
pub(super) struct Bank {
    filters: Vec<Filter>,
    terms: Vec<(usize, f64)>,
}
impl Bank {
    pub(super) fn read(data: &[u8]) -> Option<(Self, &[u8])> {
        let (&[count, shift], data) = data.split_first_chunk::<2>()?;
        if !(1..=32).contains(&count) || shift > 30 {
            return None;
        }
        let (raw, rest) = data.split_at_checked(2 * usize::from(count))?;
        let mut used = [false; 12];
        let mut terms = Vec::new();
        for &[j, w] in raw.as_chunks::<2>().0 {
            let j = usize::from(j);
            if j >= 36 {
                return None;
            }
            used[j / 3] = true;
            used[(j / 18) * 6] = true;
            terms.push((j, f64::from(w as i8) / f64::from(1u32 << shift)));
        }
        let filters = (0..12).filter(|&i| used[i]).map(Filter::new).collect();
        Some((Self { filters, terms }, rest))
    }
    pub(super) fn predict(&mut self, p: f64, s: f64) -> f64 {
        let mut values = [[0f32; 3]; 12];
        for f in &mut self.filters {
            values[f.id] = f.predict(p, s);
        }
        self.terms
            .iter()
            .map(|&(i, w)| {
                let mut v = values[i / 3][i % 3];
                if i / 3 % 6 != 0 {
                    v -= values[i / 18 * 6][i % 3];
                }
                f64::from(v.clamp(-16., 16.).asinh()) * w
            })
            .sum::<f64>()
            .clamp(-0.6, 0.6)
    }
    pub(super) fn observe(&mut self, x: f64) {
        for f in &mut self.filters {
            f.observe(x);
        }
    }
}
