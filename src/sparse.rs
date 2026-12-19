//! Sparse normalized adaptive prediction using only reconstructed stage inputs.

const HISTORY: usize = 2048;
const MAX_TAPS: usize = 40;
const SHORT: usize = 16;
const FIXED_NEAR: [usize; 36] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 22, 26, 30, 36, 42, 50, 60, 72, 86,
    104, 124, 150, 180, 216, 256, 320, 416, 576, 832,
];
const FIXED_WIDE: [usize; 32] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64, 80, 112, 144, 192, 256,
    320, 416, 544, 704, 960, 1408, 2047,
];

#[derive(Default)]
pub(crate) struct Filter(Option<Box<State>>);

struct State {
    history: Vec<i64>,
    lags: [usize; MAX_TAPS],
    taps: usize,
    weights: [i64; MAX_TAPS],
    prior: [i64; MAX_TAPS],
    period: usize,
}

impl State {
    fn new(term: u8) -> Self {
        let mut state = Self {
            history: vec![0; HISTORY],
            lags: [0; MAX_TAPS],
            taps: 0,
            weights: [0; MAX_TAPS],
            prior: [0; MAX_TAPS],
            period: 0,
        };
        let fixed = match term {
            34 => &FIXED_NEAR[..],
            35 => &FIXED_WIDE[..],
            _ => &FIXED_NEAR[..SHORT],
        };
        state.lags[..fixed.len()].copy_from_slice(fixed);
        state.taps = fixed.len();
        state
    }

    fn past(&self, frame: usize, lag: usize) -> i64 {
        self.history[frame.wrapping_sub(lag) & (HISTORY - 1)]
    }

    fn refresh_pitch(&mut self, frame: usize) {
        const WINDOW: usize = 96;
        let max_lag = 384.min(frame.saturating_sub(WINDOW));
        if max_lag < 24 {
            return;
        }
        let peak = (1..=max_lag + WINDOW)
            .map(|lag| self.past(frame, lag).unsigned_abs())
            .max()
            .unwrap_or(0);
        let shift = peak.checked_ilog2().unwrap_or(0).saturating_sub(15);
        let mut recent = [0; WINDOW / 3];
        for (offset, sample) in (1..=WINDOW).step_by(3).zip(&mut recent) {
            *sample = self.past(frame, offset) >> shift;
        }
        let energy = recent.iter().map(|&sample| sample * sample).sum::<i64>();
        let mut best = (0, 0, 1);
        let mut consider = |lag| {
            let mut cross = 0;
            let mut delayed_energy = 1;
            for (offset, &sample) in (1..=WINDOW).step_by(3).zip(&recent) {
                let delayed = self.past(frame, lag + offset) >> shift;
                cross += sample * delayed;
                delayed_energy += delayed * delayed;
            }
            let squared = |value| i128::from(value) * i128::from(value);
            if squared(cross) * i128::from(best.2) > squared(best.1) * i128::from(delayed_energy) {
                best = (lag, cross, delayed_energy);
            }
            best.0
        };
        let coarse = (24..=max_lag)
            .step_by(2)
            .map(&mut consider)
            .last()
            .unwrap_or(0);
        if coarse > 0 {
            for lag in [coarse - 1, coarse + 1] {
                if (24..=max_lag).contains(&lag) {
                    consider(lag);
                }
            }
        }
        let (lag, cross, delayed_energy) = best;
        let period = if i128::from(cross) * i128::from(cross) * 16
            > i128::from(energy) * i128::from(delayed_energy)
        {
            lag
        } else {
            0
        };
        if period == self.period {
            return;
        }
        self.period = period;
        self.weights[SHORT..].fill(0);
        self.taps = SHORT;
        if period != 0 {
            for harmonic in 1..=4 {
                let center = harmonic * period;
                let range = self.taps..self.taps + 3;
                self.lags[range].copy_from_slice(&[center - 1, center, center + 1]);
                self.taps += 3;
            }
            self.weights[SHORT + 1] = ((cross * 4096) / delayed_energy).clamp(-2048, 2048);
        }
    }
}

impl Filter {
    pub(crate) fn predict(&mut self, term: u8, frame: usize) -> i64 {
        let state = self.0.get_or_insert_with(|| Box::new(State::new(term)));
        let refresh = if term == 37 { 128 } else { 256 };
        if term >= 36 && frame.is_multiple_of(refresh) {
            state.refresh_pitch(frame);
        }
        let mut prediction = 0;
        for index in 0..state.taps {
            let value = state.past(frame, state.lags[index]);
            state.prior[index] = value;
            prediction += value * state.weights[index];
        }
        (prediction + 2048) >> 12
    }

    pub(crate) fn update(&mut self, term: u8, frame: usize, value: i64, error: i64) {
        let state = self.0.as_mut().expect("predict precedes update");
        let active = &state.prior[..state.taps];
        let peak = active
            .iter()
            .map(|sample| sample.unsigned_abs())
            .max()
            .unwrap_or(0)
            .max(error.unsigned_abs());
        let shift = peak.checked_ilog2().unwrap_or(0).saturating_sub(15);
        let energy = active
            .iter()
            .map(|sample| (sample >> shift).pow(2))
            .sum::<i64>()
            + 32;
        let gain = ((error >> shift) << 24) / energy;
        let rounding_shift = if matches!(term, 34 | 37) { 15 } else { 16 };
        for (weight, sample) in state.weights.iter_mut().zip(active) {
            let scaled = gain * (sample >> shift);
            let delta =
                scaled.signum() * ((scaled.abs() + (1 << (rounding_shift - 1))) >> rounding_shift);
            *weight = (*weight + delta).clamp(-4096, 4096);
        }
        state.history[frame & (HISTORY - 1)] = value;
    }
}

#[cfg(test)]
mod tests {
    use super::Filter;

    #[test]
    fn causal_pitch_tracks_periodic_input_and_reconstructs() {
        let mut random = 12345u32;
        let cycle: Vec<i64> = (0..129)
            .map(|_| {
                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                i64::from((random >> 22) as i16) - 512
            })
            .collect();
        let mut encoder = Filter::default();
        let mut decoder = Filter::default();
        let (mut energy, mut residual_energy) = (0, 0);
        for (frame, &sample) in cycle.iter().cycle().take(4096).enumerate() {
            let residual = sample - encoder.predict(37, frame);
            encoder.update(37, frame, sample, residual);
            let restored = residual + decoder.predict(37, frame);
            assert_eq!(restored, sample);
            decoder.update(37, frame, restored, residual);
            if frame >= 2048 {
                energy += sample * sample;
                residual_energy += residual * residual;
            }
        }
        assert!(residual_energy < energy / 2);
    }
}
