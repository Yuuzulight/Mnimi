//! Reversible cascades of sign-adaptive, single-weight decorrelation stages.
use crate::sparse;

const MAX_STAGES: usize = 8;
const WEIGHT_SCALE: i64 = 1024;
const WEIGHT_UNIT: i64 = 16;
pub(crate) const BASE_PRESETS: usize = 7;
pub(crate) const LEGACY_PRESETS: usize = 56;
pub(crate) const DENSE_PRESETS: usize = 60;
type Weights = [i8; MAX_STAGES];

pub(crate) struct Preset {
    terms: &'static [u8],
    step: i64,
}

pub(crate) const PRESETS: [Preset; 66] = [
    Preset {
        terms: &[1],
        step: 4,
    },
    Preset {
        terms: &[17],
        step: 4,
    },
    Preset {
        terms: &[17, 2, 3],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 1, 2],
        step: 5,
    },
    Preset {
        terms: &[17, 18, 2, 3, 5, 8],
        step: 2,
    },
    Preset {
        terms: &[17, 18, 2, 3, 5, 8],
        step: 6,
    },
    Preset {
        terms: &[18, 17, 1, 2, 3, 4, 6, 8],
        step: 3,
    },
    Preset {
        terms: &[17, 17],
        step: 2,
    },
    Preset {
        terms: &[18, 18, 2, 3],
        step: 2,
    },
    Preset {
        terms: &[18, 18, 2, 3, 5, 17, 4, 6],
        step: 2,
    },
    Preset {
        terms: &[18, 17, 2, 18, 3, 7, 5, 4],
        step: 1,
    },
    Preset {
        terms: &[18, 18, 2, 3, 4, 5, 6, 7],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 2, 3, 4, 5, 6, 7],
        step: 8,
    },
    Preset {
        terms: &[1, 18, 3, 6, 2, 7],
        step: 2,
    },
    Preset {
        terms: &[1, 18, 3, 6, 2, 7],
        step: 7,
    },
    Preset {
        terms: &[1, 1, 1, 1, 2, 3, 4, 5],
        step: 3,
    },
    Preset {
        terms: &[18, 17, 1, 2],
        step: 12,
    },
    Preset {
        terms: &[17, 3, 18, 7, 2, 6, 1, 4],
        step: 1,
    },
    Preset {
        terms: &[2, 4, 1, 3],
        step: 5,
    },
    Preset {
        terms: &[17, 18],
        step: 16,
    },
    Preset {
        terms: &[17, 18, 2, 3, 5, 8],
        step: 16,
    },
    Preset {
        terms: &[1],
        step: 16,
    },
    Preset {
        terms: &[18, 18, 18, 2, 3, 4, 5, 7],
        step: 1,
    },
    Preset {
        terms: &[18, 18, 18, 2, 3, 4, 5, 7],
        step: 4,
    },
    Preset {
        terms: &[18, 18, 18, 2, 3, 4, 5, 7],
        step: 9,
    },
    Preset {
        terms: &[17, 17, 18, 1, 2, 3, 4, 6],
        step: 2,
    },
    Preset {
        terms: &[17, 17, 18, 1, 2, 3, 4, 6],
        step: 5,
    },
    Preset {
        terms: &[17, 17, 18, 1, 2, 3, 4, 6],
        step: 11,
    },
    Preset {
        terms: &[18, 17, 1, 2, 3, 4, 6, 8],
        step: 1,
    },
    Preset {
        terms: &[18, 17, 1, 2, 3, 4, 6, 8],
        step: 6,
    },
    Preset {
        terms: &[18, 17, 1, 2, 3, 4, 6, 8],
        step: 12,
    },
    Preset {
        terms: &[18, 18, 2, 3, 5, 17, 4, 6],
        step: 5,
    },
    Preset {
        terms: &[18, 18, 2, 3, 5, 17, 4, 6],
        step: 11,
    },
    Preset {
        terms: &[1, 1, 1, 1, 2, 3, 4, 5],
        step: 1,
    },
    Preset {
        terms: &[1, 1, 1, 1, 2, 3, 4, 5],
        step: 6,
    },
    Preset {
        terms: &[1, 1, 1, 1, 2, 3, 4, 5],
        step: 12,
    },
    Preset {
        terms: &[18, 17, 2, 18, 3, 7, 5, 4],
        step: 4,
    },
    Preset {
        terms: &[18, 17, 2, 18, 3, 7, 5, 4],
        step: 9,
    },
    Preset {
        terms: &[18, 3, 2, 18, 5, 3, 8, 1],
        step: 2,
    },
    Preset {
        terms: &[18, 3, 2, 18, 5, 3, 8, 1],
        step: 7,
    },
    Preset {
        terms: &[18, 20],
        step: 3,
    },
    Preset {
        terms: &[18, 21],
        step: 3,
    },
    Preset {
        terms: &[18, 22],
        step: 3,
    },
    Preset {
        terms: &[18, 23],
        step: 3,
    },
    Preset {
        terms: &[18, 24],
        step: 3,
    },
    Preset {
        terms: &[18, 25],
        step: 3,
    },
    Preset {
        terms: &[17, 18, 21],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 25],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 26],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 27],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 28],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 29],
        step: 3,
    },
    Preset {
        terms: &[18, 25, 25],
        step: 3,
    },
    Preset {
        terms: &[18, 25, 26],
        step: 3,
    },
    Preset {
        terms: &[18, 25, 27],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 25, 26],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 30],
        step: 3,
    },
    Preset {
        terms: &[18, 25, 31],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 32],
        step: 3,
    },
    Preset {
        terms: &[18, 25, 33],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 34],
        step: 3,
    },
    Preset {
        terms: &[18, 25, 35],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 36],
        step: 3,
    },
    Preset {
        terms: &[18, 25, 36],
        step: 3,
    },
    Preset {
        terms: &[18, 18, 37],
        step: 3,
    },
    Preset {
        terms: &[18, 25, 37],
        step: 3,
    },
];

impl Preset {
    pub(crate) fn stages(&self) -> usize {
        self.terms.len()
    }
}

#[derive(Clone, Copy, Default)]
struct Stage {
    weight: i64,
    history: [i64; 8],
}

impl Stage {
    fn basis(&self, term: u8, frame: usize) -> i64 {
        let previous = self.history[(frame + 7) & 7];
        let older = self.history[(frame + 6) & 7];
        match term {
            17 => 2 * previous - older,
            18 => (3 * previous - older) >> 1,
            lag => self.history[(frame + 8 - usize::from(lag)) & 7],
        }
    }

    fn predict(&self, basis: i64) -> i64 {
        (self.weight * basis + WEIGHT_SCALE / 2) >> 10
    }

    fn update(&mut self, value: i64, basis: i64, residual: i64, step: i64, frame: usize) {
        self.weight = (self.weight + step * basis.signum() * residual.signum())
            .clamp(-WEIGHT_SCALE, WEIGHT_SCALE);
        self.history[frame & 7] = value;
    }
}

#[derive(Default)]
struct NormalizedLms {
    samples: Vec<i64>,
    coefficients: Vec<i64>,
}

impl NormalizedLms {
    fn configuration(term: u8) -> (usize, u32) {
        match term {
            26 => (64, 4),
            27 => (128, 4),
            28 => (64, 5),
            29 => (128, 5),
            30 => (256, 4),
            31 => (256, 5),
            32 => (512, 4),
            33 => (512, 5),
            _ => (8 << ((term - 20) % 3), if term < 23 { 1 } else { 4 }),
        }
    }

    fn predict(&mut self, term: u8, frame: usize) -> i64 {
        let (count, _) = Self::configuration(term);
        if self.coefficients.len() != count {
            self.samples.resize(2 * count, 0);
            self.coefficients.resize(count, 0);
        }
        let slot = frame.wrapping_neg() & (count - 1);
        let prior = &self.samples[slot + 1..slot + 1 + count];
        let product = self
            .coefficients
            .iter()
            .zip(prior)
            .map(|(weight, sample)| weight * sample)
            .sum::<i64>();
        (product + 2048) >> 12
    }

    fn update(&mut self, term: u8, frame: usize, value: i64, error: i64) {
        let (count, mu_shift) = Self::configuration(term);
        let slot = frame.wrapping_neg() & (count - 1);
        let prior = &self.samples[slot + 1..slot + 1 + count];
        let peak = prior
            .iter()
            .map(|sample| sample.unsigned_abs())
            .max()
            .unwrap_or(0)
            .max(error.unsigned_abs());
        let shift = peak.checked_ilog2().unwrap_or(0).saturating_sub(15);
        let energy = prior
            .iter()
            .map(|sample| {
                let sample = sample >> shift;
                sample * sample
            })
            .sum::<i64>()
            + 32;
        let gain = ((error >> shift) << 24) / energy;
        for (weight, sample) in self.coefficients.iter_mut().zip(prior) {
            let sample = sample >> shift;
            let n = gain * sample;
            let shift = 12 + mu_shift;
            let delta = n.signum() * ((n.abs() + (1 << (shift - 1))) >> shift);
            *weight = (*weight + delta).clamp(-4096, 4096);
        }
        self.samples[slot] = value;
        self.samples[slot + count] = value;
    }
}

#[derive(Default)]
pub(crate) struct Channel {
    stages: [Stage; MAX_STAGES],
    lms: [NormalizedLms; 2],
    sparse: sparse::Filter,
}

impl Channel {
    pub(crate) fn reset(&mut self, weights: Weights) {
        *self = Self::default();
        for (stage, weight) in self.stages.iter_mut().zip(weights) {
            stage.weight = i64::from(weight) * WEIGHT_UNIT;
        }
    }

    pub(crate) fn weights(&self) -> Weights {
        self.stages
            .map(|stage| (stage.weight + WEIGHT_UNIT / 2).div_euclid(WEIGHT_UNIT) as i8)
    }

    pub(crate) fn read_weights(&mut self, bytes: &[u8]) -> Option<()> {
        let mut weights = [0; MAX_STAGES];
        for (out, &byte) in weights.iter_mut().zip(bytes) {
            *out = byte as i8;
            if !(-64..=64).contains(out) {
                return None;
            }
        }
        self.reset(weights);
        Some(())
    }

    pub(crate) fn residual(&mut self, preset: &Preset, mut value: i64, frame: usize) -> i64 {
        let mut next_lms = 0;
        for (&term, stage) in preset.terms.iter().zip(&mut self.stages) {
            if term >= 34 {
                let residual = value - self.sparse.predict(term, frame);
                self.sparse.update(term, frame, value, residual);
                value = residual;
                continue;
            }
            if term >= 20 {
                let lms = &mut self.lms[next_lms];
                next_lms += 1;
                let residual = value - lms.predict(term, frame);
                lms.update(term, frame, value, residual);
                value = residual;
                continue;
            }
            let basis = stage.basis(term, frame);
            let residual = value - stage.predict(basis);
            stage.update(value, basis, residual, preset.step, frame);
            value = residual;
        }
        value
    }

    pub(crate) fn mapped_sample(
        &mut self,
        preset: &Preset,
        frame: usize,
        bound: i64,
        reconstruct: impl FnOnce(i64) -> Option<i64>,
    ) -> Option<i64> {
        let mut predicted = [0; MAX_STAGES];
        let mut basis = [0; MAX_STAGES];
        let mut lms_index = 0;
        let mut sum = 0i64;
        for (index, &term) in preset.terms.iter().enumerate() {
            predicted[index] = if term >= 34 {
                self.sparse.predict(term, frame)
            } else if term >= 20 {
                let value = self.lms[lms_index].predict(term, frame);
                lms_index += 1;
                value
            } else {
                basis[index] = self.stages[index].basis(term, frame);
                self.stages[index].predict(basis[index])
            };
            sum = sum.checked_add(predicted[index])?;
        }
        let sample = reconstruct(sum)?;
        if !(-bound..bound).contains(&sample) {
            return None;
        }
        let mut value = sample;
        let mut lms_index = 0;
        let mut shift = 0;
        for (index, &term) in preset.terms.iter().enumerate() {
            let residual = value.checked_sub(predicted[index])?;
            shift += match term {
                0..20 => 2,
                20..30 => 8,
                30..34 => 10,
                _ => 6,
            };
            if !(-(bound << shift)..(bound << shift)).contains(&residual) {
                return None;
            }
            if term >= 34 {
                self.sparse.update(term, frame, value, residual);
            } else if term >= 20 {
                self.lms[lms_index].update(term, frame, value, residual);
                lms_index += 1;
            } else {
                self.stages[index].update(value, basis[index], residual, preset.step, frame);
            }
            value = residual;
        }
        Some(sample)
    }

    pub(crate) fn sample(
        &mut self,
        preset: &Preset,
        mut residual: i64,
        frame: usize,
        bound: i64,
    ) -> Option<i64> {
        let mut next_lms = preset
            .terms
            .iter()
            .filter(|&&term| (20..34).contains(&term))
            .count();
        let growth = |term| {
            if term < 20 {
                2
            } else if term < 30 {
                8
            } else if term < 34 {
                10
            } else {
                6
            }
        };
        let mut shift: usize = preset.terms.iter().map(|&term| growth(term)).sum();
        for (&term, stage) in preset.terms.iter().zip(&mut self.stages).rev() {
            shift -= growth(term);
            let limit = bound << shift;
            if term >= 34 {
                let value = residual + self.sparse.predict(term, frame);
                if !(-limit..limit).contains(&value) {
                    return None;
                }
                self.sparse.update(term, frame, value, residual);
                residual = value;
                continue;
            }
            if term >= 20 {
                next_lms -= 1;
                let lms = &mut self.lms[next_lms];
                let value = residual + lms.predict(term, frame);
                if !(-limit..limit).contains(&value) {
                    return None;
                }
                lms.update(term, frame, value, residual);
                residual = value;
                continue;
            }
            let basis = stage.basis(term, frame);
            let value = residual + stage.predict(basis);
            if !(-limit..limit).contains(&value) {
                return None;
            }
            stage.update(value, basis, residual, preset.step, frame);
            residual = value;
        }
        Some(residual)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_prediction_uses_the_existing_adaptive_state_updates() {
        for preset in &PRESETS {
            let (mut encoder, mut decoder) = (Channel::default(), Channel::default());
            for frame in 0..513 {
                let sample = ((frame * 1381) as i16 / 7) as i64;
                let residual = encoder.residual(preset, sample, frame);
                assert_eq!(
                    decoder.mapped_sample(preset, frame, 1 << 15, |estimate| {
                        Some(estimate + residual)
                    }),
                    Some(sample)
                );
            }
        }
    }

    #[test]
    fn every_preset_inverts_at_signed_32_bit_extremes() {
        let original = [i64::from(i32::MIN), i64::from(i32::MAX), 0, 1, -1];
        for preset in &PRESETS {
            let mut encoder = Channel::default();
            let mut decoder = Channel::default();
            let weights = [56, -64, 32, -48, 64, 12, -16, 24];
            encoder.reset(weights);
            decoder.reset(weights);
            for (frame, value) in original.into_iter().cycle().take(1024).enumerate() {
                let residual = encoder.residual(preset, value, frame);
                assert_eq!(
                    decoder.sample(preset, residual, frame, 1 << 31),
                    Some(value)
                );
            }
        }
    }
}
