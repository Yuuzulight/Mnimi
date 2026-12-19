//! Sparse long-lag prediction on the reconstructed first-stage errors.

const MIN_LAG: usize = 24;
const MAX_LAG: usize = 1536;
const MAX_TAPS: usize = 4;
const SCALE: i64 = 4096;
const HISTORY: usize = 2048;

#[derive(Clone, Copy, Default)]
pub(crate) struct Model {
    taps: [(usize, i16); MAX_TAPS],
    count: usize,
}

impl Model {
    pub(crate) fn fit(errors: &[i32]) -> [Self; 3] {
        let mut models = [Self::default(); 3];
        let longest = MAX_LAG.min(errors.len() / 4);
        if longest < MIN_LAG {
            return models;
        }
        // Use the same sample positions for each lag and allow either correlation sign.
        let mut scores: Vec<_> = (MIN_LAG..=longest)
            .map(|lag| {
                let (dot, energy) = errors[longest..].iter().step_by(16).enumerate().fold(
                    (0i64, 0i64),
                    |(dot, energy), (i, &current)| {
                        let past = i64::from(errors[longest + i * 16 - lag]);
                        (dot + i64::from(current) * past, energy + past * past)
                    },
                );
                (i128::from(dot).pow(2) / i128::from(energy.max(1)), lag)
            })
            .collect();
        scores.sort_unstable_by_key(|&(score, lag)| (std::cmp::Reverse(score), lag));
        let mut model = Self::default();
        for (score, lag) in scores {
            if score == 0 || model.count == MAX_TAPS {
                break;
            }
            if model.taps[..model.count]
                .iter()
                .all(|&(prior, _)| prior.abs_diff(lag) > 2)
            {
                model.taps[model.count] = (lag, 0);
                model.count += 1;
            }
        }
        for (output, count) in models[1..].iter_mut().zip([2, MAX_TAPS]) {
            *output = model;
            output.count = output.count.min(count);
            output.refit(errors);
        }
        models
    }

    fn refit(&mut self, errors: &[i32]) {
        let taps = &mut self.taps[..self.count];
        let start = taps.iter().map(|&(lag, _)| lag).max().unwrap_or(0);
        let mut targets: Vec<_> = errors[start..]
            .iter()
            .step_by(4)
            .map(|&error| i64::from(error) * SCALE)
            .collect();
        for _ in 0..4 {
            for (lag, weight) in &mut *taps {
                let history = errors[start - *lag..].iter().step_by(4);
                let (dot, energy) = history.clone().zip(&targets).fold(
                    (0i64, 0i64),
                    |(dot, energy), (&past, &target)| {
                        let past = i64::from(past);
                        (
                            dot + past * (target + past * i64::from(*weight)),
                            energy + past * past,
                        )
                    },
                );
                let new = (dot / (energy + (energy >> 8) + 1)).clamp(-SCALE, SCALE) as i16;
                let change = i64::from(new) - i64::from(*weight);
                for (&past, target) in history.zip(&mut targets) {
                    *target -= i64::from(past) * change;
                }
                *weight = new;
            }
        }
        self.taps[..self.count].sort_unstable_by_key(|&(lag, _)| lag);
    }

    pub(crate) fn write(self, output: &mut Vec<u8>) {
        output.push(self.count as u8);
        for &(lag, weight) in &self.taps[..self.count] {
            output.extend_from_slice(&(lag as u16).to_le_bytes());
            output.extend_from_slice(&weight.to_le_bytes());
        }
    }

    pub(crate) fn read(input: &mut &[u8], frames: usize) -> Option<Self> {
        let (&count, rest) = input.split_first()?;
        *input = rest;
        let mut model = Self {
            count: usize::from(count),
            ..Self::default()
        };
        let mut previous = 0;
        for tap in model.taps.get_mut(..model.count)? {
            let (&[a, b, c, d], rest) = input.split_first_chunk::<4>()?;
            *input = rest;
            let lag = usize::from(u16::from_le_bytes([a, b]));
            let weight = i16::from_le_bytes([c, d]);
            if !(MIN_LAG..=MAX_LAG).contains(&lag)
                || lag >= frames
                || lag <= previous
                || i64::from(weight).abs() > SCALE
            {
                return None;
            }
            previous = lag;
            *tap = (lag, weight);
        }
        Some(model)
    }
}

pub(crate) struct Predictor {
    model: Model,
    errors: [i32; HISTORY],
    bias: [i32; 3],
    previous: i16,
}

impl Predictor {
    pub(crate) fn new(model: Model) -> Self {
        Self {
            model,
            errors: [0; HISTORY],
            bias: [0; 3],
            previous: 0,
        }
    }

    fn context(&self, base: i16) -> usize {
        ((i32::from(base) - i32::from(self.previous)).signum() + 1) as usize
    }

    pub(crate) fn correction(&self, index: usize, base: i16) -> (i32, i32) {
        let dot: i64 = self.model.taps[..self.model.count]
            .iter()
            .filter(|&&(lag, _)| lag <= index)
            .map(|&(lag, weight)| {
                i64::from(weight) * i64::from(self.errors[(index - lag) % HISTORY])
            })
            .sum();
        let periodic = (dot + SCALE / 2).div_euclid(SCALE) as i32;
        (periodic, self.bias[self.context(base)] / 64)
    }

    pub(crate) fn observe(&mut self, index: usize, base: i16, periodic: i32, sample: i16) {
        let error = i32::from(sample) - i32::from(base);
        self.errors[index % HISTORY] = error;
        let context = self.context(base);
        let bias = &mut self.bias[context];
        *bias += ((error - periodic).clamp(-4096, 4096) * 64 - *bias) / 32;
        self.previous = sample;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_lag_model_learns_a_repeating_error_and_validates_its_header() {
        let mut state = 13u32;
        let period: Vec<_> = (0..193)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 20) as i32 - 2048
            })
            .collect();
        let samples: Vec<_> = period.into_iter().cycle().take(5_000).collect();
        let [_, model, _] = Model::fit(&samples);
        assert!(
            model.taps[..model.count]
                .iter()
                .any(|&(lag, _)| lag.is_multiple_of(193))
        );
        let mut packed = Vec::new();
        model.write(&mut packed);
        let mut predictor =
            Predictor::new(Model::read(&mut packed.as_slice(), samples.len()).unwrap());
        let mut energy = 0;
        let mut corrected_energy = 0;
        for (index, sample) in samples.into_iter().enumerate() {
            let (periodic, bias) = predictor.correction(index, 0);
            if index >= HISTORY {
                energy += i64::from(sample).pow(2);
                corrected_energy += i64::from(sample - periodic - bias).pow(2);
            }
            predictor.observe(index, 0, periodic, sample as i16);
        }
        assert!(corrected_energy * 50 < energy);
        packed[1..3].copy_from_slice(&1u16.to_le_bytes());
        assert!(Model::read(&mut packed.as_slice(), 5_000).is_none());
    }
}
