//! Optional single-tap prediction of earlier short-term LPC residuals.

const MAX_LAG: usize = 2048;
const MAX_GAIN: u16 = 256;
const SCAN_STEP: usize = 8;
const SECTION_COUNTS: [usize; 2] = [1, 4];

#[derive(Clone, Copy, Default)]
struct Tap {
    lag: usize,
    gain: u16,
}

#[derive(Clone, Copy)]
pub(crate) struct Plan {
    count: usize,
    taps: [Tap; 4],
}

impl Plan {
    pub(crate) fn size(self) -> usize {
        1 + 4 * self.count
    }

    pub(crate) fn write(self, output: &mut Vec<u8>) {
        output.push(self.count as u8);
        for tap in &self.taps[..self.count] {
            output.extend_from_slice(&(tap.lag as u16).to_le_bytes());
            output.extend_from_slice(&tap.gain.to_le_bytes());
        }
    }

    pub(crate) fn read(input: &[u8], frames: usize) -> Option<Self> {
        let count = usize::from(*input.first()?);
        if !SECTION_COUNTS.contains(&count) || frames < count {
            return None;
        }
        let mut plan = Self {
            count,
            taps: [Tap::default(); 4],
        };
        let (encoded, _) = input.get(1..plan.size())?.as_chunks::<4>();
        for (section, (tap, &[a, b, c, d])) in
            plan.taps[..count].iter_mut().zip(encoded).enumerate()
        {
            let lag = usize::from(u16::from_le_bytes([a, b]));
            let gain = u16::from_le_bytes([c, d]);
            if (lag != 0
                && (!(8..=MAX_LAG).contains(&lag) || lag >= (section + 1) * frames / count))
                || gain > MAX_GAIN
                || ((lag == 0) != (gain == 0))
            {
                return None;
            }
            *tap = Tap { lag, gain };
        }
        plan.has_prediction().then_some(plan)
    }

    fn has_prediction(self) -> bool {
        self.taps[..self.count].iter().any(|tap| tap.gain > 0)
    }

    pub(crate) fn predict(
        self,
        history: &[i64],
        index: usize,
        channels: usize,
        frames: usize,
    ) -> i64 {
        let section = ((index / channels + 1) * self.count - 1) / frames;
        let tap = self.taps[section];
        let distance = tap.lag * channels;
        if tap.gain == 0 || index < distance {
            0
        } else {
            (history[index - distance] * i64::from(tap.gain)) >> 8
        }
    }
}

pub(crate) fn candidates(history: &[i64], channels: usize, rate: u32) -> [Option<Plan>; 2] {
    let frames = history.len() / channels;
    let min_lag = (rate as usize / 500).max(8);
    let max_lag = (rate as usize / 45).min(MAX_LAG).min(frames / 2);
    SECTION_COUNTS.map(|count| {
        if min_lag > max_lag || frames / count < 128 {
            return None;
        }
        let mut plan = Plan {
            count,
            taps: [Tap::default(); 4],
        };
        for (section, tap) in plan.taps[..count].iter_mut().enumerate() {
            let start = (section * frames / count).max(max_lag);
            let end = (section + 1) * frames / count;
            if start + 64 <= end {
                *tap = fit(history, channels, start..end, min_lag, max_lag);
            }
        }
        plan.has_prediction().then_some(plan)
    })
}

fn fit(
    history: &[i64],
    channels: usize,
    frames: std::ops::Range<usize>,
    min: usize,
    max: usize,
) -> Tap {
    let energy: f64 = frames
        .clone()
        .step_by(SCAN_STEP)
        .map(|frame| {
            history[frame * channels..(frame + 1) * channels]
                .iter()
                .map(|&sample| {
                    let value = sample as f64;
                    value * value
                })
                .sum::<f64>()
        })
        .sum();
    let mut best = Tap::default();
    // A correlation below 0.2 is unlikely to recover the per-section side information.
    let mut best_score = 0.04;
    let mut consider = |lag: usize| {
        let mut cross = 0.0;
        let mut delayed_energy = 0.0;
        for frame in frames.clone().step_by(SCAN_STEP) {
            for channel in 0..channels {
                let current = history[frame * channels + channel] as f64;
                let delayed = history[(frame - lag) * channels + channel] as f64;
                cross += current * delayed;
                delayed_energy += delayed * delayed;
            }
        }
        if cross > 0.0 && delayed_energy > 0.0 {
            let score = cross * cross / (energy * delayed_energy);
            if score > best_score {
                let gain = (cross / delayed_energy * f64::from(MAX_GAIN)).round() as u16;
                if gain > 0 {
                    best_score = score;
                    best = Tap {
                        lag,
                        gain: gain.min(MAX_GAIN),
                    };
                }
            }
        }
        best.lag
    };
    let coarse = (min..=max)
        .step_by(2)
        .map(&mut consider)
        .last()
        .unwrap_or(0);
    if coarse > 0 {
        for lag in [coarse - 1, coarse + 1] {
            if (min..=max).contains(&lag) {
                consider(lag);
            }
        }
    }
    best
}
