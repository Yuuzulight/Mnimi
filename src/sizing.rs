//! Bounded searches over existing LPC record boundaries.

use crate::{BLOCK_LIMIT, BlockCoder, rice, wav::Pcm};
use std::io::{self, Write};

/// Encoder-only LPC block layout, independent of the record coding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LpcBlock {
    Fixed(usize),
    Midpoint,
    WideMidpoint(usize),
    WideGrid(usize),
    Dyadic(usize),
    Grid(usize),
    Dense(usize),
    Signal(u8),
}

impl LpcBlock {
    pub(crate) fn valid(self) -> bool {
        match self {
            Self::Fixed(frames) => (128..=32_768).contains(&frames),
            Self::Dyadic(frames) | Self::Grid(frames) | Self::Dense(frames) => {
                matches!(frames, 256 | 512 | 1024)
            }
            Self::Signal(count) => matches!(count, 2 | 4),
            Self::Midpoint => true,
            Self::WideMidpoint(frames) => matches!(frames, 8192 | 16_384 | 32_768),
            Self::WideGrid(step) => matches!(step, 4096 | 8192),
        }
    }
}

#[derive(Default)]
struct Choice {
    previous: usize,
    cost: usize,
    record: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct Search {
    points: Vec<usize>,
    path: Vec<usize>,
    choices: Vec<Choice>,
    candidate: Vec<u8>,
}

impl Search {
    pub(crate) fn write(
        &mut self,
        coder: &mut BlockCoder,
        output: &mut impl Write,
        block: &[u8],
        pcm: Pcm,
        layout: LpcBlock,
        coding: rice::Coding,
    ) -> io::Result<()> {
        let stride = pcm.frame_bytes();
        let frames = block.len() / stride;
        self.points.clear();
        self.points.push(0);
        match layout {
            LpcBlock::Midpoint | LpcBlock::WideMidpoint(_) if frames >= 256 => {
                self.points.push(frames / 2)
            }
            LpcBlock::Dyadic(minimum) if frames >= minimum * 2 => {
                let parts = 1usize << (frames / minimum).ilog2();
                self.points.extend((1..parts).map(|i| i * frames / parts));
            }
            LpcBlock::Grid(step) | LpcBlock::Dense(step) | LpcBlock::WideGrid(step) => {
                self.points.extend((step..frames).step_by(step));
            }
            LpcBlock::Signal(count) => signal_points(block, pcm, count, &mut self.points),
            _ => {}
        }
        self.points.push(frames);
        if self.points.len() == 2 {
            return coder.write_predicted(output, block, pcm, coding);
        }

        self.choices.resize_with(self.points.len(), Choice::default);
        self.choices[0].cost = 0;
        let last = self.points.len() - 1;
        for to in 1..=last {
            self.choices[to].cost = usize::MAX;
            for from in 0..to {
                let steps = to - from;
                let allowed = match layout {
                    LpcBlock::Dyadic(_) => steps.is_power_of_two() && from.is_multiple_of(steps),
                    LpcBlock::Grid(_) => steps.is_power_of_two() || (from == 0 && to == last),
                    _ => true,
                };
                if !allowed || self.choices[from].cost >= self.choices[to].cost {
                    continue;
                }
                let segment = &block[self.points[from] * stride..self.points[to] * stride];
                debug_assert!(segment.len() <= BLOCK_LIMIT);
                self.candidate.clear();
                coder.write_predicted(&mut self.candidate, segment, pcm, coding)?;
                let cost = self.choices[from].cost + self.candidate.len();
                if cost < self.choices[to].cost {
                    self.choices[to].previous = from;
                    self.choices[to].cost = cost;
                    std::mem::swap(&mut self.choices[to].record, &mut self.candidate);
                }
            }
        }

        self.path.clear();
        let mut to = last;
        while to != 0 {
            self.path.push(to);
            to = self.choices[to].previous;
        }
        for &index in self.path.iter().rev() {
            output.write_all(&self.choices[index].record)?;
        }
        Ok(())
    }
}

fn signal_points(block: &[u8], pcm: Pcm, count: u8, points: &mut Vec<usize>) {
    let width = usize::from(pcm.width);
    let channels = usize::from(pcm.channels);
    let frames = block.len() / pcm.frame_bytes();
    let window = if count == 2 { 256 } else { 128 };
    let mut previous = [0; 32];
    let mut activity = [0u64; 32];
    let complete_windows = frames / window;
    for (index, bytes) in block
        .chunks_exact(width)
        .take(complete_windows * window * channels)
        .enumerate()
    {
        let channel = index % channels;
        let sample = rice::read_sample(bytes);
        if index >= channels {
            activity[index / channels / window] += (sample - previous[channel]).unsigned_abs();
        }
        previous[channel] = sample;
    }
    let mut candidates = [(0u64, 0usize); 31];
    let used = complete_windows.saturating_sub(1);
    for (index, candidate) in candidates[..used].iter_mut().enumerate() {
        let left = activity[index];
        let right = activity[index + 1];
        let score = 65536 * left.abs_diff(right) / (left + right).max(1);
        *candidate = (score, (index + 1) * window);
    }
    candidates[..used]
        .sort_unstable_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
    for &(score, frame) in &candidates[..used] {
        if points.len() > usize::from(count) || score == 0 {
            break;
        }
        if points.iter().all(|point| point.abs_diff(frame) >= window) {
            points.push(frame);
        }
    }
    points.sort_unstable();
}
