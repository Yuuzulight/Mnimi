//! Choose a bounded path of PCM records using actual context-mixed payloads.

use std::io::{self, Write};

use crate::{
    ADAPTIVE_RANGE, BLOCK_LIMIT, REGRESSION_RANGE, ROLLING_RANGE, regression, rice, rolling,
    write_record,
};

const RECORD_LIMIT: usize = 4 * BLOCK_LIMIT;
const WINDOW_LIMIT: usize = 2 * RECORD_LIMIT;
const WINDOW_RECORDS: usize = 3;
const HEADER: usize = 9;
const MIN_FRAMES: usize = 512;
const SHIFT_FRAMES: usize = 2048;

struct Record {
    kind: u8,
    payload: Vec<u8>,
}

struct Path {
    previous: usize,
    record: Record,
}

pub(crate) struct Search {
    move_cuts: bool,
    channels: u8,
    pcm: Vec<u8>,
    originals: Vec<Record>,
    cuts: Vec<usize>,
    encoder: rice::Encoder,
}

impl Search {
    pub(crate) fn new(move_cuts: bool) -> Self {
        Self {
            move_cuts,
            channels: 0,
            pcm: Vec::new(),
            originals: Vec::new(),
            cuts: vec![0],
            encoder: rice::Encoder::default(),
        }
    }

    pub(crate) fn add(
        &mut self,
        writer: &mut dyn Write,
        kind: u8,
        payload: &[u8],
        pcm: &[u8],
        channels: u8,
    ) -> io::Result<()> {
        if self.channels != channels
            || self.pcm.len() + pcm.len() > WINDOW_LIMIT
            || self.originals.len() == WINDOW_RECORDS
        {
            self.flush(writer)?;
        }
        self.channels = channels;
        self.pcm.extend_from_slice(pcm);
        self.cuts.push(self.pcm.len());
        self.originals.push(Record {
            kind,
            payload: payload.to_vec(),
        });
        Ok(())
    }

    pub(crate) fn flush(&mut self, writer: &mut dyn Write) -> io::Result<()> {
        if self.originals.is_empty() {
            return Ok(());
        }
        let stride = usize::from(self.channels) * 2;
        let mut cuts = self.cuts.clone();
        if self.move_cuts {
            for &[start, end] in self.cuts.array_windows() {
                if end - start >= 2 * MIN_FRAMES * stride {
                    cuts.push(start + ((end - start) / stride / 2) * stride);
                }
            }
            for &[start, middle, end] in self.cuts.array_windows() {
                let gap = SHIFT_FRAMES * stride;
                let margin = MIN_FRAMES * stride;
                if middle - start >= gap + margin {
                    cuts.push(middle - gap);
                }
                if end - middle >= gap + margin {
                    cuts.push(middle + gap);
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
        }
        let original_indices: Vec<_> = cuts
            .iter()
            .map(|cut| self.cuts.binary_search(cut).ok())
            .collect();
        let mut costs = vec![usize::MAX; cuts.len()];
        let mut paths: Vec<Option<Path>> = (0..cuts.len()).map(|_| None).collect();
        costs[0] = 0;
        for (to, &end) in cuts.iter().enumerate().skip(1) {
            for (from, &start) in cuts[..to].iter().enumerate() {
                let prefix = costs[from];
                if prefix == usize::MAX {
                    continue;
                }
                let source = match (original_indices[from], original_indices[to]) {
                    (Some(left), Some(right)) if left + 1 == right => Some(&self.originals[left]),
                    _ => None,
                };
                if let Some(old) = source {
                    let bytes = prefix + HEADER + old.payload.len();
                    if bytes < costs[to] {
                        costs[to] = bytes;
                        paths[to] = Some(Path {
                            previous: from,
                            record: Record {
                                kind: old.kind,
                                payload: old.payload.clone(),
                            },
                        });
                    }
                }
                let length = end - start;
                if (!self.move_cuts && source.is_none())
                    || (original_indices[from].is_none() && original_indices[to].is_none())
                    || !(MIN_FRAMES * stride..=RECORD_LIMIT).contains(&length)
                {
                    continue;
                }
                let budget = length.min(costs[to].saturating_sub(prefix + HEADER));
                if let Some(record) = encode_edge(
                    &mut self.encoder,
                    &self.pcm[start..end],
                    self.channels,
                    budget,
                ) {
                    let bytes = prefix + HEADER + record.payload.len();
                    costs[to] = bytes;
                    paths[to] = Some(Path {
                        previous: from,
                        record,
                    });
                }
            }
        }
        let mut order = Vec::new();
        let mut stop = cuts.len() - 1;
        while stop != 0 {
            let path = paths[stop]
                .as_ref()
                .expect("original records form a complete path");
            order.push(stop);
            stop = path.previous;
        }
        for stop in order.into_iter().rev() {
            let path = paths[stop].as_ref().unwrap();
            write_record(
                writer,
                path.record.kind,
                cuts[stop] - cuts[path.previous],
                &path.record.payload,
            )?;
        }
        self.pcm.clear();
        self.originals.clear();
        self.cuts.truncate(1);
        Ok(())
    }
}

fn encode_edge(
    encoder: &mut rice::Encoder,
    pcm: &[u8],
    channels: u8,
    mut limit: usize,
) -> Option<Record> {
    // Every candidate uses the usual range-record overhead and at least one mixer stream.
    if limit <= 17 {
        return None;
    }
    let mut payload = Vec::new();
    let mut kind = ADAPTIVE_RANGE;
    if encoder.encode_mixed_edge(pcm, [channels, 2], limit, &mut payload) {
        limit = payload.len();
    }
    if let Some(candidate) = regression::mixed_edge(pcm, usize::from(channels), limit) {
        kind = REGRESSION_RANGE;
        limit = candidate.len();
        payload = candidate;
    }
    if let Some(candidate) = rolling::mixed_edge(pcm, usize::from(channels), limit) {
        kind = ROLLING_RANGE;
        payload = candidate;
    }
    (!payload.is_empty()).then_some(Record { kind, payload })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{END, MAGIC_V23, RAW, RangeExperiment, decode, refine_range};
    use sha2::{Digest, Sha256};

    #[test]
    fn mixed_search_can_merge_records_and_keep_literal_data() {
        let pcm = vec![0; 4096];
        let mut original = vec![8, 9, 42];
        original.extend_from_slice(&pcm);
        original.extend_from_slice(&pcm);
        original.push(5);
        let mut source = MAGIC_V23.to_vec();
        source.extend_from_slice(&(original.len() as u64).to_le_bytes());
        write_record(&mut source, RAW, 3, &original[..3]).unwrap();
        let mut payload = Vec::new();
        assert!(rice::Encoder::default().encode_range_edge(
            &pcm,
            [1, 2],
            45,
            6,
            pcm.len(),
            &mut payload,
        ));
        for _ in 0..2 {
            write_record(&mut source, ADAPTIVE_RANGE, pcm.len(), &payload).unwrap();
        }
        write_record(&mut source, RAW, 1, &[5]).unwrap();
        source.push(END);
        source.extend_from_slice(&Sha256::digest(&original));

        for (experiment, records) in [
            (RangeExperiment::MixedSwitches, 2),
            (RangeExperiment::MixedBoundaries, 1),
        ] {
            let mut packed = Vec::new();
            refine_range(&mut source.as_slice(), &mut packed, experiment).unwrap();
            assert!(packed.len() < source.len());
            let mut restored = Vec::new();
            let info = decode(&mut packed.as_slice(), &mut restored).unwrap();
            assert_eq!(info.range_blocks, records);
            assert_eq!(info.raw_blocks, 2);
            assert_eq!(restored, original);
        }
    }
}
