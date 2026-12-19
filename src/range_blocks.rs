//! Bounded record-boundary search over actual serialized range payloads.

use crate::{ADAPTIVE_RANGE, BLOCK_LIMIT, rice, write_record};
use std::io::{self, Write};

const GRID_FRAMES: usize = 4096;
const RECORD_HEADER: usize = 9;

struct Original {
    end: usize,
    kind: u8,
    payload: Vec<u8>,
}

struct Edge {
    kind: u8,
    payload: Vec<u8>,
}

struct Path {
    cost: usize,
    previous: usize,
    record: Edge,
}

pub(crate) struct Search {
    originals: Vec<Original>,
    pcm: Vec<u8>,
    format: [u8; 2],
    encoder: rice::Encoder,
    scratch: Vec<u8>,
    record_limit: usize,
    window_records: usize,
}

impl Search {
    pub(crate) fn new(record_limit: usize, window_records: usize) -> Self {
        Self {
            originals: Vec::new(),
            pcm: Vec::new(),
            format: [0; 2],
            encoder: rice::Encoder::default(),
            scratch: Vec::new(),
            record_limit,
            window_records,
        }
    }

    pub(crate) fn add(
        &mut self,
        writer: &mut dyn Write,
        kind: u8,
        payload: &[u8],
        pcm: &[u8],
    ) -> io::Result<()> {
        let format = [payload[0], payload[1]];
        if self.format != format {
            self.flush(writer)?;
            self.format = format;
        }
        self.pcm.extend_from_slice(pcm);
        self.originals.push(Original {
            end: self.pcm.len(),
            kind,
            payload: payload.to_vec(),
        });
        if self.originals.len() == self.window_records {
            self.flush(writer)?;
        }
        Ok(())
    }

    pub(crate) fn flush(&mut self, writer: &mut dyn Write) -> io::Result<()> {
        if self.originals.is_empty() {
            return Ok(());
        }
        let stride = self.format.map(usize::from).into_iter().product::<usize>();
        let step = GRID_FRAMES * stride;
        let spans = match self.record_limit / BLOCK_LIMIT {
            1 => &[1, 2, 3, 4, 6, 8][..],
            2 => &[1, 2, 3, 4, 6, 8, 12, 16][..],
            _ => &[1, 2, 3, 4, 6, 8, 12, 16, 24, 32][..],
        };
        let end = self.pcm.len();
        let mut positions: Vec<_> = (0..end).step_by(step).collect();
        positions.extend(self.originals.iter().map(|record| record.end));
        positions.sort_unstable();
        positions.dedup();

        let mut paths: Vec<Option<Path>> = (0..positions.len()).map(|_| None).collect();
        for (to, &stop) in positions.iter().enumerate().skip(1) {
            let mut best_cost = usize::MAX;
            for (from, &start) in positions[..to].iter().enumerate() {
                let previous = if from == 0 {
                    0
                } else if let Some(path) = &paths[from] {
                    path.cost
                } else {
                    continue;
                };
                let length = stop - start;
                if length > self.record_limit || previous.saturating_add(RECORD_HEADER) >= best_cost
                {
                    continue;
                }
                let original = self
                    .originals
                    .iter()
                    .scan(0, |begin, record| {
                        let interval = (*begin, record.end);
                        *begin = record.end;
                        Some((interval, record))
                    })
                    .find(|&(interval, _)| interval == (start, stop));
                // Always admit the original path and the complete window when it fits.
                let grid_edge = spans.iter().any(|span| length == span * step);
                let terminal_edge = stop == end && length <= 2 * step;
                if original.is_none()
                    && !(grid_edge || terminal_edge || (start == 0 && stop == end))
                {
                    continue;
                }
                let edge = if let Some((_, record)) = original {
                    Edge {
                        kind: record.kind,
                        payload: record.payload.clone(),
                    }
                } else {
                    let middle = start + length / 2;
                    let source = self
                        .originals
                        .iter()
                        .find(|record| record.end > middle)
                        .unwrap();
                    let predictor = if source.kind == ADAPTIVE_RANGE {
                        source.payload[2]
                    } else {
                        45
                    };
                    let limit = length.min(best_cost - previous - RECORD_HEADER);
                    if !self.encoder.encode_range_edge(
                        &self.pcm[start..stop],
                        self.format,
                        predictor,
                        source.payload[3],
                        limit,
                        &mut self.scratch,
                    ) {
                        continue;
                    }
                    Edge {
                        kind: ADAPTIVE_RANGE,
                        payload: std::mem::take(&mut self.scratch),
                    }
                };
                let cost = previous + RECORD_HEADER + edge.payload.len();
                if cost < best_cost {
                    best_cost = cost;
                    paths[to] = Some(Path {
                        cost,
                        previous: from,
                        record: edge,
                    });
                }
            }
        }

        let mut order = Vec::new();
        let mut to = positions.len() - 1;
        while to != 0 {
            let path = paths[to]
                .as_ref()
                .expect("original records form a complete path");
            order.push(to);
            to = path.previous;
        }
        for to in order.into_iter().rev() {
            let path = paths[to].as_ref().unwrap();
            write_record(
                writer,
                path.record.kind,
                positions[to] - positions[path.previous],
                &path.record.payload,
            )?;
        }
        self.pcm.clear();
        self.originals.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{END, MAGIC_V13, RAW, decode, reblock_range};
    use sha2::{Digest, Sha256};

    #[test]
    fn joins_range_records_and_preserves_raw_neighbors() {
        let pcm = vec![0; 2 * GRID_FRAMES];
        let mut expected = vec![1, 7, 23];
        expected.extend_from_slice(&pcm);
        expected.extend_from_slice(&pcm);
        expected.push(42);
        let mut source = MAGIC_V13.to_vec();
        source.extend_from_slice(&(expected.len() as u64).to_le_bytes());
        write_record(&mut source, RAW, 3, &expected[..3]).unwrap();
        let mut payload = Vec::new();
        assert!(rice::Encoder::default().encode_range_edge(
            &pcm,
            [1, 2],
            45,
            6,
            pcm.len(),
            &mut payload
        ));
        for _ in 0..2 {
            write_record(&mut source, ADAPTIVE_RANGE, pcm.len(), &payload).unwrap();
        }
        write_record(&mut source, RAW, 1, &[42]).unwrap();
        source.push(END);
        source.extend_from_slice(&Sha256::digest(&expected));

        let mut rebound = Vec::new();
        reblock_range(&mut source.as_slice(), &mut rebound).unwrap();
        assert!(rebound.len() < source.len());
        let mut restored = Vec::new();
        let info = decode(&mut rebound.as_slice(), &mut restored).unwrap();
        assert_eq!(info.raw_blocks, 2);
        assert_eq!(info.range_blocks, 1);
        assert_eq!(restored, expected);
    }

    #[test]
    fn only_wide_range_records_may_cross_the_original_limit() {
        check_wider_record(2, 40_960, 14, |input, output| {
            crate::reblock_range_wide(input, output)
        });
    }

    #[test]
    fn four_record_search_can_merge_past_128_kib() {
        check_wider_record(4, 32_770, 15, |input, output| {
            crate::reblock_range_four(input, output)
        });
    }

    fn check_wider_record(
        records: usize,
        bytes: usize,
        version: u8,
        recode: impl FnOnce(&mut &[u8], &mut Vec<u8>) -> io::Result<crate::ArchiveInfo>,
    ) {
        let pcm = vec![0; bytes];
        let mut source = MAGIC_V13.to_vec();
        source.extend_from_slice(&((pcm.len() * records) as u64).to_le_bytes());
        let mut payload = Vec::new();
        assert!(rice::Encoder::default().encode_range_edge(
            &pcm,
            [1, 2],
            45,
            6,
            pcm.len(),
            &mut payload
        ));
        for _ in 0..records {
            write_record(&mut source, ADAPTIVE_RANGE, pcm.len(), &payload).unwrap();
        }
        source.push(END);
        let original = pcm.repeat(records);
        source.extend_from_slice(&Sha256::digest(&original));

        let mut rebound = Vec::new();
        recode(&mut source.as_slice(), &mut rebound).unwrap();
        assert_eq!(rebound[6], version);
        let mut restored = Vec::new();
        assert_eq!(
            decode(&mut rebound.as_slice(), &mut restored)
                .unwrap()
                .range_blocks,
            1
        );
        assert_eq!(restored, original);
        rebound[6] = version - 1;
        assert!(decode(&mut rebound.as_slice(), &mut io::sink()).is_err());
    }
}
