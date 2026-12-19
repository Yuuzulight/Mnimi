//! Bytewise range coding with room for large cumulative totals.

const NORMALIZE: u64 = 1 << 56;
const TOP: u64 = 0xff << 56;

pub(crate) struct Encoder {
    output: Vec<u8>,
    low: u128,
    range: u64,
    cache: u8,
    pending: usize,
}

impl Encoder {
    pub(crate) fn new() -> Self {
        Self {
            output: Vec::new(),
            low: 0,
            range: u64::MAX,
            cache: 0,
            pending: 1,
        }
    }

    fn flush(&mut self) {
        let low = self.low as u64;
        let carry = (self.low >> 64) as u8;
        if low < TOP || carry != 0 {
            self.output.push(self.cache.wrapping_add(carry));
            self.output.extend(std::iter::repeat_n(
                255u8.wrapping_add(carry),
                self.pending - 1,
            ));
            self.cache = (low >> 56) as u8;
            self.pending = 0;
        }
        self.pending += 1;
        self.low = u128::from(low << 8);
    }

    pub(crate) fn put(&mut self, start: u32, end: u32, total: u32) {
        self.range /= u64::from(total);
        self.low += u128::from(self.range * u64::from(start));
        self.range *= u64::from(end - start);
        while self.range < NORMALIZE {
            self.range <<= 8;
            self.flush();
        }
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        for _ in 0..9 {
            self.flush();
        }
        self.output
    }
}

pub(crate) struct Decoder<'a> {
    input: &'a [u8],
    code: u64,
    range: u64,
}

impl<'a> Decoder<'a> {
    pub(crate) fn new(input: &'a [u8]) -> Option<Self> {
        let (&0, input) = input.split_first()? else {
            return None;
        };
        let (code, input) = input.split_first_chunk::<8>()?;
        Some(Self {
            input,
            code: u64::from_be_bytes(*code),
            range: u64::MAX,
        })
    }

    pub(crate) fn target(&mut self, total: u32) -> Option<u32> {
        self.range /= u64::from(total);
        let target = self.code / self.range;
        (target < u64::from(total)).then_some(target as u32)
    }

    pub(crate) fn advance(&mut self, start: u32, end: u32) -> Option<()> {
        self.code -= self.range * u64::from(start);
        self.range *= u64::from(end - start);
        while self.range < NORMALIZE {
            let (&byte, rest) = self.input.split_first()?;
            self.input = rest;
            self.range <<= 8;
            self.code = (self.code << 8) | u64::from(byte);
        }
        Some(())
    }

    pub(crate) fn finished(&self) -> bool {
        self.input.is_empty() && self.code == 0
    }
}
