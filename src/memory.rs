use std::io::{self, Cursor, Write};

#[cfg(any(target_arch = "wasm32", test))]
pub(super) const WASM_LIMIT: usize = 512 * 1024 * 1024;

#[cfg(target_arch = "wasm32")]
const LIMIT: usize = WASM_LIMIT;
#[cfg(not(target_arch = "wasm32"))]
const LIMIT: usize = isize::MAX as usize;

struct Output {
    bytes: Vec<u8>,
    limit: usize,
}

impl Output {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
        }
    }
}

impl Write for Output {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let len = self.bytes.len();
        if buf.len() > self.limit - len {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        let required = len + buf.len();
        let capacity = self.bytes.capacity();
        if required > capacity {
            // Vec's default geometric growth can cross a non-power-of-two limit.
            let target = required.max(capacity.saturating_mul(2)).min(self.limit);
            self.bytes
                .try_reserve_exact(target - len)
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Encode a complete WAV using the default fixed predictor.
/// On Wasm the archive must fit the same 512 MiB limit as the input.
pub fn compress_wav_bytes(wav: &[u8]) -> io::Result<Vec<u8>> {
    compress(wav, LIMIT)
}

fn compress(wav: &[u8], limit: usize) -> io::Result<Vec<u8>> {
    let mut archive = Output::new(limit);
    crate::encode(&mut Cursor::new(wav), &mut archive, false)?;
    Ok(archive.bytes)
}

/// Restore the original bytes only after full archive validation.
/// Use streaming decode for large files. The Wasm API limits output to 512 MiB.
pub fn decompress_mnimi_bytes(archive: &[u8]) -> io::Result<Vec<u8>> {
    decompress(archive, LIMIT)
}

fn decompress(mut archive: &[u8], limit: usize) -> io::Result<Vec<u8>> {
    if let Some(size) = archive.get(8..16)
        && u64::from_le_bytes(size.try_into().unwrap()) > limit as u64
    {
        return Err(io::ErrorKind::FileTooLarge.into());
    }
    let mut wav = Output::new(limit);
    crate::decode(&mut archive, &mut wav)?;
    Ok(wav.bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_stays_bounded_and_failed_writes_are_atomic() {
        let mut out = Output::new(13);
        out.write_all(&[1; 8]).unwrap();
        out.write_all(&[2]).unwrap();
        assert!(out.bytes.capacity() <= 13);
        assert_eq!(
            out.write_all(&[3; 5]).unwrap_err().kind(),
            io::ErrorKind::FileTooLarge
        );
        assert_eq!(out.bytes.len(), 9);
        out.write_all(&[4; 4]).unwrap();
        assert_eq!(out.bytes.capacity(), 13);
        assert!(out.write_all(&[5]).is_err());
        assert_eq!(&out.bytes[9..], &[4; 4]);
    }

    #[test]
    fn framing_must_fit_reopenable_archive() {
        let wav = b"RIFF\x26\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\x02\0\0\0\0\0";
        let archive = compress_wav_bytes(wav).unwrap();
        assert!(archive.len() > wav.len());
        for limit in [wav.len(), archive.len() - 1] {
            assert_eq!(
                compress(wav, limit).unwrap_err().kind(),
                io::ErrorKind::FileTooLarge
            );
        }
        let exact = compress(wav, archive.len()).unwrap();
        assert_eq!(exact, archive);
        assert!(exact.capacity() <= archive.len());
        assert_eq!(decompress(&exact, wav.len()).unwrap(), wav);
        assert_eq!(
            decompress(&exact, wav.len() - 1).unwrap_err().kind(),
            io::ErrorKind::FileTooLarge
        );
    }

    #[test]
    fn wasm_size_limit_is_inclusive() {
        assert_eq!(WASM_LIMIT, 536_870_912);
        let mut header = [0; 16];
        for size in [WASM_LIMIT as u64, WASM_LIMIT as u64 + 1, u64::MAX] {
            header[8..].copy_from_slice(&size.to_le_bytes());
            let err = decompress(&header, WASM_LIMIT).unwrap_err();
            assert_eq!(
                err.kind() == io::ErrorKind::FileTooLarge,
                size > WASM_LIMIT as u64
            );
        }
    }
}
