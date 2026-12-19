use std::io::{self, Read, Seek, SeekFrom};

#[derive(Clone, Copy)]
pub(crate) struct Pcm {
    pub(crate) channels: u8,
    pub(crate) width: u8,
    pub(crate) sample_rate: u32,
}

impl Pcm {
    pub(crate) fn frame_bytes(self) -> usize {
        usize::from(self.channels) * usize::from(self.width)
    }
}

pub(crate) struct Wave {
    pub(crate) data_start: u64,
    pub(crate) data_len: u64,
    pub(crate) pcm: Pcm,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(crate) fn read(input: &mut (impl Read + Seek), size: u64) -> io::Result<Wave> {
    let mut header = [0; 12];
    input.read_exact(&mut header)?;
    if &header[..4] != b"RIFF" || &header[8..] != b"WAVE" {
        return Err(invalid("expected a little-endian RIFF/WAVE file"));
    }
    let riff_end = 8 + u64::from(u32::from_le_bytes(header[4..8].try_into().unwrap()));
    if !(12..=size).contains(&riff_end) {
        return Err(invalid("RIFF size exceeds the available file data"));
    }
    let mut offset = 12;
    let mut pcm = None;
    let mut data = None;
    while offset < riff_end {
        if riff_end - offset < 8 {
            return Err(invalid("incomplete RIFF chunk header"));
        }
        input.seek(SeekFrom::Start(offset))?;
        let mut chunk = [0; 8];
        input.read_exact(&mut chunk)?;
        let len = u64::from(u32::from_le_bytes(chunk[4..].try_into().unwrap()));
        let start = offset + 8;
        offset = start + len + (len & 1);
        if offset > riff_end {
            return Err(invalid("RIFF chunk or padding exceeds the RIFF boundary"));
        }
        match &chunk[..4] {
            b"fmt " if pcm.is_none() => pcm = Some(read_fmt(input, len)?),
            b"data" if data.is_none() => data = Some((start, len)),
            b"fmt " | b"data" => return Err(invalid("duplicate WAV format or data chunk")),
            _ => {}
        }
    }
    let pcm = pcm.ok_or_else(|| invalid("missing WAV format chunk"))?;
    let (data_start, data_len) = data.ok_or_else(|| invalid("missing WAV data chunk"))?;
    if !data_len.is_multiple_of(pcm.frame_bytes() as u64) {
        return Err(invalid("WAV data ends with a partial PCM frame"));
    }
    Ok(Wave {
        data_start,
        data_len,
        pcm,
    })
}

fn read_fmt(input: &mut impl Read, len: u64) -> io::Result<Pcm> {
    const PCM_GUID: [u8; 16] = [
        1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71,
    ];
    if len < 16 {
        return Err(invalid("incomplete WAV format chunk"));
    }
    let mut fmt = [0; 40];
    input.read_exact(&mut fmt[..16])?;
    let tag = u16::from_le_bytes([fmt[0], fmt[1]]);
    let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
    let align = u16::from_le_bytes([fmt[12], fmt[13]]);
    let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
    if tag == 0xfffe && len >= 40 {
        input.read_exact(&mut fmt[16..])?;
        let extension_len = u16::from_le_bytes([fmt[16], fmt[17]]);
        let valid_bits = u16::from_le_bytes([fmt[18], fmt[19]]);
        if extension_len < 22
            || 18 + u64::from(extension_len) > len
            || !(1..=bits).contains(&valid_bits)
            || fmt[24..] != PCM_GUID
        {
            return Err(invalid("unsupported WAVE_FORMAT_EXTENSIBLE encoding"));
        }
    } else if tag != 1 {
        return Err(invalid("expected integer PCM WAV"));
    }

    if !matches!(bits, 8 | 16 | 24 | 32)
        || !(1..=32).contains(&channels)
        || align != channels * (bits / 8)
        || fmt[4..8] == [0; 4]
    {
        return Err(invalid(
            "unsupported WAV sample width, channel count or frame layout",
        ));
    }
    Ok(Pcm {
        channels: channels as u8,
        width: (bits / 8) as u8,
        sample_rate: u32::from_le_bytes(fmt[4..8].try_into().unwrap()),
    })
}
