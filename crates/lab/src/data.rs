use std::fs;
use std::io;
use std::path::Path;

use lume_core::{Board, Color};

pub const MAX_FEATURES: usize = 32;
pub const RESULT_BLACK_WIN: u8 = 0;
pub const RESULT_DRAW: u8 = 1;
pub const RESULT_WHITE_WIN: u8 = 2;

const DATA_MAGIC: &[u8; 8] = b"LUMED001";
const SIGN_BIT: u16 = 0x8000;
const INDEX_MASK: u16 = 0x01FF;

/// One training position with its final game result (white POV).
/// Feature bits: low 9 bits = kind * 64 + white-oriented square, bit 15 = black piece.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub count: u8,
    pub features: [u16; MAX_FEATURES],
    pub result: u8,
}

#[inline]
pub fn feature_index(feature: u16) -> usize {
    (feature & INDEX_MASK) as usize
}

#[inline]
pub fn feature_sign(feature: u16) -> f64 {
    if feature & SIGN_BIT != 0 {
        -1.0
    } else {
        1.0
    }
}

impl Sample {
    pub fn from_board(board: &Board, result: u8) -> Sample {
        let mut sample = Sample {
            count: 0,
            features: [0; MAX_FEATURES],
            result,
        };
        for (sq, slot) in board.squares.iter().enumerate() {
            let Some(piece) = slot else { continue };
            if sample.count as usize >= MAX_FEATURES {
                break;
            }
            let oriented = if piece.color == Color::White { sq } else { sq ^ 56 };
            let mut feature = (piece.kind as usize * 64 + oriented) as u16;
            if piece.color == Color::Black {
                feature |= SIGN_BIT;
            }
            sample.features[sample.count as usize] = feature;
            sample.count += 1;
        }
        sample
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        let count = (self.count as usize).min(MAX_FEATURES);
        out.push(count as u8);
        for feature in &self.features[..count] {
            out.extend_from_slice(&feature.to_le_bytes());
        }
        out.push(self.result);
    }

    fn decode_at(bytes: &[u8], offset: usize) -> Option<(Sample, usize)> {
        let count = *bytes.get(offset)? as usize;
        if count > MAX_FEATURES {
            return None;
        }
        let end = offset + 1 + count * 2;
        let result = *bytes.get(end)?;
        if result > RESULT_WHITE_WIN {
            return None;
        }
        let mut sample = Sample {
            count: count as u8,
            features: [0; MAX_FEATURES],
            result,
        };
        for (i, slot) in sample.features.iter_mut().take(count).enumerate() {
            let start = offset + 1 + i * 2;
            let raw = u16::from_le_bytes([bytes[start], bytes[start + 1]]);
            if (raw & INDEX_MASK) as usize >= 384 {
                return None;
            }
            *slot = raw;
        }
        Some((sample, end + 1))
    }
}

pub fn write_samples(path: &Path, samples: &[Sample]) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(12 + samples.len() * 66);
    bytes.extend_from_slice(DATA_MAGIC);
    bytes.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    for sample in samples {
        sample.encode(&mut bytes);
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, &bytes)?;
    fs::rename(&tmp, path)
}

pub fn read_samples(path: &Path) -> io::Result<Vec<Sample>> {
    let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message.to_string());
    let bytes = fs::read(path)?;
    if bytes.len() < 12 {
        return Err(invalid("data file too short"));
    }
    if &bytes[0..8] != DATA_MAGIC {
        return Err(invalid("bad data magic"));
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    // Every record is at least 2 bytes (piece count + result), so this rejects
    // absurd counts before allocating.
    if count > (bytes.len() - 12) / 2 {
        return Err(invalid("sample count exceeds file size"));
    }
    let mut samples = Vec::with_capacity(count);
    let mut offset = 12;
    for _ in 0..count {
        let (sample, next) =
            Sample::decode_at(&bytes, offset).ok_or_else(|| invalid("corrupt sample record"))?;
        samples.push(sample);
        offset = next;
    }
    if offset != bytes.len() {
        return Err(invalid("trailing bytes in data file"));
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_roundtrip_through_file() {
        let board = Board::startpos();
        let samples = vec![
            Sample::from_board(&board, RESULT_DRAW),
            Sample::from_board(&board, RESULT_WHITE_WIN),
        ];
        let path = std::env::temp_dir().join(format!("lume-data-{}.bin", std::process::id()));
        write_samples(&path, &samples).unwrap();
        let loaded = read_samples(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        for (original, decoded) in samples.iter().zip(loaded.iter()) {
            assert_eq!(original.count, 32);
            assert_eq!(original.result, decoded.result);
            assert_eq!(
                &original.features[..32],
                &decoded.features[..32]
            );
        }
        let _ = std::fs::remove_file(&path);
    }
}
