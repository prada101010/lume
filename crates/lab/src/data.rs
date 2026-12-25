use std::fs;
use std::io;
use std::path::Path;

use lume_core::{Board, Color, Move};


pub const MAX_FEATURES: usize = 32;
pub const RESULT_BLACK_WIN: u8 = 0;
pub const RESULT_DRAW: u8 = 1;
pub const RESULT_WHITE_WIN: u8 = 2;

const DATA_MAGIC: &[u8; 8] = b"LUMED003";
const POLICY_MAGIC: &[u8; 8] = b"LUMPD001";
const MAX_FEN_LEN: usize = 256;
const SIGN_BIT: u16 = 0x8000;
const INDEX_MASK: u16 = 0x01FF;

/// One training position with its final game result (white POV) and side to move.
/// Feature bits: low 9 bits = kind * 64 + own-oriented square, bit 15 = black piece.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub count: u8,
    pub features: [u16; MAX_FEATURES],
    pub result: u8,
    /// 0 = white to move, 1 = black to move.
    pub turn: u8,
    /// Side-to-move search score in centipawns (0 when unavailable).
    pub score: i16,
}

#[inline]
pub fn feature_index(feature: u16) -> usize {
    (feature & INDEX_MASK) as usize
}

#[inline]
pub fn feature_is_black(feature: u16) -> bool {
    feature & SIGN_BIT != 0
}

impl Sample {
    pub fn from_board(board: &Board, result: u8) -> Sample {
        Self::from_board_with_score(board, result, 0)
    }

    pub fn from_board_with_score(board: &Board, result: u8, score: i32) -> Sample {
        let mut sample = Sample {
            count: 0,
            features: [0; MAX_FEATURES],
            result,
            turn: if board.turn == Color::White { 0 } else { 1 },
            score: score.clamp(-30_000, 30_000) as i16,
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

    /// Convert the white-oriented sample into side-to-move POV training data:
    /// returns linear skip features `(index, sign)` and hidden input indices.
    pub fn stm_features(&self) -> (Vec<(usize, f64)>, Vec<usize>, f64) {
        self.stm_features_with_score_weight(0.5)
    }

    /// Like `stm_features`, but blends the dense search-score target with the
    /// game outcome using `score_weight` (0 = outcome only, 1 = score only).
    /// Samples without a search score (score == 0, e.g. raw PGN) use the
    /// outcome target alone instead of being pulled toward a draw.
    pub fn stm_features_with_score_weight(
        &self,
        score_weight: f64,
    ) -> (Vec<(usize, f64)>, Vec<usize>, f64) {
        let stm_black = self.turn == 1;
        let count = (self.count as usize).min(MAX_FEATURES);

        // Find the side-to-move king in white-oriented coordinates.
        let mut king_white_oriented = 0usize;
        for &feature in &self.features[..count] {
            let index = feature_index(feature);
            let kind = index / 64;
            if kind == 5 && feature_is_black(feature) == stm_black {
                king_white_oriented = index % 64;
                break;
            }
        }
        // Stored squares are oriented to the piece's own color, so the
        // side-to-move king already has the right perspective orientation.
        let king_oriented = king_white_oriented;

        let mut linear = Vec::with_capacity(count);
        let mut hidden = Vec::with_capacity(count);
        for &feature in &self.features[..count] {
            let index = feature_index(feature);
            let kind = index / 64;
            let own_oriented = index % 64;
            let piece_black = feature_is_black(feature);
            let own = piece_black == stm_black;
            // Pieces are flipped into the perspective's frame unless they are
            // already oriented to it (own pieces).
            let oriented = if own { own_oriented } else { own_oriented ^ 56 };
            let sign = if own { 1.0 } else { -1.0 };
            linear.push((kind * 64 + oriented, sign));
            let slot = kind + if own { 0 } else { 6 };
            hidden.push(king_oriented * (12 * 64) + slot * 64 + oriented);
        }

        let target_white = match self.result {
            RESULT_BLACK_WIN => 0.0,
            RESULT_DRAW => 0.5,
            RESULT_WHITE_WIN => 1.0,
            _ => 0.5,
        };
        let outcome_target = if stm_black { 1.0 - target_white } else { target_white };
        // Search score is already side-to-move POV; blend it as a dense
        // auxiliary target so drawn games still carry evaluation signal.
        let target = if self.score == 0 {
            outcome_target
        } else {
            let weight = score_weight.clamp(0.0, 1.0);
            let auxiliary = 1.0 / (1.0 + (-(self.score as f64) / 200.0).exp());
            (1.0 - weight) * outcome_target + weight * auxiliary
        };
        (linear, hidden, target)
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        let count = (self.count as usize).min(MAX_FEATURES);
        out.push(count as u8);
        for feature in &self.features[..count] {
            out.extend_from_slice(&feature.to_le_bytes());
        }
        out.push(self.result);
        out.push(self.turn);
        out.extend_from_slice(&self.score.to_le_bytes());
    }

    fn decode_at(bytes: &[u8], offset: usize) -> Option<(Sample, usize)> {
        let count = *bytes.get(offset)? as usize;
        if count > MAX_FEATURES {
            return None;
        }
        let end = offset + 1 + count * 2;
        let result = *bytes.get(end)?;
        let turn = *bytes.get(end + 1)?;
        if result > RESULT_WHITE_WIN || turn > 1 || end + 4 > bytes.len() {
            return None;
        }
        let score = i16::from_le_bytes([bytes[end + 2], bytes[end + 3]]);
        let mut sample = Sample {
            count: count as u8,
            features: [0; MAX_FEATURES],
            result,
            turn,
            score,
        };
        for (i, slot) in sample.features.iter_mut().take(count).enumerate() {
            let start = offset + 1 + i * 2;
            let raw = u16::from_le_bytes([bytes[start], bytes[start + 1]]);
            if (raw & INDEX_MASK) as usize >= 384 {
                return None;
            }
            *slot = raw;
        }
        Some((sample, end + 4))
    }
}

pub fn write_samples(path: &Path, samples: &[Sample]) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(12 + samples.len() * 69);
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
    // Every record is at least 5 bytes (count + result + turn + score), so this
    // rejects absurd counts before allocating.
    if count > (bytes.len() - 12) / 5 {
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

/// One teacher label for policy distillation: position plus search best move.
#[derive(Clone, Debug)]
pub struct PolicySample {
    pub fen: String,
    pub mv: Move,
}

pub fn write_policy_samples(path: &Path, samples: &[PolicySample]) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(12 + samples.len() * 64);
    bytes.extend_from_slice(POLICY_MAGIC);
    bytes.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    for sample in samples {
        let fen = sample.fen.as_bytes();
        let len = fen.len().min(MAX_FEN_LEN) as u16;
        bytes.extend_from_slice(&len.to_le_bytes());
        bytes.extend_from_slice(&fen[..len as usize]);
        bytes.extend_from_slice(&sample.mv.to_bits().to_le_bytes());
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

pub fn read_policy_samples(path: &Path) -> io::Result<Vec<PolicySample>> {
    let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message.to_string());
    let bytes = fs::read(path)?;
    if bytes.len() < 12 {
        return Err(invalid("policy data file too short"));
    }
    if &bytes[0..8] != POLICY_MAGIC {
        return Err(invalid("bad policy data magic"));
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if count > (bytes.len() - 12) / 4 {
        return Err(invalid("policy sample count exceeds file size"));
    }
    let mut samples = Vec::with_capacity(count);
    let mut offset = 12;
    for _ in 0..count {
        if offset + 2 > bytes.len() {
            return Err(invalid("truncated policy sample"));
        }
        let len = u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap()) as usize;
        offset += 2;
        if len > MAX_FEN_LEN || offset + len + 2 > bytes.len() {
            return Err(invalid("truncated policy sample"));
        }
        let fen = std::str::from_utf8(&bytes[offset..offset + len])
            .map_err(|_| invalid("invalid UTF-8 in policy sample"))?
            .to_string();
        offset += len;
        let bits = u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
        offset += 2;
        samples.push(PolicySample {
            fen,
            mv: Move::from_bits(bits),
        });
    }
    if offset != bytes.len() {
        return Err(invalid("trailing bytes in policy data file"));
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_sample_roundtrip() {
        let board = Board::startpos();
        let mv = board.parse_uci_move("e2e4").unwrap();
        let samples = vec![PolicySample {
            fen: board.to_fen(),
            mv,
        }];
        let path =
            std::env::temp_dir().join(format!("lume-policy-{}.bin", std::process::id()));
        write_policy_samples(&path, &samples).unwrap();
        let loaded = read_policy_samples(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].fen, samples[0].fen);
        assert_eq!(loaded[0].mv, mv);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn unlabeled_sample_uses_outcome_only() {
        let board = Board::startpos();
        let sample = Sample::from_board(&board, RESULT_WHITE_WIN);
        let (_, _, target) = sample.stm_features_with_score_weight(0.5);
        assert!((target - 1.0).abs() < 1e-12, "target {target}");
    }

    #[test]
    fn search_score_blends_with_outcome() {
        let board = Board::startpos();
        let sample = Sample::from_board_with_score(&board, RESULT_WHITE_WIN, 400);
        let (_, _, outcome_only) = sample.stm_features_with_score_weight(0.0);
        let (_, _, score_only) = sample.stm_features_with_score_weight(1.0);
        let (_, _, blended) = sample.stm_features_with_score_weight(0.5);
        assert!((outcome_only - 1.0).abs() < 1e-12);
        assert!(score_only < 1.0 && score_only > 0.8);
        assert!((blended - (outcome_only + score_only) / 2.0).abs() < 1e-12);
    }

    #[test]
    fn sample_roundtrip_through_file() {
        let board = Board::startpos();
        let samples = vec![
            Sample::from_board(&board, RESULT_DRAW),
            Sample::from_board_with_score(&board, RESULT_WHITE_WIN, 123),
        ];
        let path = std::env::temp_dir().join(format!("lume-data-{}.bin", std::process::id()));
        write_samples(&path, &samples).unwrap();
        let loaded = read_samples(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        for (original, decoded) in samples.iter().zip(loaded.iter()) {
            assert_eq!(original.count, 32);
            assert_eq!(original.result, decoded.result);
            assert_eq!(original.turn, decoded.turn);
            assert_eq!(original.score, decoded.score);
            assert_eq!(
                &original.features[..32],
                &decoded.features[..32]
            );
        }
        let _ = std::fs::remove_file(&path);
    }
}
