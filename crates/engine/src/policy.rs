use std::fs;
use std::io;
use std::path::Path;

use lume_core::{Board, Move, PieceKind};

/// Move policy features: piece x to-square (384), piece x from-square (384),
/// captured kind slot (7), promotion kind slot (5).
pub const POLICY_TO_SQ: usize = 6 * 64;
pub const POLICY_FROM_SQ: usize = 6 * 64;
pub const POLICY_CAPTURE: usize = 7;
pub const POLICY_PROMOTION: usize = 5;
pub const POLICY_FEATURES: usize =
    POLICY_TO_SQ + POLICY_FROM_SQ + POLICY_CAPTURE + POLICY_PROMOTION;
/// Quantization scale for policy weights (1.0 logit = 256).
pub const POLICY_SCALE: i32 = 256;

const POLICY_MAGIC: &[u8; 8] = b"LUMEP001";
const EMBEDDED_POLICY: &[u8] = include_bytes!("../../../policy/lume.bin");

/// Small linear move-ordering policy distilled from teacher (search) best moves.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Policy {
    weights: Vec<i32>,
}

impl Policy {
    pub fn zero() -> Policy {
        Policy {
            weights: vec![0; POLICY_FEATURES],
        }
    }

    /// Trained policy tracked in the repository, used by the UCI engine by default.
    pub fn embedded() -> Policy {
        Self::from_bytes(EMBEDDED_POLICY).expect("embedded policy weights are valid")
    }

    pub fn from_weights(weights: &[i32]) -> Result<Policy, String> {
        if weights.len() != POLICY_FEATURES {
            return Err(format!(
                "expected {POLICY_FEATURES} policy weights, got {}",
                weights.len()
            ));
        }
        Ok(Policy {
            weights: weights.to_vec(),
        })
    }

    pub fn weights(&self) -> &[i32] {
        &self.weights
    }

    /// Four active feature indices for a legal move.
    pub fn feature_indices(board: &Board, mv: Move) -> [usize; 4] {
        let piece = board.squares[mv.from_sq()];
        let kind = piece.map(|piece| piece.kind as usize).unwrap_or(0);
        let capture = board.squares[mv.to_sq()]
            .map(|piece| piece.kind as usize + 1)
            .unwrap_or_else(|| {
                if let Some(ep) = board.ep {
                    if mv.to_sq() == ep && mv.from_sq() % 8 != mv.to_sq() % 8 {
                        if let Some(piece) = piece {
                            if piece.kind == PieceKind::Pawn {
                                return PieceKind::Pawn as usize + 1;
                            }
                        }
                    }
                }
                0
            });
        let promotion = mv.promotion().map(|kind| kind as usize).unwrap_or(0);
        [
            kind * 64 + mv.to_sq(),
            POLICY_TO_SQ + kind * 64 + mv.from_sq(),
            POLICY_TO_SQ + POLICY_FROM_SQ + capture,
            POLICY_TO_SQ + POLICY_FROM_SQ + POLICY_CAPTURE + promotion,
        ]
    }

    pub fn score(&self, board: &Board, mv: Move) -> i32 {
        let mut sum = 0i64;
        for index in Self::feature_indices(board, mv) {
            sum += self.weights[index] as i64;
        }
        ((sum + (POLICY_SCALE as i64) / 2) >> 8) as i32
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut bytes = Vec::with_capacity(8 + POLICY_FEATURES * 4);
        bytes.extend_from_slice(POLICY_MAGIC);
        for value in &self.weights {
            bytes.extend_from_slice(&value.to_le_bytes());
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

    pub fn load(path: &Path) -> io::Result<Policy> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Policy> {
        let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message.to_string());
        if bytes.len() < 8 || &bytes[0..8] != POLICY_MAGIC {
            return Err(invalid("bad policy weights magic"));
        }
        if bytes.len() != 8 + POLICY_FEATURES * 4 {
            return Err(invalid("policy weights file has wrong length"));
        }
        let mut weights = Vec::with_capacity(POLICY_FEATURES);
        let mut offset = 8;
        for _ in 0..POLICY_FEATURES {
            weights.push(i32::from_le_bytes(
                bytes[offset..offset + 4].try_into().unwrap(),
            ));
            offset += 4;
        }
        Ok(Policy { weights })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_scores_features_and_roundtrips() {
        let board = Board::startpos();
        let teacher = board.parse_uci_move("e2e4").unwrap();
        let other = board.parse_uci_move("a2a3").unwrap();
        let mut weights = vec![0i32; POLICY_FEATURES];
        for index in Policy::feature_indices(&board, teacher) {
            weights[index] = POLICY_SCALE;
        }
        let policy = Policy::from_weights(&weights).unwrap();
        assert!(policy.score(&board, teacher) > policy.score(&board, other));
        let path = std::env::temp_dir().join(format!("lume-policy-w-{}.bin", std::process::id()));
        policy.save(&path).unwrap();
        let loaded = Policy::load(&path).unwrap();
        assert_eq!(policy, loaded);
        let _ = std::fs::remove_file(&path);
        assert!(Policy::from_weights(&[0; 3]).is_err());
    }
}
