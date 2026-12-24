use std::fs;
use std::io;
use std::path::Path;

use lume_core::{Board, Color, PieceKind};

pub const PIECE_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 0];

/// Number of trainable weights: one value per piece kind (6) and oriented square (64).
pub const FEATURES: usize = 6 * 64;
const WEIGHTS_MAGIC: &[u8; 8] = b"LUMEW001";

const PAWN_PST: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
];

const KNIGHT_PST: [i32; 64] = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
];

const BISHOP_PST: [i32; 64] = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
];

const ROOK_PST: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
];

const QUEEN_PST: [i32; 64] = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
];

const KING_PST: [i32; 64] = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
];

fn table(kind: PieceKind) -> &'static [i32; 64] {
    match kind {
        PieceKind::Pawn => &PAWN_PST,
        PieceKind::Knight => &KNIGHT_PST,
        PieceKind::Bishop => &BISHOP_PST,
        PieceKind::Rook => &ROOK_PST,
        PieceKind::Queen => &QUEEN_PST,
        PieceKind::King => &KING_PST,
    }
}

/// Linear evaluation: `piece x oriented square` weights, white minus black, side-to-move POV.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Evaluator {
    weights: [i32; FEATURES],
}

impl Evaluator {
    /// Material plus piece-square tables, used as the initial seed before training.
    pub fn handcrafted() -> Evaluator {
        let mut weights = [0i32; FEATURES];
        for kind_index in 0..6 {
            let kind = PieceKind::from_index(kind_index as u8).expect("valid piece kind");
            for sq in 0..64 {
                weights[kind_index * 64 + sq] = PIECE_VALUE[kind_index] + table(kind)[sq];
            }
        }
        Evaluator { weights }
    }

    pub fn from_weights(weights: &[i32]) -> Result<Evaluator, String> {
        if weights.len() != FEATURES {
            return Err(format!(
                "expected {FEATURES} weights, got {}",
                weights.len()
            ));
        }
        let mut array = [0i32; FEATURES];
        array.copy_from_slice(weights);
        Ok(Evaluator { weights: array })
    }

    pub fn weights(&self) -> &[i32; FEATURES] {
        &self.weights
    }

    pub fn evaluate(&self, board: &Board) -> i32 {
        let mut white = 0i32;
        let mut black = 0i32;
        for (sq, slot) in board.squares.iter().enumerate() {
            let Some(piece) = slot else { continue };
            let index = if piece.color == Color::White { sq } else { sq ^ 56 };
            let value = self.weights[piece.kind as usize * 64 + index];
            if piece.color == Color::White {
                white += value;
            } else {
                black += value;
            }
        }
        let score = white - black;
        if board.turn == Color::White {
            score
        } else {
            -score
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut bytes = Vec::with_capacity(12 + FEATURES * 4);
        bytes.extend_from_slice(WEIGHTS_MAGIC);
        bytes.extend_from_slice(&(FEATURES as u32).to_le_bytes());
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

    pub fn load(path: &Path) -> io::Result<Evaluator> {
        let bytes = fs::read(path)?;
        let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message.to_string());
        if bytes.len() < 12 {
            return Err(invalid("weights file too short"));
        }
        if &bytes[0..8] != WEIGHTS_MAGIC {
            return Err(invalid("bad weights magic"));
        }
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if count != FEATURES {
            return Err(invalid("unexpected weight count"));
        }
        if bytes.len() != 12 + FEATURES * 4 {
            return Err(invalid("weights file has wrong length"));
        }
        let mut weights = [0i32; FEATURES];
        for (i, slot) in weights.iter_mut().enumerate() {
            let offset = 12 + i * 4;
            *slot = i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        }
        Ok(Evaluator { weights })
    }
}
