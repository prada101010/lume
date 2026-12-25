use std::fs;
use std::io;
use std::path::Path;

use lume_core::{Board, Color, PieceKind};

pub const PIECE_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 0];

/// Linear skip features: one value per piece kind (6) and oriented square (64).
pub const FEATURES: usize = 6 * 64;
/// Hidden units in the small king-relative NNUE.
pub const HIDDEN: usize = 16;
/// Sparse input space: king square (64) x piece slot (12: 6 kinds x own/opponent) x square (64).
pub const NNUE_INPUTS: usize = 64 * 12 * 64;
/// Quantization scale for hidden input weights (1.0 activation unit = 128).
pub const W1_SCALE: f32 = 128.0;
/// Quantization scale for hidden output weights.
pub const W2_SCALE: f32 = 32.0;
/// Maximum quantized activation value.
pub const ACT_MAX: i32 = 128;

const WEIGHTS_MAGIC: &[u8; 8] = b"LUMEW002";
const EMBEDDED_WEIGHTS: &[u8] = include_bytes!("../../../weights/lume.bin");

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

/// Small king-relative NNUE with a linear piece-square skip connection.
///
/// A perspective (the side to move) is evaluated by its own piece features:
/// own king square x (piece kind, own/opponent, square, all oriented to that
/// perspective). The skip connection keeps the handcrafted material + PST seed
/// exact when hidden weights start near zero.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Evaluator {
    linear: [i32; FEATURES],
    w1: Vec<i16>,
    b1: Vec<i32>,
    w2: Vec<i16>,
    b2: i32,
}

fn init_noise(seed: u32, range: i32) -> i32 {
    let mut x = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    x ^= x >> 13;
    x = x.wrapping_mul(1_275_412_769);
    x ^= x >> 16;
    (x % (2 * range as u32 + 1)) as i32 - range as i32
}

impl Evaluator {
    /// Material plus piece-square tables (linear skip) and tiny random hidden
    /// weights so hidden neurons can start learning without changing the seed.
    pub fn handcrafted() -> Evaluator {
        let mut linear = [0i32; FEATURES];
        for kind_index in 0..6 {
            let kind = PieceKind::from_index(kind_index as u8).expect("valid piece kind");
            for oriented in 0..64 {
                // Tables are written with the far rank first; oriented squares
                // count from the perspective's own back rank.
                linear[kind_index * 64 + oriented] =
                    PIECE_VALUE[kind_index] + table(kind)[oriented ^ 56];
            }
        }
        let mut w1 = Vec::with_capacity(NNUE_INPUTS * HIDDEN);
        for i in 0..NNUE_INPUTS * HIDDEN {
            w1.push(init_noise(i as u32 + 1, 1) as i16);
        }
        let mut b1 = Vec::with_capacity(HIDDEN);
        for h in 0..HIDDEN {
            // Small positive biases keep every hidden unit initially active.
            b1.push(4 + init_noise(h as u32 + 0x51A7, 8).abs());
        }
        let mut w2 = Vec::with_capacity(HIDDEN);
        for h in 0..HIDDEN {
            w2.push(init_noise(h as u32 + 0xBEEF, 8) as i16);
        }
        Evaluator {
            linear,
            w1,
            b1,
            w2,
            b2: 0,
        }
    }

    /// Trained weights tracked in the repository, used by the UCI engine by default.
    pub fn embedded() -> Evaluator {
        Self::from_bytes(EMBEDDED_WEIGHTS).expect("embedded evaluation weights are valid")
    }

    /// Linear-only evaluator with zero hidden weights (useful for tests).
    pub fn from_weights(weights: &[i32]) -> Result<Evaluator, String> {
        if weights.len() != FEATURES {
            return Err(format!(
                "expected {FEATURES} linear weights, got {}",
                weights.len()
            ));
        }
        let mut linear = [0i32; FEATURES];
        linear.copy_from_slice(weights);
        Ok(Evaluator {
            linear,
            w1: vec![0; NNUE_INPUTS * HIDDEN],
            b1: vec![0; HIDDEN],
            w2: vec![0; HIDDEN],
            b2: 0,
        })
    }

    pub fn from_parts(
        linear: &[i32; FEATURES],
        w1: Vec<i16>,
        b1: Vec<i32>,
        w2: Vec<i16>,
        b2: i32,
    ) -> Result<Evaluator, String> {
        if w1.len() != NNUE_INPUTS * HIDDEN {
            return Err("unexpected hidden input weight count".to_string());
        }
        if b1.len() != HIDDEN {
            return Err("unexpected hidden bias count".to_string());
        }
        if w2.len() != HIDDEN {
            return Err("unexpected hidden output weight count".to_string());
        }
        Ok(Evaluator {
            linear: *linear,
            w1,
            b1,
            w2,
            b2,
        })
    }

    pub fn weights(&self) -> &[i32; FEATURES] {
        &self.linear
    }

    pub fn w1(&self) -> &[i16] {
        &self.w1
    }

    pub fn b1(&self) -> &[i32] {
        &self.b1
    }

    pub fn w2(&self) -> &[i16] {
        &self.w2
    }

    pub fn b2(&self) -> i32 {
        self.b2
    }

    /// Perspective feature for a piece: king square x slot (own/opponent) x oriented square.
    #[inline]
    pub fn hidden_feature(
        king_oriented: usize,
        kind: PieceKind,
        own: bool,
        oriented_sq: usize,
    ) -> usize {
        let slot = kind as usize + if own { 0 } else { 6 };
        king_oriented * (12 * 64) + slot * 64 + oriented_sq
    }

    /// Evaluate from the side-to-move perspective.
    pub fn evaluate(&self, board: &Board) -> i32 {
        let perspective_white = board.turn == Color::White;
        let mut king_oriented = None;
        for (sq, piece) in board.squares.iter().enumerate() {
            if let Some(piece) = piece {
                if piece.color == board.turn && piece.kind == PieceKind::King {
                    king_oriented = Some(if perspective_white { sq } else { sq ^ 56 });
                    break;
                }
            }
        }
        let Some(king_oriented) = king_oriented else {
            return 0;
        };

        let mut linear_score = 0i32;
        let mut acc = [0i32; HIDDEN];
        for h in 0..HIDDEN {
            acc[h] = self.b1[h];
        }
        for (sq, slot) in board.squares.iter().enumerate() {
            let Some(piece) = slot else { continue };
            let oriented = if perspective_white { sq } else { sq ^ 56 };
            let own = piece.color == board.turn;
            let linear_index = piece.kind as usize * 64 + oriented;
            if own {
                linear_score += self.linear[linear_index];
            } else {
                linear_score -= self.linear[linear_index];
            }
            let feature = Self::hidden_feature(king_oriented, piece.kind, own, oriented);
            let base = feature * HIDDEN;
            for h in 0..HIDDEN {
                acc[h] += self.w1[base + h] as i32;
            }
        }

        let mut hidden_sum = 0i32;
        for h in 0..HIDDEN {
            let act = acc[h].clamp(0, ACT_MAX);
            hidden_sum += act * self.w2[h] as i32;
        }
        linear_score + self.b2 + ((hidden_sum + (1 << 11)) >> 12)
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let total = FEATURES * 4 + HIDDEN * 4 + HIDDEN * 2 + 4 + NNUE_INPUTS * HIDDEN * 2;
        let mut bytes = Vec::with_capacity(8 + total);
        bytes.extend_from_slice(WEIGHTS_MAGIC);
        for value in &self.linear {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in &self.b1 {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in &self.w2 {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&self.b2.to_le_bytes());
        for value in &self.w1 {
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
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Evaluator> {
        let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message.to_string());
        if bytes.len() < 8 || &bytes[0..8] != WEIGHTS_MAGIC {
            return Err(invalid("bad weights magic"));
        }
        let expected = 8
            + FEATURES * 4
            + HIDDEN * 4
            + HIDDEN * 2
            + 4
            + NNUE_INPUTS * HIDDEN * 2;
        if bytes.len() != expected {
            return Err(invalid("weights file has wrong length"));
        }
        let mut offset = 8;
        let mut linear = [0i32; FEATURES];
        for slot in linear.iter_mut() {
            *slot = i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            offset += 4;
        }
        let mut b1 = Vec::with_capacity(HIDDEN);
        for _ in 0..HIDDEN {
            b1.push(i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()));
            offset += 4;
        }
        let mut w2 = Vec::with_capacity(HIDDEN);
        for _ in 0..HIDDEN {
            w2.push(i16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap()));
            offset += 2;
        }
        let b2 = i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        offset += 4;
        let mut w1 = Vec::with_capacity(NNUE_INPUTS * HIDDEN);
        for _ in 0..NNUE_INPUTS * HIDDEN {
            w1.push(i16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap()));
            offset += 2;
        }
        Ok(Evaluator {
            linear,
            w1,
            b1,
            w2,
            b2,
        })
    }
}
