use std::sync::OnceLock;

use crate::types::{Color, Move, Piece, PieceKind};

/// Castling rights: 4-bit mask (white kingside, white queenside, black kingside, black queenside).
pub struct Castling;

impl Castling {
    pub const WK: u8 = 1;
    pub const WQ: u8 = 2;
    pub const BK: u8 = 4;
    pub const BQ: u8 = 8;
}

#[inline]
pub(crate) fn file_of(sq: usize) -> i32 {
    (sq % 8) as i32
}

#[inline]
pub(crate) fn rank_of(sq: usize) -> i32 {
    (sq / 8) as i32
}

#[inline]
pub(crate) fn xy(file: i32, rank: i32) -> Option<usize> {
    if (0..8).contains(&file) && (0..8).contains(&rank) {
        Some((rank * 8 + file) as usize)
    } else {
        None
    }
}

pub fn parse_square(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.len() != 2 {
        return None;
    }
    let file = bytes[0].checked_sub(b'a')?;
    let rank = bytes[1].checked_sub(b'1')?;
    xy(file as i32, rank as i32)
}

pub fn square_to_string(sq: usize) -> String {
    let mut s = String::with_capacity(2);
    s.push((b'a' + (sq % 8) as u8) as char);
    s.push((b'1' + (sq / 8) as u8) as char);
    s
}

struct Zobrist {
    pieces: [[[u64; 64]; 6]; 2],
    side: u64,
    castling: [u64; 16],
    ep_file: [u64; 8],
}

fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn zobrist() -> &'static Zobrist {
    static Z: OnceLock<Zobrist> = OnceLock::new();
    Z.get_or_init(|| {
        let mut state = 0x4C55_4D45_4348_4553u64;
        let mut pieces = [[[0u64; 64]; 6]; 2];
        for color in 0..2 {
            for kind in 0..6 {
                for sq in 0..64 {
                    pieces[color][kind][sq] = next_rand(&mut state);
                }
            }
        }
        let side = next_rand(&mut state);
        let mut castling = [0u64; 16];
        for slot in castling.iter_mut() {
            *slot = next_rand(&mut state);
        }
        let mut ep_file = [0u64; 8];
        for slot in ep_file.iter_mut() {
            *slot = next_rand(&mut state);
        }
        Zobrist {
            pieces,
            side,
            castling,
            ep_file,
        }
    })
}

/// State needed to undo a single move.
#[derive(Clone, Copy)]
pub struct Undo {
    captured: Option<Piece>,
    castling: u8,
    ep: Option<usize>,
    halfmove: u32,
    fullmove: u32,
    hash: u64,
}

/// State needed to undo a null move (search pruning only).
#[derive(Clone, Copy)]
pub struct NullUndo {
    ep: Option<usize>,
    halfmove: u32,
    fullmove: u32,
    hash: u64,
}

#[derive(Clone)]
pub struct Board {
    pub squares: [Option<Piece>; 64],
    pub turn: Color,
    pub castling: u8,
    pub ep: Option<usize>,
    pub halfmove: u32,
    pub fullmove: u32,
    pub kings: [usize; 2],
    pub hash: u64,
}

impl Board {
    pub fn empty() -> Board {
        Board {
            squares: [None; 64],
            turn: Color::White,
            castling: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            kings: [4, 60],
            hash: 0,
        }
    }

    pub fn startpos() -> Board {
        Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            .expect("FEN awal valid")
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() != 6 {
            return Err(format!("FEN harus 6 bagian, dapat {}", parts.len()));
        }
        let mut board = Board::empty();
        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err("FEN papan harus 8 rank".to_string());
        }
        let mut white_kings = 0;
        let mut black_kings = 0;
        for (row, text) in ranks.iter().enumerate() {
            let rank = 7 - row as i32;
            let mut file = 0i32;
            for ch in text.chars() {
                if let Some(d) = ch.to_digit(10) {
                    if d == 0 || d > 8 {
                        return Err(format!("digit FEN tidak valid: {ch}"));
                    }
                    file += d as i32;
                } else {
                    if file >= 8 {
                        return Err("baris FEN melebihi 8 petak".to_string());
                    }
                    let piece = Piece::from_char(ch)
                        .ok_or_else(|| format!("buah FEN tidak valid: {ch}"))?;
                    let sq = (rank * 8 + file) as usize;
                    board.squares[sq] = Some(piece);
                    if piece.kind == PieceKind::King {
                        board.kings[piece.color.index()] = sq;
                        if piece.color == Color::White {
                            white_kings += 1;
                        } else {
                            black_kings += 1;
                        }
                    }
                    file += 1;
                }
            }
            if file != 8 {
                return Err("baris FEN tidak berisi 8 petak".to_string());
            }
        }
        if white_kings != 1 || black_kings != 1 {
            return Err("FEN harus punya tepat satu raja per sisi".to_string());
        }

        board.turn = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("giliran FEN tidak valid: {other}")),
        };

        let mut castling = 0u8;
        if parts[2] != "-" {
            for ch in parts[2].chars() {
                let bit = match ch {
                    'K' => Castling::WK,
                    'Q' => Castling::WQ,
                    'k' => Castling::BK,
                    'q' => Castling::BQ,
                    _ => return Err(format!("hak rok tidak valid: {ch}")),
                };
                if castling & bit != 0 {
                    return Err("hak rok duplikat".to_string());
                }
                castling |= bit;
            }
        }
        let white_king_home = board.squares[4] == Some(Piece::new(Color::White, PieceKind::King));
        let black_king_home = board.squares[60] == Some(Piece::new(Color::Black, PieceKind::King));
        if !white_king_home {
            castling &= !(Castling::WK | Castling::WQ);
        }
        if !black_king_home {
            castling &= !(Castling::BK | Castling::BQ);
        }
        if board.squares[7] != Some(Piece::new(Color::White, PieceKind::Rook)) {
            castling &= !Castling::WK;
        }
        if board.squares[0] != Some(Piece::new(Color::White, PieceKind::Rook)) {
            castling &= !Castling::WQ;
        }
        if board.squares[63] != Some(Piece::new(Color::Black, PieceKind::Rook)) {
            castling &= !Castling::BK;
        }
        if board.squares[56] != Some(Piece::new(Color::Black, PieceKind::Rook)) {
            castling &= !Castling::BQ;
        }
        board.castling = castling;

        board.ep = if parts[3] == "-" {
            None
        } else {
            let sq = parse_square(parts[3]).ok_or_else(|| format!("petak ep tidak valid: {}", parts[3]))?;
            let expected_rank = if board.turn == Color::White { 5 } else { 2 };
            if rank_of(sq) != expected_rank {
                return Err("rank petak en passant tidak sesuai giliran".to_string());
            }
            Some(sq)
        };
        board.halfmove = parts[4]
            .parse::<u32>()
            .map_err(|_| "halfmove clock tidak valid".to_string())?;
        board.fullmove = parts[5]
            .parse::<u32>()
            .map_err(|_| "nomor langkah tidak valid".to_string())?;
        if board.fullmove == 0 {
            board.fullmove = 1;
        }
        board.hash = board.compute_hash();
        Ok(board)
    }

    pub fn to_fen(&self) -> String {
        let mut out = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.squares[rank * 8 + file] {
                    Some(piece) => {
                        if empty > 0 {
                            out.push_str(&empty.to_string());
                            empty = 0;
                        }
                        out.push(piece.to_char());
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                out.push_str(&empty.to_string());
            }
            if rank > 0 {
                out.push('/');
            }
        }
        out.push(' ');
        out.push(if self.turn == Color::White { 'w' } else { 'b' });
        out.push(' ');
        if self.castling == 0 {
            out.push('-');
        } else {
            if self.castling & Castling::WK != 0 {
                out.push('K');
            }
            if self.castling & Castling::WQ != 0 {
                out.push('Q');
            }
            if self.castling & Castling::BK != 0 {
                out.push('k');
            }
            if self.castling & Castling::BQ != 0 {
                out.push('q');
            }
        }
        out.push(' ');
        match self.ep {
            Some(sq) => out.push_str(&square_to_string(sq)),
            None => out.push('-'),
        }
        out.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        out
    }

    pub fn compute_hash(&self) -> u64 {
        let z = zobrist();
        let mut h = 0u64;
        for (sq, slot) in self.squares.iter().enumerate() {
            if let Some(piece) = slot {
                h ^= z.pieces[piece.color.index()][piece.kind as usize][sq];
            }
        }
        if self.turn == Color::Black {
            h ^= z.side;
        }
        h ^= z.castling[(self.castling & 15) as usize];
        if let Some(ep) = self.ep {
            h ^= z.ep_file[file_of(ep) as usize];
        }
        h
    }

    /// Find the legal move matching UCI notation (e.g. "e2e4", "e7e8q").
    pub fn parse_uci_move(&self, text: &str) -> Option<Move> {
        let wanted = text.trim().to_ascii_lowercase();
        self.legal_moves()
            .into_iter()
            .find(|mv| mv.to_uci() == wanted)
    }

    /// Find the legal move matching standard algebraic notation (PGN SAN).
    pub fn parse_san_move(&self, text: &str) -> Option<Move> {
        let mut san = text
            .trim()
            .trim_end_matches(|c| matches!(c, '+' | '#' | '!' | '?'))
            .to_string();
        if san.is_empty() {
            return None;
        }
        let legal = self.legal_moves();
        let is_king_move = |mv: &Move| {
            self.squares[mv.from_sq()]
                .map(|piece| piece.color == self.turn && piece.kind == PieceKind::King)
                .unwrap_or(false)
        };
        if san.eq_ignore_ascii_case("O-O") || san == "0-0" {
            return legal.into_iter().find(|mv| {
                is_king_move(mv)
                    && (mv.from_sq() % 8).abs_diff(mv.to_sq() % 8) == 2
                    && mv.to_sq() % 8 == 6
            });
        }
        if san.eq_ignore_ascii_case("O-O-O") || san == "0-0-0" {
            return legal.into_iter().find(|mv| {
                is_king_move(mv)
                    && (mv.from_sq() % 8).abs_diff(mv.to_sq() % 8) == 2
                    && mv.to_sq() % 8 == 2
            });
        }

        let mut promotion = None;
        if let Some(eq) = san.find('=') {
            let promo_char = san[eq + 1..].chars().next()?;
            promotion = PieceKind::from_char(promo_char);
            if promotion == Some(PieceKind::Pawn) || promotion == Some(PieceKind::King) {
                return None;
            }
            san.truncate(eq);
        } else if san.len() >= 2 {
            let last = san.chars().last()?;
            let prev = san.chars().nth(san.chars().count() - 2)?;
            if matches!(last, 'Q' | 'R' | 'B' | 'N') && prev.is_ascii_digit() {
                promotion = PieceKind::from_char(last);
                san.pop();
            }
        }
        if san.len() < 2 {
            return None;
        }
        let bytes = san.as_bytes();
        let file_char = bytes[bytes.len() - 2] as char;
        let rank_char = bytes[bytes.len() - 1] as char;
        if !('a'..='h').contains(&file_char) || !('1'..='8').contains(&rank_char) {
            return None;
        }
        let to_file = file_char as usize - 'a' as usize;
        let to_rank = rank_char as usize - '1' as usize;
        let to_sq = to_rank * 8 + to_file;
        let prefix = &san[..san.len() - 2];
        let (kind, disambiguation) = if prefix.is_empty() {
            (PieceKind::Pawn, "")
        } else if let Some(kind) = prefix.chars().next().and_then(PieceKind::from_char) {
            if prefix.chars().next().unwrap().is_ascii_uppercase() {
                (kind, &prefix[1..])
            } else {
                (PieceKind::Pawn, prefix)
            }
        } else {
            (PieceKind::Pawn, prefix)
        };
        let mut from_file = None;
        let mut from_rank = None;
        for c in disambiguation.chars() {
            if ('a'..='h').contains(&c) {
                from_file = Some(c as usize - 'a' as usize);
            } else if ('1'..='8').contains(&c) {
                from_rank = Some(c as usize - '1' as usize);
            }
        }
        legal.into_iter().find(|mv| {
            let Some(piece) = self.squares[mv.from_sq()] else {
                return false;
            };
            if piece.color != self.turn
                || piece.kind != kind
                || mv.to_sq() != to_sq
                || mv.promotion() != promotion
            {
                return false;
            }
            if let Some(file) = from_file {
                if mv.from_sq() % 8 != file {
                    return false;
                }
            }
            if let Some(rank) = from_rank {
                if mv.from_sq() / 8 != rank {
                    return false;
                }
            }
            true
        })
    }

    fn captured_square(us: Color, to: usize, is_ep: bool) -> usize {
        if is_ep {
            if us == Color::White {
                to - 8
            } else {
                to + 8
            }
        } else {
            to
        }
    }

    pub fn make_move(&mut self, mv: Move) -> Undo {
        let z = zobrist();
        let us = self.turn;
        let them = us.opposite();
        let from = mv.from_sq();
        let to = mv.to_sq();
        let moving = self.squares[from].expect("make_move: petak asal kosong");
        debug_assert_eq!(moving.color, us);

        let is_ep = moving.kind == PieceKind::Pawn
            && self.ep == Some(to)
            && file_of(from) != file_of(to)
            && self.squares[to].is_none();
        let is_castle = moving.kind == PieceKind::King && (file_of(from) - file_of(to)).abs() == 2;
        let captured = if is_castle {
            None
        } else {
            self.squares[Self::captured_square(us, to, is_ep)]
        };
        let undo = Undo {
            captured,
            castling: self.castling,
            ep: self.ep,
            halfmove: self.halfmove,
            fullmove: self.fullmove,
            hash: self.hash,
        };

        let mut hash = self.hash;
        hash ^= z.side;
        hash ^= z.castling[(self.castling & 15) as usize];
        if let Some(ep) = self.ep {
            hash ^= z.ep_file[file_of(ep) as usize];
        }
        hash ^= z.pieces[us.index()][moving.kind as usize][from];
        if let Some(cap) = captured {
            let csq = Self::captured_square(us, to, is_ep);
            hash ^= z.pieces[them.index()][cap.kind as usize][csq];
        }

        self.squares[from] = None;
        if let Some(cap) = captured {
            let csq = Self::captured_square(us, to, is_ep);
            debug_assert_eq!(self.squares[csq], Some(cap));
            self.squares[csq] = None;
        }
        let placed = Piece {
            color: us,
            kind: mv.promotion().unwrap_or(moving.kind),
        };
        self.squares[to] = Some(placed);
        hash ^= z.pieces[us.index()][placed.kind as usize][to];

        if is_castle {
            let (rook_from, rook_to) = if file_of(to) == 6 {
                (to + 1, to - 1)
            } else {
                (to - 2, to + 1)
            };
            let rook = self.squares[rook_from]
                .take()
                .expect("make_move: benteng rok tidak ada");
            debug_assert_eq!(rook, Piece::new(us, PieceKind::Rook));
            self.squares[rook_to] = Some(rook);
            hash ^= z.pieces[us.index()][PieceKind::Rook as usize][rook_from];
            hash ^= z.pieces[us.index()][PieceKind::Rook as usize][rook_to];
        }
        if moving.kind == PieceKind::King {
            self.kings[us.index()] = to;
        }

        let mut castling = self.castling;
        if moving.kind == PieceKind::King {
            castling &= !if us == Color::White {
                Castling::WK | Castling::WQ
            } else {
                Castling::BK | Castling::BQ
            };
        }
        match from {
            0 => castling &= !Castling::WQ,
            7 => castling &= !Castling::WK,
            56 => castling &= !Castling::BQ,
            63 => castling &= !Castling::BK,
            _ => {}
        }
        if !is_castle {
            match to {
                0 => castling &= !Castling::WQ,
                7 => castling &= !Castling::WK,
                56 => castling &= !Castling::BQ,
                63 => castling &= !Castling::BK,
                _ => {}
            }
        }

        let new_ep = if moving.kind == PieceKind::Pawn && (to as i32 - from as i32).abs() == 16 {
            Some((from + to) / 2)
        } else {
            None
        };
        self.ep = new_ep;
        self.castling = castling;
        match new_ep {
            Some(ep) => hash ^= z.ep_file[file_of(ep) as usize],
            None => {}
        }
        hash ^= z.castling[(castling & 15) as usize];

        if moving.kind == PieceKind::Pawn || captured.is_some() {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        if us == Color::Black {
            self.fullmove += 1;
        }
        self.turn = them;
        self.hash = hash;
        undo
    }

    pub fn unmake_move(&mut self, mv: Move, undo: Undo) {
        let them = self.turn;
        let us = them.opposite();
        let from = mv.from_sq();
        let to = mv.to_sq();
        let placed = self.squares[to]
            .take()
            .expect("unmake_move: petak tujuan kosong");
        let moving = if mv.promotion().is_some() {
            Piece::new(us, PieceKind::Pawn)
        } else {
            placed
        };
        self.squares[from] = Some(moving);

        let is_castle = moving.kind == PieceKind::King && (file_of(from) - file_of(to)).abs() == 2;
        let is_ep = moving.kind == PieceKind::Pawn
            && file_of(from) != file_of(to)
            && undo.ep == Some(to);
        if is_castle {
            let (rook_from, rook_to) = if file_of(to) == 6 {
                (to + 1, to - 1)
            } else {
                (to - 2, to + 1)
            };
            let rook = self.squares[rook_to]
                .take()
                .expect("unmake_move: benteng rok hilang");
            self.squares[rook_from] = Some(rook);
        } else if is_ep {
            let csq = Self::captured_square(us, to, true);
            self.squares[csq] = undo.captured;
        } else if let Some(cap) = undo.captured {
            self.squares[to] = Some(cap);
        }
        if moving.kind == PieceKind::King {
            self.kings[us.index()] = from;
        }
        self.turn = us;
        self.castling = undo.castling;
        self.ep = undo.ep;
        self.halfmove = undo.halfmove;
        self.fullmove = undo.fullmove;
        self.hash = undo.hash;
    }

    /// Pass the turn without moving a piece; used by search pruning only.
    pub fn make_null_move(&mut self) -> NullUndo {
        let z = zobrist();
        let undo = NullUndo {
            ep: self.ep,
            halfmove: self.halfmove,
            fullmove: self.fullmove,
            hash: self.hash,
        };
        let mut hash = self.hash ^ z.side;
        if let Some(ep) = self.ep {
            hash ^= z.ep_file[file_of(ep) as usize];
        }
        self.ep = None;
        self.halfmove += 1;
        if self.turn == Color::Black {
            self.fullmove += 1;
        }
        self.turn = self.turn.opposite();
        self.hash = hash;
        undo
    }

    pub fn unmake_null_move(&mut self, undo: NullUndo) {
        self.turn = self.turn.opposite();
        self.ep = undo.ep;
        self.halfmove = undo.halfmove;
        self.fullmove = undo.fullmove;
        self.hash = undo.hash;
    }

    #[inline]
    pub fn hash(&self) -> u64 {
        self.hash
    }
}
