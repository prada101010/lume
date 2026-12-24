use crate::board::{file_of, rank_of, xy, Board, Castling};
use crate::types::{Color, Move, Piece, PieceKind};

const KNIGHT_DELTAS: [(i32, i32); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];

const KING_DELTAS: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

impl Board {
    /// Is square `sq` attacked by any piece of color `by`?
    pub fn is_attacked(&self, sq: usize, by: Color) -> bool {
        let f = file_of(sq);
        let r = rank_of(sq);

        // Pawns: white attacks downward in rank index, black attacks upward.
        let pawn_rank = if by == Color::White { r - 1 } else { r + 1 };
        for df in [-1, 1] {
            if let Some(from) = xy(f + df, pawn_rank) {
                if self.squares[from] == Some(Piece::new(by, PieceKind::Pawn)) {
                    return true;
                }
            }
        }

        for (df, dr) in KNIGHT_DELTAS {
            if let Some(from) = xy(f + df, r + dr) {
                if self.squares[from] == Some(Piece::new(by, PieceKind::Knight)) {
                    return true;
                }
            }
        }
        for (df, dr) in KING_DELTAS {
            if let Some(from) = xy(f + df, r + dr) {
                if self.squares[from] == Some(Piece::new(by, PieceKind::King)) {
                    return true;
                }
            }
        }

        for (df, dr) in BISHOP_DIRS {
            let (mut ff, mut rr) = (f + df, r + dr);
            while let Some(from) = xy(ff, rr) {
                if let Some(piece) = self.squares[from] {
                    if piece.color == by
                        && (piece.kind == PieceKind::Bishop || piece.kind == PieceKind::Queen)
                    {
                        return true;
                    }
                    break;
                }
                ff += df;
                rr += dr;
            }
        }
        for (df, dr) in ROOK_DIRS {
            let (mut ff, mut rr) = (f + df, r + dr);
            while let Some(from) = xy(ff, rr) {
                if let Some(piece) = self.squares[from] {
                    if piece.color == by
                        && (piece.kind == PieceKind::Rook || piece.kind == PieceKind::Queen)
                    {
                        return true;
                    }
                    break;
                }
                ff += df;
                rr += dr;
            }
        }
        false
    }

    pub fn in_check(&self, color: Color) -> bool {
        self.is_attacked(self.kings[color.index()], color.opposite())
    }

    fn push_pawn_move(&self, moves: &mut Vec<Move>, from: usize, to: usize, promo_rank: i32) {
        if rank_of(to) == promo_rank {
            for promo in PieceKind::PROMOTIONS {
                moves.push(Move::new(from, to, Some(promo)));
            }
        } else {
            moves.push(Move::new(from, to, None));
        }
    }

    fn ep_capturable(&self, to: usize, us: Color) -> bool {
        if self.ep != Some(to) {
            return false;
        }
        let captured_sq = if us == Color::White {
            to.wrapping_sub(8)
        } else {
            to + 8
        };
        captured_sq < 64
            && self.squares[captured_sq] == Some(Piece::new(us.opposite(), PieceKind::Pawn))
    }

    fn add_castling(&self, moves: &mut Vec<Move>, us: Color) {
        let (king_sq, kingside_right, queenside_right, rank) = if us == Color::White {
            (4usize, Castling::WK, Castling::WQ, 0i32)
        } else {
            (60usize, Castling::BK, Castling::BQ, 7i32)
        };
        if self.castling & (kingside_right | queenside_right) == 0 {
            return;
        }
        if self.squares[king_sq] != Some(Piece::new(us, PieceKind::King)) {
            return;
        }
        let them = us.opposite();
        if self.is_attacked(king_sq, them) {
            return;
        }
        if self.castling & kingside_right != 0 {
            let f = xy(5, rank).unwrap();
            let g = xy(6, rank).unwrap();
            let h = xy(7, rank).unwrap();
            if self.squares[f].is_none()
                && self.squares[g].is_none()
                && self.squares[h] == Some(Piece::new(us, PieceKind::Rook))
                && !self.is_attacked(f, them)
                && !self.is_attacked(g, them)
            {
                moves.push(Move::new(king_sq, g, None));
            }
        }
        if self.castling & queenside_right != 0 {
            let a = xy(0, rank).unwrap();
            let b = xy(1, rank).unwrap();
            let c = xy(2, rank).unwrap();
            let d = xy(3, rank).unwrap();
            if self.squares[b].is_none()
                && self.squares[c].is_none()
                && self.squares[d].is_none()
                && self.squares[a] == Some(Piece::new(us, PieceKind::Rook))
                && !self.is_attacked(d, them)
                && !self.is_attacked(c, them)
            {
                moves.push(Move::new(king_sq, c, None));
            }
        }
    }

    fn pseudo_moves(&self, moves: &mut Vec<Move>) {
        let us = self.turn;
        let them = us.opposite();
        let forward = if us == Color::White { 1 } else { -1 };
        let start_rank = if us == Color::White { 1 } else { 6 };
        let promo_rank = if us == Color::White { 7 } else { 0 };

        for from in 0..64 {
            let piece = match self.squares[from] {
                Some(piece) if piece.color == us => piece,
                _ => continue,
            };
            let f = file_of(from);
            let r = rank_of(from);
            match piece.kind {
                PieceKind::Pawn => {
                    if let Some(one) = xy(f, r + forward) {
                        if self.squares[one].is_none() {
                            self.push_pawn_move(moves, from, one, promo_rank);
                            if r == start_rank {
                                if let Some(two) = xy(f, r + 2 * forward) {
                                    if self.squares[two].is_none() {
                                        moves.push(Move::new(from, two, None));
                                    }
                                }
                            }
                        }
                        for df in [-1, 1] {
                            if let Some(to) = xy(f + df, r + forward) {
                                match self.squares[to] {
                                    Some(target) if target.color == them => {
                                        self.push_pawn_move(moves, from, to, promo_rank);
                                    }
                                    None if self.ep_capturable(to, us) => {
                                        moves.push(Move::new(from, to, None));
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                PieceKind::Knight | PieceKind::King => {
                    let deltas: &[(i32, i32)] = if piece.kind == PieceKind::Knight {
                        &KNIGHT_DELTAS
                    } else {
                        &KING_DELTAS
                    };
                    for (df, dr) in deltas {
                        if let Some(to) = xy(f + df, r + dr) {
                            match self.squares[to] {
                                None => moves.push(Move::new(from, to, None)),
                                Some(target) if target.color == them => {
                                    moves.push(Move::new(from, to, None))
                                }
                                _ => {}
                            }
                        }
                    }
                }
                PieceKind::Bishop | PieceKind::Rook | PieceKind::Queen => {
                    let mut dirs: Vec<(i32, i32)> = Vec::with_capacity(8);
                    if piece.kind != PieceKind::Rook {
                        dirs.extend_from_slice(&BISHOP_DIRS);
                    }
                    if piece.kind != PieceKind::Bishop {
                        dirs.extend_from_slice(&ROOK_DIRS);
                    }
                    for (df, dr) in dirs {
                        let (mut ff, mut rr) = (f + df, r + dr);
                        while let Some(to) = xy(ff, rr) {
                            match self.squares[to] {
                                None => moves.push(Move::new(from, to, None)),
                                Some(target) => {
                                    if target.color == them {
                                        moves.push(Move::new(from, to, None));
                                    }
                                    break;
                                }
                            }
                            ff += df;
                            rr += dr;
                        }
                    }
                }
            }
        }
        self.add_castling(moves, us);
    }

    /// All legal moves without cloning the board; used by search and perft.
    pub fn legal_moves_mut(&mut self) -> Vec<Move> {
        let us = self.turn;
        let them = us.opposite();
        let mut pseudo = Vec::with_capacity(48);
        self.pseudo_moves(&mut pseudo);
        let mut legal = Vec::with_capacity(pseudo.len());
        for mv in pseudo {
            let undo = self.make_move(mv);
            if !self.is_attacked(self.kings[us.index()], them) {
                legal.push(mv);
            }
            self.unmake_move(mv, undo);
        }
        legal
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut copy = self.clone();
        copy.legal_moves_mut()
    }

    /// Dead-position insufficient material (K vs K, K+minor vs K, K+B vs K+B on same color squares).
    pub fn is_insufficient_material(&self) -> bool {
        let mut minors: Vec<(Color, PieceKind, usize)> = Vec::new();
        for (sq, slot) in self.squares.iter().enumerate() {
            let Some(piece) = slot else { continue };
            match piece.kind {
                PieceKind::King => {}
                PieceKind::Pawn | PieceKind::Rook | PieceKind::Queen => return false,
                PieceKind::Knight | PieceKind::Bishop => minors.push((piece.color, piece.kind, sq)),
            }
        }
        if minors.len() <= 1 {
            return true;
        }
        if minors.len() == 2 {
            let (c0, k0, s0) = minors[0];
            let (c1, k1, s1) = minors[1];
            if c0 != c1
                && k0 == PieceKind::Bishop
                && k1 == PieceKind::Bishop
                && (file_of(s0) + rank_of(s0)) % 2 == (file_of(s1) + rank_of(s1)) % 2
            {
                return true;
            }
        }
        false
    }
}
