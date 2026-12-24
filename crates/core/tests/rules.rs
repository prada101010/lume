use lume_core::{Board, Color, Move, Piece, PieceKind};

fn play(board: &mut Board, uci: &str) -> Move {
    let mv = board
        .parse_uci_move(uci)
        .unwrap_or_else(|| panic!("langkah {uci} tidak legal di {}", board.to_fen()));
    board.make_move(mv);
    mv
}

#[test]
fn hash_incremental_dan_unmake_konsisten() {
    let mut board = Board::startpos();
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..250 {
        let moves = board.legal_moves();
        if moves.is_empty() {
            break;
        }
        let mv = moves[(rng as usize) % moves.len()];
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let before_fen = board.to_fen();
        let before_hash = board.hash();
        let undo = board.make_move(mv);
        assert_eq!(board.hash(), board.compute_hash(), "hash setelah {}", mv);
        board.unmake_move(mv, undo);
        assert_eq!(board.to_fen(), before_fen);
        assert_eq!(board.hash(), before_hash);
        board.make_move(mv);
    }
}

#[test]
fn en_passant_menghapus_pion_dan_bisa_unmake() {
    let mut board = Board::startpos();
    for uci in ["e2e4", "a7a6", "e4e5", "d7d5"] {
        play(&mut board, uci);
    }
    assert_eq!(board.ep, Some(43)); // d6
    let ep = board.parse_uci_move("e5d6").expect("en passant legal");
    let undo = board.make_move(ep);
    assert_eq!(board.squares[35], None, "pion hitam d5 harus hilang");
    assert_eq!(board.squares[43], Some(Piece::new(Color::White, PieceKind::Pawn)));
    assert_eq!(board.halfmove, 0);
    board.unmake_move(ep, undo);
    assert_eq!(board.squares[35], Some(Piece::new(Color::Black, PieceKind::Pawn)));
    assert_eq!(board.squares[43], None);
    assert_eq!(board.ep, Some(43));
}

#[test]
fn rok_raja_dan_ratu() {
    let fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
    let mut board = Board::from_fen(fen).unwrap();
    let legal = board.legal_moves();
    let uci: Vec<String> = legal.iter().map(|m| m.to_uci()).collect();
    assert!(uci.contains(&"e1g1".to_string()));
    assert!(uci.contains(&"e1c1".to_string()));
    let mv = board.parse_uci_move("e1g1").unwrap();
    let undo = board.make_move(mv);
    assert_eq!(board.squares[6], Some(Piece::new(Color::White, PieceKind::King)));
    assert_eq!(board.squares[5], Some(Piece::new(Color::White, PieceKind::Rook)));
    assert_eq!(board.squares[7], None);
    assert_eq!(board.squares[4], None);
    assert_eq!(board.castling & 3, 0);
    assert_eq!(board.compute_hash(), board.hash());
    board.unmake_move(mv, undo);
    assert_eq!(board.to_fen(), fen);
}

#[test]
fn rok_dilarang_jika_raja_diserang_atau_melewati_serangan() {
    // The black rook on e8 checks the white king, so castling is illegal.
    let mut board = Board::from_fen("4r1k1/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
    let legal: Vec<String> = board.legal_moves().iter().map(|m| m.to_uci()).collect();
    assert!(!legal.contains(&"e1g1".to_string()));
    assert!(!legal.contains(&"e1c1".to_string()));
    // An attack on f1 blocks kingside castling; b1 being attacked does not block queenside.
    let mut board = Board::from_fen("5rk1/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
    let legal: Vec<String> = board.legal_moves().iter().map(|m| m.to_uci()).collect();
    assert!(!legal.contains(&"e1g1".to_string()));
    assert!(legal.contains(&"e1c1".to_string()));
}

#[test]
fn promosi_menghasilkan_empat_pilihan() {
    let board = Board::from_fen("8/P7/8/8/8/8/8/K6k w - - 0 1").unwrap();
    let promos: Vec<String> = board
        .legal_moves()
        .iter()
        .map(|m| m.to_uci())
        .filter(|u| u.starts_with("a7a8"))
        .collect();
    assert_eq!(promos.len(), 4);
    assert!(promos.contains(&"a7a8q".to_string()));
    assert!(promos.contains(&"a7a8n".to_string()));
}

#[test]
fn posisi_tidak_cukup_material() {
    assert!(Board::from_fen("8/8/8/8/8/8/8/K6k w - - 0 1").unwrap().is_insufficient_material());
    assert!(Board::from_fen("8/8/8/8/8/8/8/KB5k w - - 0 1").unwrap().is_insufficient_material());
    assert!(Board::from_fen("8/8/8/8/8/8/8/K6k w - - 0 1").unwrap().is_insufficient_material());
    assert!(!Board::from_fen("8/8/8/8/8/8/P7/K6k w - - 0 1").unwrap().is_insufficient_material());
}
