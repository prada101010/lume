use std::sync::Mutex;

use lume_core::Move;
use lume_engine::{Evaluator, Policy, Position, SearchLimits, Searcher};

const MAX_INPUT: usize = 256;
const MAX_OUTPUT: usize = 512;
// Extension WASM uses the GM-trained candidate; the CLI engine keeps weights/lume.bin.
const GM_WEIGHTS: &[u8] = include_bytes!("../../../extension/gm-weights.bin");
const GM_POLICY: &[u8] = include_bytes!("../../../extension/gm-policy.bin");

// JS writes a FEN into the input buffer, calls lume_search, then reads the
// pipe-separated output buffer.
static INPUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static OUTPUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());

#[no_mangle]
pub extern "C" fn lume_input_ptr() -> *mut u8 {
    let mut input = INPUT.lock().expect("input lock");
    if input.len() < MAX_INPUT {
        input.resize(MAX_INPUT, 0);
    }
    input.as_mut_ptr()
}

fn set_output(text: &str) {
    let mut output = OUTPUT.lock().expect("output lock");
    let bytes = text.as_bytes();
    let len = bytes.len().min(MAX_OUTPUT);
    output.clear();
    output.extend_from_slice(&bytes[..len]);
}

#[no_mangle]
pub extern "C" fn lume_search(fen_len: usize, depth: u32) -> usize {
    let fen = {
        let input = INPUT.lock().expect("input lock");
        let len = fen_len.min(input.len());
        match std::str::from_utf8(&input[..len]) {
            Ok(text) => text.trim().to_string(),
            Err(_) => {
                set_output("error|invalid UTF-8 FEN");
                return OUTPUT.lock().expect("output lock").len();
            }
        }
    };
    let position = match Position::from_fen(&fen) {
        Ok(position) => position,
        Err(err) => {
            set_output(&format!("error|{}", err.replace('|', "/")));
            return OUTPUT.lock().expect("output lock").len();
        }
    };
    let mut searcher = Searcher::new();
    searcher.set_evaluator(Evaluator::from_bytes(GM_WEIGHTS).expect("extension GM weights are valid"));
    searcher.set_policy(Policy::from_bytes(GM_POLICY).expect("extension GM policy is valid"));
    let limits = SearchLimits::from_depth(depth.clamp(1, 8) as u8);
    let result = searcher.search_local(&position, &limits, |_| {});
    let text = if result.best_move == Move::NONE {
        format!("none|{}|{}|", result.score, result.depth)
    } else {
        let pv: Vec<String> = result.pv.iter().map(|mv| mv.to_uci()).collect();
        format!(
            "{}|{}|{}|{}",
            result.best_move.to_uci(),
            result.score,
            result.depth,
            pv.join(" ")
        )
    };
    set_output(&text);
    OUTPUT.lock().expect("output lock").len()
}

#[no_mangle]
pub extern "C" fn lume_output_ptr() -> *const u8 {
    OUTPUT.lock().expect("output lock").as_ptr()
}

#[no_mangle]
pub extern "C" fn lume_output_len() -> usize {
    OUTPUT.lock().expect("output lock").len()
}
