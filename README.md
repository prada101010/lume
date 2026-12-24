# Lume

Chess engine in pure Rust. The long-term goal is a Stockfish-style engine
(alpha-beta search, transposition table, self-play trained NNUE, UCI) built from
scratch, with evaluation weights that evolve through gated self-play.

## Status: Phase 4

- `crates/core` (`lume-core`): full legal chess rules, FEN, Zobrist hashing,
  make/unmake, repetition/50-move/insufficient-material helpers, perft.
- `crates/engine` (`lume-engine`): alpha-beta search with iterative deepening,
  quiescence, transposition table, killer/history move ordering, time management,
  small quantized king-relative NNUE (384-weight piece-square skip connection +
  16 hidden units over 49152 sparse `king x piece-slot x square` inputs,
  quantized `i16`/`i32` inference), and a learned linear move-ordering policy
  (`LUMEP001`, 780 weights over piece/from/to/capture/promotion features) used in
  quiet-move ordering. UCI binary `lume` supports
  `setoption name EvalFile value <weights.bin>` and
  `setoption name PolicyFile value <policy.bin>`.
- `crates/lab` (`lume-lab`): `perft`, Rust-native `match` runner, and a
  self-play evolution loop:
  1. self-play games with randomized openings (parallel threads); each searched
     position yields an outcome sample plus a teacher best-move policy label,
  2. sparse logistic-regression training for NNUE + softmax distillation of the
     teacher moves into the move-ordering policy, with replay buffers,
  3. paired-color gate of the full candidate (NNUE + policy) against the current
     champion, then an anchor check,
  4. resumable `state.txt`, versioned weights (`weights/gen-NNNN.bin`) and
     policy (`policy/gen-NNNN.bin`), logs and training data per attempt.

The initial generation's linear skip is the handcrafted material + PST seed,
its hidden layer starts near zero, and its policy starts at zero, so generation 0
matches the Phase 1-3 engine and later generations grow from it. All builds and
tests run in GitHub Actions; see `.github/workflows/ci.yml`.

## Build and test

```sh
cargo test --workspace
cargo build --workspace --release
```

## Usage

```sh
# Perft
./target/release/lume-lab perft --depth 5
./target/release/lume-lab perft --depth 4 --fen "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"

# Self-play smoke match
./target/release/lume-lab match --games 2 --depth 3 --opening-plies 4
./target/release/lume-lab match --games 4 --movetime 100 --opening-plies 4

# Evolution loop (resumable; rerun the same command to continue from state.txt)
./target/release/lume-lab evolve --dir runs/demo --generations 3 --games 24 \
  --depth 4 --opening-plies 4 --max-plies 160 --threads 4 --seed 1

# UCI engine, with trained weights and policy
printf 'uci\nsetoption name EvalFile value runs/demo/weights/gen-0000.bin\nsetoption name PolicyFile value runs/demo/policy/gen-0000.bin\nisready\nposition startpos\ngo depth 3\n' | ./target/release/lume
```

Engine identity over UCI: `id name Lume 0.1.0`. `evolve` only promotes a
candidate (NNUE + move policy) to champion after it passes the champion gate and
the anchor gate; the engine never learns online during play.

## Roadmap

1. Phase 1: rules, perft, search, UCI, match runner.
2. Phase 2: trainable linear/PSQT evaluation, self-play data, promotion gate,
   resumable `evolve`.
3. Phase 3: small quantized king-relative NNUE trained in Rust, same loop
   (`LUMEW002` weights files, `LUMED002` training data).
4. Phase 4 (current): search-as-teacher policy distillation and learned
   move-ordering policy (`LUMEP001`, `LUMPD001` teacher data). Optional GPU
   backend is still out of scope (CPU-only training/search for now).
