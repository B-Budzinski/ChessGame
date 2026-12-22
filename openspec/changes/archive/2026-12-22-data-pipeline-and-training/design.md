# Design

## Context

See `proposal.md` for motivation. This change consumes the canonical `(18, 8, 8)` tensor packer and `(73, 8, 8)` (`4,672`) move action codec from `board-and-move-encoding` and produces self-describing `.pt` model checkpoints consumed by `offline-model-evaluation` and `pygame-start-menu-and-ai`. Target training hardware is an **Apple M3 Pro (12-core CPU, 18 GB unified memory, PyTorch `mps` backend)**.

## Goals / Non-Goals

**Goals:**
- Stream directly from local or remote `.pgn.zst` Lichess archives without storing multi-gigabyte uncompressed PGNs on disk.
- Prevent train/val/test leakage via deterministic game-level hashing and compact memory-mapped `.npy` shards (`~685 MB` per 5M positions).
- Train a ~1.9M-parameter SE-ResNet (`6` blocks $\times$ `128` channels) on `mps` in ~30–90 minutes for 2M–5M positions, outputting checkpoints loadable directly as a `PolicyValuePredictor`.

**Non-Goals:**
- Reinforcement-learning self-play or MCTS tree-search targets (v1 is pure supervised human behavior + outcome cloning).
- Multi-GPU distributed training (`DDP`).
- Multi-persona Elo conditioning (v1 trains a single `1000–1500` Elo persona; architecture config stays parameterized so additional persona checkpoints can be trained later with different `--min-elo` / `--max-elo` flags).

## Decisions

### 1. Header-first PGN streaming to bypass expensive SAN parsing
- **Choice**: Decompress `.pgn.zst` streams on the fly using `zstandard.ZstdDecompressor().stream_reader(...)` wrapped in `io.TextIOWrapper`. Read PGN headers first and immediately skip the movetext body whenever `Variant` is non-standard, `WhiteElo`/`BlackElo` falls outside `[min_elo, max_elo]` (default `1000..1500`), `TimeControl` base seconds `< min_base_seconds` (default `300`), `Result` is not in `{"1-0", "0-1", "1/2-1/2"}`, or `Termination` is `"Abandoned"` / `"Rules infraction"`. Parse SAN moves with `python-chess` only for qualifying games.
- **Rationale**: In standard monthly Lichess dumps, `< 15%` of games match `1000–1500` Elo with $\ge 5$-minute base time. Filtering on headers before `python-chess` SAN board replay avoids ~85% of move-tree parsing work, accelerating dataset extraction by ~10x on CPU.
- **Alternatives considered**: Calling `chess.pgn.read_game()` on every game and filtering afterward. Rejected due to unnecessary Python SAN parsing overhead on discarded bullet and out-of-band games.

### 2. Deterministic game-level hash split + ply/clock quality filters
- **Choice**:
  - Compute `blake2b(game_id.encode(), digest_size=8)` (using the `Site` header URL or concatenated header fallback) modulo `10,000` to route all retained plies of a game into `train` (`0..8999`, 90%), `val` (`9000..9499`, 5%), or `test` (`9500..9999`, 5%).
  - Within an accepted game (requiring $\ge 10$ total plies), skip plies `< skip_opening_plies` (default `4`, preventing `1. e4 e5` from dominating gradients) and parse `[%clk H:MM:SS]` node comments when present, skipping any ply where the active player's remaining clock is `< min_remaining_clk` (default `15.0` seconds). Optionally subsample at most `max_positions_per_game` (default unlimited or configurable, e.g., `32`) with a seeded RNG to maximize game diversity.
- **Rationale**: Splitting at the position level leaks nearly identical adjacent board positions across train and validation sets, inflating validation accuracy. Filtering low-clock moves prevents the model from learning desperate time-scramble blunders.

### 3. Sharded `.npy` memory-mapped storage with vectorized batch unpacking
- **Choice**: Flush fixed-size shard chunks (default `250,000` samples per shard) under `data/<dataset_name>/<split>/`:
  - `shard_XXXX_boards.npy`: `uint8` shape `(N, 137)` (packed via `pack_board_tensors`)
  - `shard_XXXX_actions.npy`: `int16` shape `(N,)` (canonical action index in `[0, 4672)`)
  - `shard_XXXX_wdl.npy`: `uint8` shape `(N,)` (`0 = active player loss`, `1 = draw`, `2 = active player win`)
  - Root `manifest.json`: records `encoding_version: 1`, filter config, split sample/game counts, and shard filenames.
  Implement a PyTorch `Dataset` supporting batched `__getitems__(indices)` so each batch slices memory-mapped `uint8` rows and calls `unpack_board_tensors` **once per batch** rather than once per sample.
- **Rationale**: Vectorized `np.unpackbits` on `(512, 137)` takes `< 0.4 ms` on M3 Pro, keeping the `mps` GPU compute-bound without multiprocessing IPC serialization overhead.

### 4. Compact `6 x 128` SE-ResNet aligned with `(73, 8, 8)` action planes
- **Choice**: Implement `ChessSEResNet` in `src/ai/model.py`:
  - **Stem**: `Conv2d(18, C, kernel_size=3, padding=1, bias=False) -> BatchNorm2d(C) -> ReLU` (default `C = 128`).
  - **Trunk**: `B` residual blocks (default `B = 6`), each `Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> SqueezeExcitation(C, reduction=8) -> residual add -> ReLU`.
  - **Policy head**: `Conv2d(C, C, kernel_size=3, padding=1, bias=False) -> BN -> ReLU -> Conv2d(C, 73, kernel_size=1)` reshaped via `.reshape(batch, 73 * 8 * 8)` to `(batch, 4672)`—matching `index = plane * 64 + from_row * 8 + from_col` directly.
  - **Value head**: `Conv2d(C, 32, kernel_size=1, bias=False) -> BN -> ReLU -> Flatten -> Linear(32 * 64, 128) -> ReLU -> Linear(128, 3)` outputting `[Loss, Draw, Win]` logits.
- **Rationale**: Squeeze-and-Excitation channel gating lets convolutional blocks attend globally to board-wide material balance and castling/phase planes (`~1.9M` total parameters, `< 8 MB` checkpoint file, `< 5 ms` single-board inference on M3 Pro CPU or `mps`).
- **Alternatives considered**:
  - *Vision Transformer / Board-token Transformer*: Slower on `mps` for small parameter budgets and lacks built-in 2D ray inductive bias without larger datasets.
  - *Plain ResNet without SE blocks*: Negligible parameter savings (~3%) at noticeably worse value-head calibration when global material is asymmetric.

### 5. Training objective, `mps` defaults, and self-describing checkpoint contract
- **Choice**:
  - Optimize `L = CrossEntropy(policy_logits, target_actions) + value_weight * CrossEntropy(wdl_logits, target_wdl)` (default `value_weight = 0.5`, `AdamW(lr=1e-3, weight_decay=1e-4)`, linear warmup + cosine decay, `grad_clip_norm = 1.0`).
  - Default to `float32` on `mps` (`batch_size = 512` uses `~1.1 GB` VRAM, avoiding PyTorch `mps` `float16` reduction edge cases while saturating M3 Pro cores).
  - Save `best.pt` (lowest validation policy loss) and `last.pt` as dictionaries containing `schema_version`, `encoding_version`, `model_config`, `state_dict`, `optimizer_state_dict` (in `last.pt` only, keeping `best.pt` compact at `~8 MB` for distribution/gameplay), `epoch`, and `val_metrics`.
  - Provide `TorchPolicyValuePredictor.from_checkpoint(path, device="cpu")` in `src/ai/model.py` implementing `PolicyValuePredictor` (defaulting single-board runtime inference to `"cpu"` because batch-1 `6x128` forward pass on M3 Pro Accelerate CPU is `~1.5 ms` without `mps` kernel-launch overhead, while allowing `"mps"`/`"cuda"` for batched offline evaluation).
  - Promote `torch>=2.5` into `[project].dependencies` so `uv sync` installs runtime inference capability, while importing `torch` lazily inside `src/ai/model.py` so non-AI modules and pure-engine tests incur zero PyTorch import cost.

## Risks / Trade-offs

- **[HTTP Lichess stream disconnects mid-download]** → Monthly Lichess `.pgn.zst` files are 10–35 GB; streaming 3M positions reads only the first few gigabytes, which could still drop on flaky Wi-Fi. Mitigation: Support both local file paths (`--input path/to/file.pgn.zst`) and HTTP URLs (`--input https://...`) with incremental shard flushing so completed shards remain usable and `curl -C -` local download works seamlessly.
- **[Epoch shuffle across multiple `.npy` shards]** → Naively shuffling a 5M-element index array across dozens of memmaps can cause random page faults if shards exceed RAM. Mitigation: With 137-byte packing, 5M positions is only `~685 MB` total—easily cached entirely in macOS unified page cache (`18 GB` RAM). For even larger runs, shuffle shard order + indices within shard windows.
