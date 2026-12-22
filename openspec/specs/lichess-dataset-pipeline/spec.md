# lichess-dataset-pipeline Specification

## Purpose
Streams compressed human chess game archives, filters games and moves to a target human Elo and time-control persona, partitions games without cross-split leakage, and writes compact memory-mapped training shards.

## Requirements

### Requirement: Streaming compressed PGN ingestion
The dataset pipeline SHALL ingest both uncompressed PGN files and Zstandard-compressed (`.pgn.zst`) streams from local paths or HTTP(S) URLs incrementally without decompressing the full archive to disk, stopping cleanly once a configured position or game budget is reached.

#### Scenario: Reaching position cap terminates streaming cleanly
- **WHEN** the pipeline runs against a multi-game `.pgn.zst` archive with a maximum cap of `N` positions
- **THEN** the pipeline stops reading further games once `N` valid positions are recorded and flushes valid shard files and a dataset manifest

### Requirement: Human persona and clock-quality filtering
The dataset pipeline SHALL retain only standard-variant rated games of at least 10 plies with valid `1-0`, `0-1`, or `1/2-1/2` outcomes where both players fall within the configured Elo band and base time control meets the configured minimum, and SHALL skip early opening plies and moves played below the configured remaining-clock threshold.

#### Scenario: Out-of-band Elo or bullet games are skipped
- **WHEN** an archive contains a game with either player rated `1650` or a `60+0` bullet time control alongside a `1250 vs 1310` `600+0` rapid game
- **THEN** zero positions are emitted from the `1650` or `60+0` games and eligible positions are emitted from the `600+0` rapid game

#### Scenario: Low-clock scramble moves are excluded within an eligible game
- **WHEN** an eligible rapid game includes clock annotations dropping below `15` seconds in the final plies
- **THEN** plies played with `>= 15` seconds remaining are retained while plies played with `< 15` seconds remaining are omitted

### Requirement: Leak-free game-level split partitioning
The dataset pipeline SHALL assign every retained game deterministically as a whole unit to exactly one split (`train`, `val`, or `test`) using its unique game identifier or header hash so that two positions from the same game NEVER appear in different splits.

#### Scenario: All positions of a game stay in one split
- **WHEN** a 60-ply eligible game is processed by the dataset builder
- **THEN** every retained position from that game is written to the same split (`train`, `val`, or `test`) and the split intersection of game identifiers is empty

### Requirement: Self-describing memory-mapped shard output
For each split, the pipeline SHALL write contiguous binary shards storing packed `137`-byte canonical board records, integer move action targets in `[0, 4672)`, active-player-relative 3-way `Loss/Draw/Win` outcome labels (`0/1/2`), and a JSON manifest recording filter parameters, split sample counts, and encoding schema version.

#### Scenario: Active-player outcome label flips by turn
- **WHEN** a game won by White (`1-0`) yields one training sample on White's turn and one training sample on Black's turn
- **THEN** the White-to-move sample carries outcome label `2` (`Win`) and the Black-to-move sample carries outcome label `0` (`Loss`)
