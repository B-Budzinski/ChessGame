# Tasks

## 1. Dataset

- [ ] 1.1 Verify the archive's SHA-256 against Lichess's published checksum, extract the dataset with `--min-elo 1900 --max-elo 2400 --max-positions-per-game 40` into the main checkout's `data/lichess-1900-2400`, and verify `manifest.json` says `"complete": true` with at least 15 million positions

## 2. Training

- [ ] 2.1 Run a short trial with `--blocks 10 --channels 128` on a small extract and verify that the loss falls and the speed is near 3,000 positions per second
- [ ] 2.2 Train 4 epochs under `caffeinate -i` into `checkpoints/lichess-1900-2400`, and verify `best.pt` loads and validation policy loss improved over the first epoch

## 3. Evaluation

- [ ] 3.1 Evaluate both models on the new test split (same 100,000 positions) and verify the club model has higher top-1 accuracy; if not, stop and report before continuing
- [ ] 3.2 Play 200 games without search against the Stockfish level nearest the club model's strength, and report the implied Elo with its 95% range
- [ ] 3.3 After `add-policy-value-search` is merged, play 200 games at 200 simulations against Stockfish at `UCI_Elo` 2000, and a 200-game match between the two models at 200 simulations, and report both
- [ ] 3.4 If the club model wins the direct match, point Club and Expert at it, tune Expert again to 45-55% against `UCI_Elo` 2000, and verify the level tests pass; otherwise leave the levels unchanged and report why
- [ ] 3.5 Record training settings, data, results and exact commands for both models in `docs/models.md` and verify the documented commands run as written
