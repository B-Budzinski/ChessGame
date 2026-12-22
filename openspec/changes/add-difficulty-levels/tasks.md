# Tasks

## 1. Levels

- [ ] 1.1 Define the three levels, cache predictors per checkpoint in `AIGameController`, and make the command-line options override single values; verify in `tests/test_async_ai_gameplay.py` that each level uses its own budget and configured model (with a test table of different files), that levels sharing a file load it once, and that each override works
- [ ] 1.2 Add the level row to `MenuState` and `UIRenderer`, and verify mouse and keyboard selection, the `Casual` default, hiding for two players, keeping the choice after Escape, and per-level missing-file notices in `tests/test_start_menu.py`
- [ ] 1.3 Render the menu for every mode, with and without the longest notice, and verify by looking that nothing overlaps; update `README.md` with the levels and options

## 2. Integration

- [ ] 2.1 With the current checkpoint, tune Expert's budget until it scores 45-55% over 200 games against Stockfish at `UCI_Elo` 2000, verify each move takes at most 1.5 s, and record the results in a new `docs/models.md` linked from `README.md`
- [ ] 2.2 Verify that Casual loses to Club, and Club loses to Expert, by a margin whose 95% range excludes zero over 100 games each
- [ ] 2.3 Verify the full test suite passes
