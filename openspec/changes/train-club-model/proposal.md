# Proposal

## Why

Search makes today's model stronger, but its instincts still come from 1000-1500 rated players. A network trained on 1900-2400 rated games should choose moves the way strong club players do and judge positions better, giving a human-like opponent around 2000 that needs less search.

## What Changes

- Build a second dataset of about 20 million positions from games where both players are rated 1900-2400, using the archive already on disk.
- Train a larger network on it (10 blocks x 128 channels, 3.4M parameters, up from 6 blocks and 2.2M) in one overnight run.
- Compare it with the current model on human move matching and playing strength, with and without search, and record the results in `docs/models.md`.
- Keep the current checkpoint unchanged; it remains the 1000-1500 opponent.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None. The existing dataset, training and evaluation tools already support this; the change sets `skip_specs: true`.

## Impact

- New `docs/models.md` and README commands. The only code change is the level table, if the club model wins.
- New local, git-ignored files: about 3 GB in `data/lichess-1900-2400` and a checkpoint in `checkpoints/lichess-1900-2400`.
- About 50 minutes of extraction and 6-7 hours of GPU time on the M3 Pro.
- The comparison with search needs `add-policy-value-search`; the dataset and training do not, so they can run while that change is being built.
