# policy-value-training Specification

## Purpose
Defines a dual-head spatial residual neural network, local hardware-accelerated supervised training loop, and self-describing checkpoint loader for predicting human move distributions and game outcomes.

## Requirements

### Requirement: Dual-head spatial residual network outputs
Given a batch of canonical `(18, 8, 8)` board tensors, the neural model SHALL output raw policy logits of shape `(B, 4672)` aligned with the `(73, 8, 8)` spatial move grid and raw outcome logits of shape `(B, 3)` representing `[Loss, Draw, Win]` from the active player's perspective.

#### Scenario: Batched forward pass produces expected tensor shapes and finite values
- **WHEN** a batch of `B` valid `(18, 8, 8)` board tensors is passed through the network in evaluation mode
- **THEN** the model returns finite policy logits of shape `(B, 4672)` and finite value logits of shape `(B, 3)`

### Requirement: Local hardware-accelerated supervised training and checkpointing
The training runner SHALL optimize a combined policy cross-entropy and weighted value cross-entropy objective over memory-mapped training shards on the best available local accelerator (`mps`, `cuda`, or `cpu`), evaluate held-out validation metrics (`policy loss`, `top-1 accuracy`, `top-3 accuracy`, `value loss`) each epoch, and save self-describing `best` and `last` checkpoints containing weights, architecture hyperparameters, encoding version, and validation metrics.

#### Scenario: Small-batch training decreases joint loss and writes checkpoints
- **WHEN** the training runner executes multiple epochs over a fixed synthetic shard dataset with a fixed random seed
- **THEN** training joint loss decreases monotonically across the run and valid `best` and `last` checkpoint files are written to the output directory

### Requirement: Checkpoint-backed runtime predictor compatibility
A saved model checkpoint SHALL load into an inference predictor conforming to the runtime move-selection adapter interface, validating encoding-version compatibility on load and returning `(4672,)` policy logits alongside normalized `(3,)` `[Loss, Draw, Win]` probabilities for any single `(18, 8, 8)` board tensor.

#### Scenario: Loaded checkpoint selects legal move through runtime adapter
- **WHEN** a saved checkpoint is loaded onto `cpu` or `mps` and queried via the runtime move-selection adapter on a non-terminal game state
- **THEN** the predictor verifies encoding compatibility and returns a legal move decision with finite win/draw/loss probabilities summing to `1.0`
