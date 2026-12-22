# async-ai-gameplay Specification

## Purpose
Executes AI opponent moves asynchronously off the UI thread, guards human input and undo transitions against race conditions, and renders last-move and thinking-state visual cues during live gameplay.

## Requirements

### Requirement: Non-blocking background AI turn execution
Whenever an active `Human vs AI` game is non-terminal and the active turn belongs to the AI side, the game controller SHALL compute the AI move asynchronously without blocking window redraws or quit/menu events, ignore human square-selection clicks while the AI turn is active, and apply the selected legal move once ready.

#### Scenario: AI plays opening move automatically when human chooses Black
- **WHEN** a `Human vs AI` game starts with the human assigned to Black
- **THEN** the UI remains responsive to window events while the AI computes White's opening move in the background and applies a legal White move to the board

#### Scenario: Human board clicks are ignored during AI turn
- **WHEN** the human clicks pieces or squares while the AI turn is in progress
- **THEN** no square selection or human move attempt is applied until the AI move completes and control returns to the human side

### Requirement: Stale AI move cancellation and turn-aware undo
In `Human vs AI` mode, pressing the undo hotkey (`z`) SHALL increment the session state generation so any in-flight AI move result is discarded, and SHALL roll back the move history to the human player's most recent decision point (`1` ply if the AI is currently computing a reply to the human's move, `2` plies if the AI has already replied and it is the human's turn, or `0` plies if the human has not yet made a move).

#### Scenario: Undo after AI reply rolls back both plies to human turn
- **WHEN** the human plays White (`1. e2e4`), the AI replies (`1... e7e5`), and the human presses `z`
- **THEN** both `1... e7e5` and `1. e2e4` are undone in one action, leaving White to move from the initial position without triggering an immediate AI move

#### Scenario: Undo while AI is still thinking cancels pending AI reply
- **WHEN** the human plays a move and presses `z` before the background AI computation finishes
- **THEN** the human's move is undone immediately and the late-arriving AI move result is discarded without mutating the board

### Requirement: Last-move highlight and AI thinking feedback
During an active game, the UI SHALL visually highlight the origin and destination squares of the most recently executed move and display a subtle status indicator whenever background AI move computation is in progress.

#### Scenario: Completed AI move highlights origin and destination squares
- **WHEN** the AI executes a move on the board
- **THEN** the thinking indicator clears and the move's start and end squares are highlighted until the next move or undo occurs

### Requirement: Prompt cancellation of a running search
When undo, Escape or closing the window makes a running AI search obsolete, the game controller SHALL stop that search early, so that the next AI move does not wait for the remaining simulations.

#### Scenario: Undo during a long search
- **WHEN** the player presses `z` while the AI is searching with a large budget and then makes another move
- **THEN** the old search stops before using its remaining budget, its result is discarded, and the AI starts on the new position
