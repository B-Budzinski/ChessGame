# pygame-start-menu Specification

## Purpose
Provides an interactive in-window start menu for configuring game mode and player color, returning to setup between games, guarding missing AI checkpoints gracefully, and orienting the chessboard to the human player's perspective.

## Requirements

### Requirement: In-window mode and color configuration
On application launch, the UI SHALL present an interactive start menu allowing the player to choose between `Human vs AI` and `Human vs Human` modes, select player side (`White`, `Black`, or `Random`) when `Human vs AI` is active, and start a fresh game session.

#### Scenario: Starting Human vs Human bypasses AI checkpoint requirement
- **WHEN** the player selects `Human vs Human` and activates `Start Game`
- **THEN** the UI transitions into an active local two-player game from the standard starting position even if no AI model checkpoint exists on disk

#### Scenario: Random color selection resolves to White or Black
- **WHEN** the player selects `Human vs AI` with `Random` side and starts a game with a valid AI checkpoint present
- **THEN** the session assigns the human strictly to either White or Black and assigns the AI opponent to the opposite color

### Requirement: Missing AI checkpoint guardrail
When the player attempts to start a `Human vs AI` game and the model checkpoint file for the chosen level is missing or unreadable, the UI SHALL remain on the start menu and display an actionable error message naming the file without crashing the application. The notice SHALL clear when the player chooses another level.

#### Scenario: Missing checkpoint keeps menu responsive
- **WHEN** the configured checkpoint path does not exist and the player clicks `Start Game` in `Human vs AI` mode
- **THEN** the start menu displays a missing-checkpoint notice and continues accepting mode changes or `Human vs Human` game start

#### Scenario: Only one level is unavailable
- **WHEN** levels are configured with different model files, and the `Club` file is missing while the `Casual` one exists
- **THEN** starting `Club` shows a notice naming the missing file, and choosing `Casual` clears the notice and starts normally

### Requirement: Return-to-menu navigation
During an active or completed game, pressing the `Escape` key SHALL cancel any pending AI turn computation, discard the active session cleanly, and return the window to the start menu.

#### Scenario: Escape returns to start menu from mid-game
- **WHEN** the player presses `Escape` during an active match
- **THEN** the UI transitions back to the start menu and starting a subsequent game begins from a clean initial board state

### Requirement: Human-perspective board orientation
When the human player is assigned Black in `Human vs AI` mode, the UI SHALL render rank `1` at the top and rank `8` (file `h` on the left, file `a` on the right—180-degree visual board flip) so Black's home pieces appear at the bottom, and SHALL map mouse clicks and square highlights consistently through the same orientation transform. The orientation SHALL NOT change during a `Human vs AI` game.

#### Scenario: Clicking bottom-right square as Black selects a8 rook
- **WHEN** the human is playing Black in `Human vs AI` mode and clicks the bottom-right board square `(screen row 7, screen col 7)` in the initial position
- **THEN** the UI maps the click to logical board coordinates `(row 0, col 0)` (`a8`, Black's queenside rook)

### Requirement: Two-player board orientation
In `Human vs Human` mode, the UI SHALL draw the board from the side of the player to move, turning it after every move and undo but not when a piece is selected, and SHALL map mouse clicks and square highlights through that same orientation.

#### Scenario: Two-player board turns to face the player to move
- **WHEN** White completes a move in `Human vs Human` mode
- **THEN** the board is drawn from Black's side and clicks map through that orientation, until Black moves or the move is undone

### Requirement: AI difficulty levels
When `Human vs AI` is selected, the start menu SHALL offer the levels `Casual`, `Club` and `Expert`, selectable by mouse and keyboard, with `Casual` preselected. The chosen level SHALL determine the model and the amount of search used for that game, and SHALL stay selected when the player returns to the menu.

#### Scenario: Levels play with different settings
- **WHEN** the player starts a game at `Casual`, returns to the menu, and starts another at `Expert`
- **THEN** the first game plays without search and the second uses the Expert level's model and search budget

#### Scenario: Levels are hidden for two players
- **WHEN** the player selects `Human vs Human`
- **THEN** the level choice is neither shown nor reachable with the keyboard

### Requirement: Command-line overrides
When a checkpoint or simulation budget is given on the command line, the game SHALL use that value instead of the chosen level's own, for every level.

#### Scenario: Checkpoint override
- **WHEN** the game starts with a checkpoint option and the player picks any level
- **THEN** that checkpoint plays, with the search budget of the chosen level
