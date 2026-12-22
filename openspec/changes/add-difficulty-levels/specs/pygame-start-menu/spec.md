# Spec Delta

## ADDED Requirements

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

## MODIFIED Requirements

### Requirement: Missing AI checkpoint guardrail
When the player attempts to start a `Human vs AI` game and the model checkpoint file for the chosen level is missing or unreadable, the UI SHALL remain on the start menu and display an actionable error message naming the file without crashing the application. The notice SHALL clear when the player chooses another level.

#### Scenario: Missing checkpoint keeps menu responsive
- **WHEN** the configured checkpoint path does not exist and the player clicks `Start Game` in `Human vs AI` mode
- **THEN** the start menu displays a missing-checkpoint notice and continues accepting mode changes or `Human vs Human` game start

#### Scenario: Only one level is unavailable
- **WHEN** levels are configured with different model files, and the `Club` file is missing while the `Casual` one exists
- **THEN** starting `Club` shows a notice naming the missing file, and choosing `Casual` clears the notice and starts normally
