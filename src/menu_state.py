"""Start-menu state, menu layout, and board-orientation helpers shared by input and drawing."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, StrEnum, auto
import random
from typing import Optional

import pygame as p

from src.ai.levels import Level
from src.constants import GameConstants, Player


class AppScreen(Enum):
    """Top-level UI scene."""

    MENU = auto()
    PLAYING = auto()


class GameMode(StrEnum):
    HUMAN_VS_AI = "Human vs AI"
    HUMAN_VS_HUMAN = "Human vs Human"


class SideChoice(StrEnum):
    WHITE = "White"
    BLACK = "Black"
    RANDOM = "Random"


class MenuRow(Enum):
    """Menu rows in top-to-bottom order; one of them holds the keyboard focus."""

    MODE = auto()
    SIDE = auto()
    LEVEL = auto()
    START = auto()


def logical_to_screen(row: int, col: int, flip_board: bool) -> tuple[int, int]:
    """Map a board square to the screen square it is drawn on."""
    return (7 - row, 7 - col) if flip_board else (row, col)


def screen_to_logical(s_row: int, s_col: int, flip_board: bool) -> tuple[int, int]:
    """Map a clicked screen square to its board square."""
    return (7 - s_row, 7 - s_col) if flip_board else (s_row, s_col)


@dataclass(frozen=True)
class MenuButton:
    """One clickable menu option; ``value`` is ``None`` for the start button."""

    row: MenuRow
    value: GameMode | SideChoice | Level | None
    label: str
    rect: p.Rect


_BUTTON_HEIGHT = 44
_BUTTON_GAP = 12
_ROW_WIDTH = 420
_ROW_TOPS = {MenuRow.MODE: 104, MenuRow.SIDE: 180, MenuRow.LEVEL: 256, MenuRow.START: 318}


def _row_buttons(row: MenuRow, options: list) -> list[MenuButton]:
    width = (_ROW_WIDTH - _BUTTON_GAP * (len(options) - 1)) // len(options)
    left = (int(GameConstants.WIDTH) - _ROW_WIDTH) // 2
    return [
        MenuButton(
            row=row,
            value=value,
            label=label,
            rect=p.Rect(left + i * (width + _BUTTON_GAP), _ROW_TOPS[row], width, _BUTTON_HEIGHT),
        )
        for i, (value, label) in enumerate(options)
    ]


@dataclass
class MenuState:
    """Current menu selections, keyboard focus, and the notice shown under the buttons."""

    mode: GameMode = GameMode.HUMAN_VS_AI
    side_choice: SideChoice = SideChoice.WHITE
    level: Level = Level.CASUAL
    error_message: Optional[str] = None
    focus: MenuRow = MenuRow.MODE

    def rows(self) -> list[MenuRow]:
        """Rows that are currently usable: side and level only matter against the AI."""
        if self.mode == GameMode.HUMAN_VS_AI:
            return list(MenuRow)
        return [MenuRow.MODE, MenuRow.START]

    def buttons(self) -> list[MenuButton]:
        """Visible buttons; used for both drawing and hit-testing."""
        options = {
            MenuRow.MODE: [(mode, mode.value) for mode in GameMode],
            MenuRow.SIDE: [(side, side.value) for side in SideChoice],
            MenuRow.LEVEL: [(level, level.value) for level in Level],
            MenuRow.START: [(None, "Start Game")],
        }
        return [button for row in self.rows() for button in _row_buttons(row, options[row])]

    def is_selected(self, button: MenuButton) -> bool:
        return button.value is not None and button.value in (
            self.mode, self.side_choice, self.level
        )

    def handle_event(self, e: p.event.Event) -> bool:
        """Apply a mouse or keyboard event; return ``True`` when a game should start."""
        if e.type == p.MOUSEBUTTONDOWN and getattr(e, "button", 1) == 1:
            for button in self.buttons():
                if button.rect.collidepoint(e.pos):
                    self.focus = button.row
                    if button.row == MenuRow.START:
                        return True
                    self._select(button.value)
                    break
        elif e.type == p.KEYDOWN:
            if e.key in (p.K_RETURN, p.K_KP_ENTER):
                return True
            if e.key in (p.K_UP, p.K_DOWN):
                rows = self.rows()
                step = 1 if e.key == p.K_DOWN else -1
                self.focus = rows[(rows.index(self.focus) + step) % len(rows)]
            elif e.key in (p.K_LEFT, p.K_RIGHT) and self.focus != MenuRow.START:
                current: GameMode | SideChoice | Level = {
                    MenuRow.MODE: self.mode,
                    MenuRow.SIDE: self.side_choice,
                    MenuRow.LEVEL: self.level,
                }[self.focus]
                values = list(type(current))
                step = 1 if e.key == p.K_RIGHT else -1
                self._select(values[(values.index(current) + step) % len(values)])
        return False

    def _select(self, value: GameMode | SideChoice | Level) -> None:
        if isinstance(value, SideChoice):
            self.side_choice = value
            return
        if value not in (self.mode, self.level):
            self.error_message = None  # The notice was about the other mode or level.
        if isinstance(value, Level):
            self.level = value
        else:
            self.mode = value

    def resolve_human_color(self, rng: random.Random | None = None) -> Player | None:
        """Return the human's color against the AI, or ``None`` for a two-player game."""
        if self.mode == GameMode.HUMAN_VS_HUMAN:
            return None
        if self.side_choice == SideChoice.RANDOM:
            return (rng or random).choice([Player.WHITE, Player.BLACK])
        return Player.WHITE if self.side_choice == SideChoice.WHITE else Player.BLACK
