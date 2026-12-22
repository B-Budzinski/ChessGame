"""The AI difficulty levels offered in the start menu."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class Level(StrEnum):
    CASUAL = "Casual"
    CLUB = "Club"
    EXPERT = "Expert"


@dataclass(frozen=True)
class LevelSettings:
    """How a level plays; more ``simulations`` make it stronger but slower."""

    checkpoint: Path
    simulations: int
    temperature: float = 0.5


_LICHESS_1000_1500 = Path("checkpoints/lichess-1000-1500/best.pt")

# Measured strengths are in docs/models.md.
LEVELS: dict[Level, LevelSettings] = {
    Level.CASUAL: LevelSettings(_LICHESS_1000_1500, simulations=0),
    Level.CLUB: LevelSettings(_LICHESS_1000_1500, simulations=50),
    Level.EXPERT: LevelSettings(_LICHESS_1000_1500, simulations=200),
}
