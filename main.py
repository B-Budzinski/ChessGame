"""
Chess Game Main Module

This is the main driver module responsible for:
- Initializing the game window and resources
- Showing the start menu and switching between it and the game
- Handling user input (mouse clicks and keyboard commands)
- Managing the game loop and state updates
- Coordinating between UI rendering and game logic
"""

import argparse
import logging as log
import math
from pathlib import Path

import pygame as p
import src.game_engine as game_engine
from src.ai.game_controller import (
    AIGameController,
    CheckpointError,
)
from src.constants import GameConstants, Player, Square
from src.menu_state import AppScreen, MenuState, screen_to_logical
from src.ui_renderer import UIRenderer
from src.resource_manager import ResourceManager

# Configure logging to both file and console
log.basicConfig(
    level=log.DEBUG,
    format="%(name)s - %(levelname)s - %(asctime)s - %(message)s",
    datefmt="%Y-%m-%d  %H:%M:%S",
    handlers=[
        log.FileHandler("app.log", mode="a"),
        log.StreamHandler()  # This will output logs to console
    ]
)

def log_played_move(gs, move):
    """Log the move just played in ``gs``, and how the game ended if it did."""
    player = "Black" if gs.whiteToMove else "White"
    log.info(f"{player} played {move.getChessNotation()}")
    if gs.checkmate:
        log.info(f"Checkmate! {player} wins!")
    elif gs.draw:
        log.info(f"Game drawn: {gs.drawReason}")


def handle_event(e, gs, ui_renderer, sqSelected, playerClicks, flip_board=False, controller=None):
    """Process a single in-game Pygame event and return (running, sqSelected, playerClicks).

    ``flip_board`` maps clicks for a board drawn from Black's side. ``controller`` blocks
    clicks on the AI's turn and decides how many plies an undo takes back.
    """
    running = True
    if e.type == p.QUIT:
        log.info("Game terminated by user")
        running = False

    # Mouse input handling
    elif e.type == p.MOUSEBUTTONDOWN:
        if getattr(e, "button", 1) != 1:  # only the left button plays; the wheel is a button too
            return running, sqSelected, playerClicks
        if gs.checkmate or gs.stalemate or gs.draw:
            log.debug("Ignoring mouse click in terminal game state")
            return running, (), []
        if controller is not None and controller.is_ai_turn(gs):
            log.debug("Ignoring mouse click during the AI's turn")
            return running, (), []

        location = getattr(e, "pos", None) or p.mouse.get_pos()  # (x,y) location of mouse
        col = location[0] // int(GameConstants.SQ_SIZE)
        row = location[1] // int(GameConstants.SQ_SIZE)
        row, col = screen_to_logical(row, col, flip_board)

        if sqSelected == (row, col):  # user clicked same square twice
            log.debug(f"Square deselected at position: ({row}, {col})")
            sqSelected = ()  # deselect
            playerClicks = []  # clear player clicks
        else:
            sqSelected = (row, col)
            playerClicks.append(sqSelected)
            log.debug(f"Square selected at position: ({row}, {col})")

        # Process move after second click
        if len(playerClicks) == 2:
            move = game_engine.Move(playerClicks[0], playerClicks[1], gs)
            log.debug(f"Attempting move from {playerClicks[0]} to {playerClicks[1]}")

            gs.checkMoveValidity(move)
            if move.valid:
                if move.isPawnPromotion:
                    promoted_piece = ui_renderer.show_promotion_dialog(gs.whiteToMove)
                    if promoted_piece is None:  # dialog dismissed: don't play the move
                        return running, (), []
                    move.promotedPiece = getattr(Square, promoted_piece)
                gs.makeMove(move)
                log_played_move(gs, move)
                sqSelected = ()  # reset user clicks
                playerClicks = []
            else:
                log.warning(f"Invalid move attempted from {playerClicks[0]} to {playerClicks[1]}")
                sqSelected = ()  # reset user clicks
                playerClicks = []
                move.valid = True  # reset validity flag

    # Keyboard input handling
    elif e.type == p.KEYDOWN:
        if e.key == p.K_z:  # undo move on 'z' key press
            log.debug("Undo move requested")
            if controller is not None:
                controller.undo(gs)
            else:
                gs.undoMove()
            sqSelected = ()
            playerClicks = []

    return running, sqSelected, playerClicks


class ChessApp:
    """Owns the window, the current screen (menu or game), and the live game state."""

    def __init__(self, screen, controller):
        self.controller = controller
        self.ui_renderer = UIRenderer(screen)
        self.menu = MenuState()
        self.screen = AppScreen.MENU
        self.running = True
        self._reset_board()

    def _reset_board(self):
        self.gs = game_engine.GameState()
        self.sqSelected = ()  # selected square in board coordinates (row, col)
        self.playerClicks = []  # clicks forming a move, e.g. [(6,4), (4,4)]

    @property
    def flip_board(self):
        """Face the human against the AI, and whoever is to move in a two-player game."""
        human_color = self.controller.human_color
        if human_color is None:
            return not self.gs.whiteToMove
        return human_color == Player.BLACK

    def start_game(self):
        """Start the game configured in the menu, or stay there if the AI is unavailable."""
        human_color = self.menu.resolve_human_color()
        if human_color is not None and not self.controller.is_loaded(self.menu.level):
            self.ui_renderer.draw_start_menu(self.menu, status="Loading AI model...")
            p.display.flip()
            try:
                self.controller.load(self.menu.level)
            except CheckpointError as exc:
                self.menu.error_message = str(exc)
                return
            finally:
                # Loading blocks briefly; don't replay impatient clicks onto the board.
                p.event.clear(p.MOUSEBUTTONDOWN)
        self.menu.error_message = None
        self._reset_board()
        self.controller.start_game(human_color, self.menu.level)
        self.screen = AppScreen.PLAYING
        level = "" if human_color is None else f", level: {self.menu.level}"
        log.info(f"Starting new chess game: {self.menu.mode}, human color: {human_color}{level}")

    def return_to_menu(self):
        log.info("Returning to the start menu")
        self.controller.cancel()
        self._reset_board()
        self.screen = AppScreen.MENU

    def handle_event(self, e):
        if e.type == p.QUIT:
            log.info("Game terminated by user")
            self.running = False
        elif self.screen == AppScreen.MENU:
            if self.menu.handle_event(e):
                self.start_game()
        elif e.type == p.KEYDOWN and e.key == p.K_ESCAPE:
            self.return_to_menu()
        else:
            _, self.sqSelected, self.playerClicks = handle_event(
                e, self.gs, self.ui_renderer, self.sqSelected, self.playerClicks,
                flip_board=self.flip_board, controller=self.controller,
            )

    def tick(self):
        """Run one frame: handle pending events, advance the AI, and redraw."""
        for e in p.event.get():
            self.handle_event(e)
            if not self.running:
                return
        if self.screen == AppScreen.PLAYING:
            ai_move = self.controller.update(self.gs)
            if ai_move is not None:
                log_played_move(self.gs, ai_move)
            self.ui_renderer.draw_game_state(
                self.gs,
                self.sqSelected,
                flip_board=self.flip_board,
                ai_thinking=self.controller.thinking,
                ai_error=self.controller.error,
            )
        else:
            self.ui_renderer.draw_start_menu(self.menu)
        p.display.flip()


def _temperature(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {text}")
    return value


def _simulations(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text}")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Play chess against a friend or the AI.")
    parser.add_argument("--checkpoint", type=Path,
                        help="AI model checkpoint for every level (default: the level's own)")
    parser.add_argument("--temperature", type=_temperature,
                        help="AI move variety for every level; 0 always plays its top move "
                             "(default: the level's own)")
    parser.add_argument("--simulations", type=_simulations,
                        help="positions the AI looks ahead per move, for every level; more is "
                             "stronger but slower, 0 plays on intuition and only looks for a "
                             "checkmate in one move (default: the level's own)")
    return parser.parse_args(argv)


def main(argv=None):
    """Parse command-line options, open the window, and run the menu/game loop."""
    args = parse_args(argv)
    p.init()
    controller = AIGameController(
        args.checkpoint, temperature=args.temperature, simulations=args.simulations
    )
    try:
        screen = p.display.set_mode((int(GameConstants.WIDTH), int(GameConstants.HEIGHT)))
        p.display.set_caption("Chess")
        ResourceManager.load_images()
        clock = p.time.Clock()
        app = ChessApp(screen, controller)
        while app.running:
            app.tick()
            clock.tick(int(GameConstants.MAX_FPS))
    finally:
        controller.shutdown()
        p.quit()

if __name__ == "__main__":
    main()
