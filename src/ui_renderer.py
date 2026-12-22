import pygame as p
from src.constants import GameConstants, UIConstants
from src.menu_state import MenuState, logical_to_screen

LAST_MOVE_COLOR = "gold"
SELECTED_COLOR = "red"


class UIRenderer:
    """
    Handles all graphical rendering for the chess game.
    
    This class is responsible for drawing the game board, pieces, highlighting selected squares,
    showing game state messages, and handling the pawn promotion dialog.
    
    Attributes:
        screen: The pygame surface object representing the game window
    """
    
    def __init__(self, screen):
        """
        Initialize the renderer with a pygame screen surface.
        
        Args:
            screen: The pygame surface to render on
        """
        self.screen = screen
        
    def draw_game_state(self, gs, sq_selected, flip_board=False, ai_thinking=False, ai_error=None):
        """
        Render the complete game state including board, pieces, and status messages.
        
        Args:
            gs: Current GameState object containing board state and game conditions
            sq_selected: Tuple of (row, col) for the currently selected square, or empty tuple
            flip_board: Draw the board from Black's side
            ai_thinking: Show the "AI thinking..." indicator
            ai_error: Message of a failed AI move, or None
        """
        self.draw_board()  # draw squares on the board
        if gs.moveLog:
            last_move = gs.moveLog[-1]
            for square in ((last_move.startRow, last_move.startCol),
                           (last_move.endRow, last_move.endCol)):
                self.highlight_square(square, flip_board, LAST_MOVE_COLOR)
        if sq_selected != ():  # if a square is selected
            self.highlight_square(sq_selected, flip_board)
        self.draw_pieces(gs.board, flip_board)  # draw pieces on top of those squares
        
        # Draw game state messages after everything else
        if gs.checkmate:
            text = f"Checkmate! {'Black' if gs.whiteToMove else 'White'} wins!"
            self.draw_text(text)
        elif gs.stalemate:
            self.draw_text("Stalemate!")
        elif getattr(gs, "draw", False):
            draw_messages = {
                "fifty-move-rule": "Draw by 50-move rule!",
                "threefold-repetition": "Draw by threefold repetition!",
                "insufficient-material": "Draw by insufficient material!",
                "stalemate": "Stalemate!",
            }
            self.draw_text(draw_messages.get(gs.drawReason, "Draw!"))
        elif gs.in_check:
            text = f"{'White' if gs.whiteToMove else 'Black'} is in check!"
            self.draw_text(text)

        if ai_error:
            self.draw_status(
                self._wrap_text(f"AI move failed: {ai_error}", p.font.Font(None, 22), 440, 3)
                + ["Press Z to take back / retry, Esc for the menu"],
                "darkred",
            )
        elif ai_thinking:
            self.draw_status(["AI thinking..."], "black")

    def draw_status(self, lines, background):
        """Draw a small translucent banner with the given lines at the top of the board."""
        surfaces = [p.font.Font(None, 22).render(line, True, p.Color("white")) for line in lines]
        line_height = surfaces[0].get_height() + 2
        banner = p.Surface((max(s.get_width() for s in surfaces) + 20,
                            line_height * len(surfaces) + 6), p.SRCALPHA)
        color = p.Color(background)
        color.a = 200
        p.draw.rect(banner, color, banner.get_rect(), border_radius=8)
        for i, surface in enumerate(surfaces):
            banner.blit(surface, surface.get_rect(centerx=banner.get_width() // 2,
                                                  top=4 + i * line_height))
        self.screen.blit(banner, banner.get_rect(midtop=(int(GameConstants.WIDTH) // 2, 4)))

    @staticmethod
    def _wrap_text(text, font, max_width, max_lines):
        """Wrap text to a pixel width, splitting long words (paths) and cutting extra lines."""
        lines = [""]
        for word in text.split():
            candidate = f"{lines[-1]} {word}".strip()
            if font.size(candidate)[0] <= max_width:
                lines[-1] = candidate
                continue
            if lines[-1]:
                lines.append("")
            for char in word:
                if font.size(lines[-1] + char)[0] > max_width:
                    lines.append("")
                lines[-1] += char
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            while font.size(lines[-1] + "...")[0] > max_width:
                lines[-1] = lines[-1][:-1]
            lines[-1] += "..."
        return lines

    def draw_start_menu(self, menu_state: MenuState, status=None):
        """
        Draw the start menu.

        Args:
            menu_state: Current selections, keyboard focus, and error notice
            status: Neutral progress message shown instead of the error notice
        """
        center_x = int(GameConstants.WIDTH) // 2
        self.screen.fill(p.Color("gray95"))

        def draw_label(text, size, color, **anchor):
            surface = p.font.Font(None, size).render(text, True, p.Color(color))
            self.screen.blit(surface, surface.get_rect(**anchor))

        draw_label("Chess", 64, "black", center=(center_x, 44))
        labelled_rows = {"MODE": "Game mode", "SIDE": "Play as", "LEVEL": "Level"}
        for button in menu_state.buttons():
            label = labelled_rows.pop(button.row.name, None)
            if label:
                draw_label(label, 24, "gray30", bottomleft=(button.rect.left, button.rect.top - 6))
            is_start = button.value is None
            if is_start:
                fill, text_color = "darkgreen", "white"
            elif menu_state.is_selected(button):
                fill, text_color = "gray25", "white"
            else:
                fill, text_color = "white", "black"
            p.draw.rect(self.screen, p.Color(fill), button.rect, border_radius=6)
            p.draw.rect(self.screen, p.Color("gray50"), button.rect, 1, border_radius=6)
            draw_label(button.label, 28, text_color, center=button.rect.center)
            # Keyboard focus sits on the option that Left/Right would change.
            if button.row == menu_state.focus and (is_start or menu_state.is_selected(button)):
                p.draw.rect(self.screen, p.Color("orange"), button.rect.inflate(8, 8), 3,
                            border_radius=9)

        notice = status or menu_state.error_message
        if notice:
            lines = self._wrap_text(notice, p.font.Font(None, 24), 440, 5)
            for i, line in enumerate(lines):
                draw_label(line, 24, "gray30" if status else "darkred",
                           midtop=(center_x, 374 + i * 21))
        draw_label("Arrow keys: choose    Enter: start    In game: Z undo, Esc menu", 20, "gray40",
                   midbottom=(center_x, int(GameConstants.HEIGHT) - 12))

    def highlight_square(self, square, flip_board=False, color=SELECTED_COLOR):
        """
        Highlight a square with a colored border and semi-transparent overlay.
        
        Args:
            square: Tuple of (row, col) board coordinates of the square to highlight
            flip_board: Whether the board is drawn from Black's side
            color: Pygame color name
        """
        if square != ():  # if square is selected
            row, col = logical_to_screen(*square, flip_board)
            s = p.Surface((int(GameConstants.SQ_SIZE), int(GameConstants.SQ_SIZE)))
            s.set_alpha(UIConstants.TRANSPARENCY_ALPHA)
            s.fill(p.Color(color))
            self.screen.blit(s, (col * int(GameConstants.SQ_SIZE), row * int(GameConstants.SQ_SIZE)))
            # Draw border
            p.draw.rect(self.screen, p.Color(color), 
                       p.Rect(col * int(GameConstants.SQ_SIZE), row * int(GameConstants.SQ_SIZE), 
                             int(GameConstants.SQ_SIZE), int(GameConstants.SQ_SIZE)), 
                       UIConstants.BORDER_WIDTH)

    def draw_board(self):
        """
        Draw the chess board squares in alternating colors.
        Creates a standard 8x8 checkerboard pattern where the top-left square is light.
        """
        colors = [p.Color("white"), p.Color("gray")]
        for r in range(int(GameConstants.DIMENSION)):
            for c in range(int(GameConstants.DIMENSION)):
                color = colors[((r + c) % 2)]
                p.draw.rect(
                    self.screen, color, 
                    p.Rect(c * int(GameConstants.SQ_SIZE), r * int(GameConstants.SQ_SIZE), 
                          int(GameConstants.SQ_SIZE), int(GameConstants.SQ_SIZE))
                )

    def draw_pieces(self, board, flip_board=False):
        """
        Draw chess pieces on the board using their corresponding images.
        
        Args:
            board: 2D list representing the current board state with piece positions
            flip_board: Whether the board is drawn from Black's side
        """
        from src.resource_manager import IMAGES
        for r in range(int(GameConstants.DIMENSION)):
            for c in range(int(GameConstants.DIMENSION)):
                piece = board[r][c]
                if piece != "--":  # not empty square
                    s_row, s_col = logical_to_screen(r, c, flip_board)
                    self.screen.blit(
                        IMAGES[piece], 
                        p.Rect(s_col * int(GameConstants.SQ_SIZE), s_row * int(GameConstants.SQ_SIZE), 
                              int(GameConstants.SQ_SIZE), int(GameConstants.SQ_SIZE))
                    )

    def draw_text(self, text):
        """
        Draw text centered on the screen, used for game state messages.
        
        Args:
            text: The message to display
        """
        font = p.font.Font(None, 36)
        text_surface = font.render(text, True, p.Color('black'))
        text_rect = text_surface.get_rect()
        text_rect.center = (int(GameConstants.WIDTH) // 2, int(GameConstants.HEIGHT) // 2)
        self.screen.blit(text_surface, text_rect)

    def show_promotion_dialog(self, is_white_turn):
        """
        Show a dialog for selecting a piece during pawn promotion.
        
        Displays a dialog with available pieces (Queen, Rook, Bishop, Knight)
        and waits for the player to make a selection.
        
        Args:
            is_white_turn: Boolean indicating if it's white's turn to promote
            
        Returns:
            str: The identifier of the selected piece (e.g., 'wQ' for white queen), or None
            if the player pressed Escape or closed the window. That event is put back on the
            queue for the main loop to act on.
        """
        from src.resource_manager import IMAGES
        dialog_width = int(GameConstants.SQ_SIZE) * UIConstants.PROMOTION_DIALOG_WIDTH_SQUARES
        dialog_height = int(GameConstants.SQ_SIZE) * UIConstants.PROMOTION_DIALOG_HEIGHT_SQUARES
        dialog_x = (int(GameConstants.WIDTH) - dialog_width) // 2
        dialog_y = (int(GameConstants.HEIGHT) - dialog_height) // 2
        
        # Draw dialog background
        dialog_surface = p.Surface((dialog_width, dialog_height))
        dialog_surface.fill(p.Color('white'))
        p.draw.rect(dialog_surface, p.Color('black'), 
                   p.Rect(0, 0, dialog_width, dialog_height), UIConstants.BORDER_WIDTH)
        
        # Available pieces for promotion
        color_prefix = 'w' if is_white_turn else 'b'
        pieces = ['Q', 'R', 'B', 'N']
        piece_rects = []
        
        # Draw piece options
        for i, piece in enumerate(pieces):
            piece_img = IMAGES[color_prefix + piece]
            x = i * int(GameConstants.SQ_SIZE)
            piece_rects.append(p.Rect(dialog_x + x, dialog_y, 
                                    int(GameConstants.SQ_SIZE), int(GameConstants.SQ_SIZE)))
            dialog_surface.blit(piece_img, (x, 0))
        
        self.screen.blit(dialog_surface, (dialog_x, dialog_y))
        p.display.flip()
        
        # Wait for user selection, one event at a time so none are dropped on return
        while True:
            e = p.event.wait()
            if e.type == p.QUIT or (e.type == p.KEYDOWN and e.key == p.K_ESCAPE):
                p.event.post(e)
                return None
            if e.type == p.MOUSEBUTTONDOWN and getattr(e, "button", 1) == 1:
                for i, rect in enumerate(piece_rects):
                    if rect.collidepoint(e.pos):
                        return color_prefix + pieces[i]
