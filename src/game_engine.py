"""
This module is responsible for storing and managing the current state of a chess game,
including move validation, game state updates, and special move handling.
"""
import logging as log
from typing import Optional, List, Tuple
from src.constants import Square, Player, PieceType
from src.move_validation import MoveValidatorFactory
from src.moves import Move

class CastlingRights:
    def __init__(
        self,
        wks: bool = True,
        wqs: bool = True,
        bks: bool = True,
        bqs: bool = True,
    ):
        self.wks = wks
        self.wqs = wqs
        self.bks = bks
        self.bqs = bqs

    def copy(self) -> "CastlingRights":
        return CastlingRights(self.wks, self.wqs, self.bks, self.bqs)

    def to_fen(self) -> str:
        flags = (
            ("K" if self.wks else "")
            + ("Q" if self.wqs else "")
            + ("k" if self.bks else "")
            + ("q" if self.bqs else "")
        )
        return flags or "-"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CastlingRights):
            return NotImplemented
        return (self.wks, self.wqs, self.bks, self.bqs) == (
            other.wks,
            other.wqs,
            other.bks,
            other.bqs,
        )

class GameState:
    """
    Represents the current state of a chess game, including the board position,
    move history, and special conditions like castling rights and en-passant possibilities.
    """
    FEN_TO_SQUARE = {
        "P": Square.wp,
        "N": Square.wN,
        "B": Square.wB,
        "R": Square.wR,
        "Q": Square.wQ,
        "K": Square.wK,
        "p": Square.bp,
        "n": Square.bN,
        "b": Square.bB,
        "r": Square.bR,
        "q": Square.bQ,
        "k": Square.bK,
    }
    SQUARE_TO_FEN = {v: k for k, v in FEN_TO_SQUARE.items()}

    def __init__(self):
        # Board initialization
        self.board = [
            [Square.bR, Square.bN, Square.bB, Square.bQ, 
             Square.bK, Square.bB, Square.bN, Square.bR],
            [Square.bp] * 8,
            [Square.EMPTY] * 8,
            [Square.EMPTY] * 8,
            [Square.EMPTY] * 8,
            [Square.EMPTY] * 8,
            [Square.wp] * 8,
            [Square.wR, Square.wN, Square.wB, Square.wQ, 
             Square.wK, Square.wB, Square.wN, Square.wR],
        ]
        
        # Game state flags
        self.whiteToMove: bool = True
        self.moveLog: List[Move] = []
        self.enPassantPossible: Tuple[int, int] = ()
        self.castlingRights = CastlingRights()
        self.halfmoveClock: int = 0
        self.fullmoveNumber: int = 1
        
        # Game status flags
        self.in_check: bool = False
        self.checkmate: bool = False
        self.stalemate: bool = False
        self.draw: bool = False
        self.drawReason: Optional[str] = None
        self.positionCounts: dict[tuple, int] = {}
        self.positionCounts[self._get_repetition_key()] = 1
        
        log.info("New game state initialized")

    @classmethod
    def from_fen(cls, fen: str) -> "GameState":
        """Create a playable GameState from a valid six-field FEN string."""
        parts = fen.strip().split()
        if len(parts) != 6:
            raise ValueError(f"Expected 6 FEN fields, got {len(parts)}: {fen!r}")

        placement, active_color, castling_str, ep_str, halfmove_str, fullmove_str = parts

        ranks = placement.split("/")
        if len(ranks) != 8:
            raise ValueError(f"Invalid FEN piece placement (expected 8 ranks): {placement!r}")

        board: List[List[Square]] = []
        for rank_str in ranks:
            row: List[Square] = []
            for ch in rank_str:
                if ch.isdigit():
                    empty_count = int(ch)
                    if not (1 <= empty_count <= 8):
                        raise ValueError(f"Invalid empty count {ch!r} in FEN: {fen!r}")
                    row.extend([Square.EMPTY] * empty_count)
                elif ch in cls.FEN_TO_SQUARE:
                    row.append(cls.FEN_TO_SQUARE[ch])
                else:
                    raise ValueError(f"Invalid piece character {ch!r} in FEN: {fen!r}")
            if len(row) != 8:
                raise ValueError(f"Invalid rank width ({len(row)}) in FEN: {rank_str!r}")
            board.append(row)

        if active_color not in ("w", "b"):
            raise ValueError(f"Invalid active color {active_color!r} in FEN: {fen!r}")

        if castling_str != "-":
            if not castling_str or any(c not in "KQkq" for c in castling_str) or len(set(castling_str)) != len(castling_str):
                raise ValueError(f"Invalid castling field {castling_str!r} in FEN: {fen!r}")

        if ep_str == "-":
            ep_possible: Tuple[int, int] = ()
        else:
            if len(ep_str) != 2 or ep_str[0] not in Move.filesToCols or ep_str[1] not in Move.ranksToRows:
                raise ValueError(f"Invalid en-passant square {ep_str!r} in FEN: {fen!r}")
            ep_possible = (Move.ranksToRows[ep_str[1]], Move.filesToCols[ep_str[0]])

        try:
            halfmove_clock = int(halfmove_str)
            fullmove_number = int(fullmove_str)
        except ValueError as exc:
            raise ValueError(f"Invalid clock fields in FEN: {fen!r}") from exc

        if halfmove_clock < 0 or fullmove_number < 1:
            raise ValueError(f"Out-of-range clock fields in FEN: {fen!r}")

        gs = cls.__new__(cls)
        gs.board = board
        gs.whiteToMove = active_color == "w"
        gs.moveLog = []
        gs.enPassantPossible = ep_possible
        gs.castlingRights = CastlingRights(
            wks="K" in castling_str,
            wqs="Q" in castling_str,
            bks="k" in castling_str,
            bqs="q" in castling_str,
        )
        gs.halfmoveClock = halfmove_clock
        gs.fullmoveNumber = fullmove_number
        gs.in_check = False
        gs.checkmate = False
        gs.stalemate = False
        gs.draw = False
        gs.drawReason = None
        gs.positionCounts = {}
        gs.positionCounts[gs._get_repetition_key()] = 1
        gs.update_game_state()
        return gs

    def to_fen(self) -> str:
        """Export the current game state as a standard six-field FEN string."""
        rank_strings: List[str] = []
        for row in self.board:
            rank_chars: List[str] = []
            empty_run = 0
            for sq in row:
                if sq == Square.EMPTY:
                    empty_run += 1
                else:
                    if empty_run:
                        rank_chars.append(str(empty_run))
                        empty_run = 0
                    rank_chars.append(self.SQUARE_TO_FEN[sq])
            if empty_run:
                rank_chars.append(str(empty_run))
            rank_strings.append("".join(rank_chars))
        placement = "/".join(rank_strings)

        active_color = "w" if self.whiteToMove else "b"

        castling_str = self.castlingRights.to_fen()

        if self.enPassantPossible:
            ep_r, ep_c = self.enPassantPossible
            ep_str = Move.colsToFiles[ep_c] + Move.rowsToRanks[ep_r]
        else:
            ep_str = "-"

        return f"{placement} {active_color} {castling_str} {ep_str} {self.halfmoveClock} {self.fullmoveNumber}"

    # Position and attack validation methods
    def is_square_under_attack(self, row: int, col: int, by_white: bool) -> bool:
        """Check if a square is under attack by any opponent piece using outward geometry."""
        # 1. Pawn capture diagonals
        pawn_row = row + 1 if by_white else row - 1
        attacker_pawn = Square.wp if by_white else Square.bp
        if 0 <= pawn_row < 8:
            if col - 1 >= 0 and self.board[pawn_row][col - 1] == attacker_pawn:
                return True
            if col + 1 < 8 and self.board[pawn_row][col + 1] == attacker_pawn:
                return True

        # 2. Knight offsets
        attacker_knight = Square.wN if by_white else Square.bN
        for dr, dc in (
            (-2, -1), (-2, 1), (-1, -2), (-1, 2),
            (1, -2), (1, 2), (2, -1), (2, 1),
        ):
            nr, nc = row + dr, col + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and self.board[nr][nc] == attacker_knight:
                return True

        # 3. Adjacent king squares (1-step only; excludes 2-square castling offsets)
        attacker_king = Square.wK if by_white else Square.bK
        for dr, dc in (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1), (0, 1),
            (1, -1), (1, 0), (1, 1),
        ):
            nr, nc = row + dr, col + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and self.board[nr][nc] == attacker_king:
                return True

        # 4. Orthogonal rays (Rook / Queen)
        orth_attackers = (Square.wR, Square.wQ) if by_white else (Square.bR, Square.bQ)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                sq = self.board[nr][nc]
                if sq != Square.EMPTY:
                    if sq in orth_attackers:
                        return True
                    break
                nr += dr
                nc += dc

        # 5. Diagonal rays (Bishop / Queen)
        diag_attackers = (Square.wB, Square.wQ) if by_white else (Square.bB, Square.bQ)
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = row + dr, col + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                sq = self.board[nr][nc]
                if sq != Square.EMPTY:
                    if sq in diag_attackers:
                        return True
                    break
                nr += dr
                nc += dc

        return False

    def get_king_position(self) -> Optional[Tuple[int, int]]:
        """Find the current player's king position."""
        king_piece = Square.wK if self.whiteToMove else Square.bK
        for r in range(8):
            for c in range(8):
                if self.board[r][c] == king_piece:
                    return (r, c)
        return None

    def is_in_check(self) -> bool:
        """Check if the current player's king is in check."""
        king_pos = self.get_king_position()
        if king_pos:
            return self.is_square_under_attack(king_pos[0], king_pos[1], not self.whiteToMove)
        return False

    # Move validation and execution methods
    def would_move_cause_check(self, move: Move) -> bool:
        """Test if making a move would put or leave own king in check."""
        saved_cells: dict[Tuple[int, int], Square] = {}

        def set_cell(r: int, c: int, val: Square) -> None:
            if (r, c) not in saved_cells:
                saved_cells[(r, c)] = self.board[r][c]
            self.board[r][c] = val

        try:
            set_cell(move.startRow, move.startCol, Square.EMPTY)
            if move.isPawnPromotion:
                default_queen = Square.wQ if move.pieceMoved == Square.wp else Square.bQ
                placed_piece = move.promotedPiece if move.promotedPiece is not None else default_queen
                set_cell(move.endRow, move.endCol, placed_piece)
            else:
                set_cell(move.endRow, move.endCol, move.pieceMoved)

            if move.isEnPassant:
                set_cell(move.enPassantCaptureRow, move.enPassantCaptureCol, Square.EMPTY)

            if move.isCastling:
                rook_piece = Square.wR if move.pieceMoved == Square.wK else Square.bR
                set_cell(move.rookMove.startRow, move.rookMove.startCol, Square.EMPTY)
                set_cell(move.rookMove.endRow, move.rookMove.endCol, rook_piece)

            return self.is_in_check()
        finally:
            for (r, c), orig in saved_cells.items():
                self.board[r][c] = orig

    def checkMoveValidity(self, move: Move) -> None:
        """Validate a move according to piece rules and check conditions."""
        if move.pieceMoved == Square.EMPTY:
            move.valid = False
            return

        piece_color = Square(move.pieceMoved).name[0]
        if not self._is_correct_turn(piece_color):
            move.valid = False
            return

        piece_type = self._get_piece_type(move.pieceMoved)
        if not piece_type:
            move.valid = False
            return

        validator = MoveValidatorFactory.get_validator(piece_type)
        if not validator:
            log.error(f"No validator found for piece type: {piece_type}")
            move.valid = False
            return

        if not validator.validate(move):
            move.valid = False
            return

        if move.isCastling:
            if self.is_in_check():
                move.valid = False
                return
            transit_col = move.startCol + (1 if move.endCol > move.startCol else -1)
            if self.is_square_under_attack(move.startRow, transit_col, not self.whiteToMove):
                move.valid = False
                return

        move.valid = not self.would_move_cause_check(move)

    def makeMove(self, move: Move) -> None:
        """Execute a validated move and update game state."""
        if not move.valid:
            return

        # Store state for potential undo
        previous_state = self._store_previous_state()
        is_pawn_move = move.pieceMoved in (Square.wp, Square.bp)
        
        # Reset en passant possibility
        self.enPassantPossible = ()

        if move.isCastling:
            self._execute_castling_move(move)
        elif move.isEnPassant:
            self._execute_en_passant_move(move)
        else:
            self._execute_regular_move(move)

        is_capture = move.pieceCaptured != Square.EMPTY or move.isEnPassant
        if is_pawn_move or is_capture:
            self.halfmoveClock = 0
        else:
            self.halfmoveClock += 1

        if not self.whiteToMove:
            self.fullmoveNumber += 1

        # Update en passant possibility for pawn double moves
        self._update_en_passant_possibility(move)
        
        # Update castling rights
        self.updateCastlingRights(move)
        
        # Log move and update game state
        move.previousEnPassantPossible = previous_state["enPassantPossible"]
        move.previousCastlingRights = previous_state["castlingRights"]
        move.previousHalfmoveClock = previous_state["halfmoveClock"]
        move.previousFullmoveNumber = previous_state["fullmoveNumber"]
        move.previousInCheck = previous_state["in_check"]
        move.previousCheckmate = previous_state["checkmate"]
        move.previousStalemate = previous_state["stalemate"]
        move.previousDraw = previous_state["draw"]
        move.previousDrawReason = previous_state["drawReason"]
        self.swap_players()
        rep_key = self._get_repetition_key()
        self.positionCounts[rep_key] = self.positionCounts.get(rep_key, 0) + 1
        move.repetitionKey = rep_key
        self.moveLog.append(move)
        self.update_game_state()

    def undoMove(self) -> None:
        """Undo the last move and restore previous game state."""
        if not self.moveLog:
            log.warning("Attempted to undo move but no moves in log")
            return
            
        move = self.moveLog.pop()
        if hasattr(move, "repetitionKey") and move.repetitionKey in self.positionCounts:
            self.positionCounts[move.repetitionKey] -= 1
            if self.positionCounts[move.repetitionKey] <= 0:
                del self.positionCounts[move.repetitionKey]

        if move.isCastling:
            self._undo_castling_move(move)
        elif move.isEnPassant:
            self._undo_en_passant_move(move)
        else:
            self._undo_regular_move(move)

        # Restore previous state
        self.enPassantPossible = move.previousEnPassantPossible
        self.castlingRights = move.previousCastlingRights.copy()
        self.halfmoveClock = move.previousHalfmoveClock
        self.fullmoveNumber = move.previousFullmoveNumber
        self.swap_players()
        self.in_check = move.previousInCheck
        self.checkmate = move.previousCheckmate
        self.stalemate = move.previousStalemate
        self.draw = move.previousDraw
        self.drawReason = move.previousDrawReason

    # Helper methods
    def _get_piece_type(self, piece: Square) -> Optional[PieceType]:
        """Map a piece to its corresponding PieceType."""
        piece_type_map = {
            'r': PieceType.ROOK,
            'n': PieceType.KNIGHT,
            'b': PieceType.BISHOP,
            'q': PieceType.QUEEN,
            'k': PieceType.KING,
            'p': PieceType.PAWN
        }
        try:
            return piece_type_map[piece.name[1].lower()]
        except KeyError:
            log.error(f"Failed to map piece type for: {piece}")
            return None

    def _is_correct_turn(self, piece_color: str) -> bool:
        """Check if it's the correct player's turn."""
        return ((self.whiteToMove and piece_color == 'w') or 
                (not self.whiteToMove and piece_color == 'b'))

    def _store_previous_state(self) -> dict:
        """Store current state for potential undo."""
        return {
            "enPassantPossible": self.enPassantPossible,
            "castlingRights": self.castlingRights.copy(),
            "halfmoveClock": self.halfmoveClock,
            "fullmoveNumber": self.fullmoveNumber,
            "in_check": self.in_check,
            "checkmate": self.checkmate,
            "stalemate": self.stalemate,
            "draw": self.draw,
            "drawReason": self.drawReason,
        }

    def _apply_move_to_board(self, move: Move) -> None:
        """Apply a move to the board without state updates."""
        self.board[move.startRow][move.startCol] = Square.EMPTY
        if move.isPawnPromotion:
            if move.promotedPiece is None:
                move.promotedPiece = (
                    Square.wQ if move.pieceMoved == Square.wp else Square.bQ
                )
            self.board[move.endRow][move.endCol] = move.promotedPiece
        else:
            self.board[move.endRow][move.endCol] = move.pieceMoved

    def _execute_castling_move(self, move: Move) -> None:
        """Execute a castling move."""
        self.board[move.startRow][move.startCol] = Square.EMPTY
        self.board[move.endRow][move.endCol] = move.pieceMoved
        self.board[move.rookMove.startRow][move.rookMove.startCol] = Square.EMPTY
        self.board[move.rookMove.endRow][move.rookMove.endCol] = \
            Square.wR if move.pieceMoved == Square.wK else Square.bR

    def _execute_en_passant_move(self, move: Move) -> None:
        """Execute an en passant move."""
        self.board[move.startRow][move.startCol] = Square.EMPTY
        self.board[move.endRow][move.endCol] = move.pieceMoved
        self.board[move.enPassantCaptureRow][move.enPassantCaptureCol] = Square.EMPTY
        move.pieceCaptured = Square.wp if move.pieceMoved == Square.bp else Square.bp

    def _execute_regular_move(self, move: Move) -> None:
        """Execute a regular move or pawn promotion."""
        self._apply_move_to_board(move)

    def _undo_castling_move(self, move: Move) -> None:
        """Undo a castling move."""
        self.board[move.startRow][move.startCol] = move.pieceMoved
        self.board[move.endRow][move.endCol] = Square.EMPTY
        self.board[move.rookMove.startRow][move.rookMove.startCol] = \
            Square.wR if move.pieceMoved == Square.wK else Square.bR
        self.board[move.rookMove.endRow][move.rookMove.endCol] = Square.EMPTY

    def _undo_en_passant_move(self, move: Move) -> None:
        """Undo an en passant move."""
        self.board[move.startRow][move.startCol] = move.pieceMoved
        self.board[move.endRow][move.endCol] = Square.EMPTY
        self.board[move.enPassantCaptureRow][move.enPassantCaptureCol] = move.pieceCaptured

    def _undo_regular_move(self, move: Move) -> None:
        """Undo a regular move or pawn promotion."""
        self.board[move.startRow][move.startCol] = move.pieceMoved
        self.board[move.endRow][move.endCol] = move.pieceCaptured

    def _update_en_passant_possibility(self, move: Move) -> None:
        """Update en passant possibility after a pawn move."""
        if (move.pieceMoved in (Square.wp, Square.bp) and 
            abs(move.endRow - move.startRow) == 2):
            self.enPassantPossible = ((move.startRow + move.endRow) // 2, move.startCol)

    def swap_players(self) -> None:
        """Switch the active player."""
        self.whiteToMove = not self.whiteToMove
        log.debug(f"Turn changed: {'White' if self.whiteToMove else 'Black'} to move")

    def updateCastlingRights(self, move: Move) -> None:
        """Update castling rights based on piece moves and rook captures."""
        if move.pieceMoved == Square.wK:
            self.castlingRights.wks = False
            self.castlingRights.wqs = False
        elif move.pieceMoved == Square.bK:
            self.castlingRights.bks = False
            self.castlingRights.bqs = False

        self._update_rook_castling_rights(move)

    def _update_rook_castling_rights(self, move: Move) -> None:
        """Update castling rights specifically for rook moves or captures."""
        if move.pieceMoved == Square.wR and move.startRow == 7:
            if move.startCol == 0:
                self.castlingRights.wqs = False
            elif move.startCol == 7:
                self.castlingRights.wks = False
        elif move.pieceMoved == Square.bR and move.startRow == 0:
            if move.startCol == 0:
                self.castlingRights.bqs = False
            elif move.startCol == 7:
                self.castlingRights.bks = False

        # Any capture/landing on home rook corners revokes that wing's castling right
        if move.endRow == 7:
            if move.endCol == 0:
                self.castlingRights.wqs = False
            elif move.endCol == 7:
                self.castlingRights.wks = False
        elif move.endRow == 0:
            if move.endCol == 0:
                self.castlingRights.bqs = False
            elif move.endCol == 7:
                self.castlingRights.bks = False

    def _get_piece_candidate_targets(
        self, r: int, c: int, piece: Square
    ) -> List[Tuple[int, int]]:
        """Generate pseudo-legal target coordinates for a piece at (r, c)."""
        targets: List[Tuple[int, int]] = []
        piece_color = piece.name[0]
        piece_kind = piece.name[1]

        if piece_kind == "p":
            direction = -1 if piece_color == "w" else 1
            start_row = 6 if piece_color == "w" else 1
            nr = r + direction
            if 0 <= nr < 8:
                if self.board[nr][c] == Square.EMPTY:
                    targets.append((nr, c))
                    nr2 = r + 2 * direction
                    if r == start_row and 0 <= nr2 < 8 and self.board[nr2][c] == Square.EMPTY:
                        targets.append((nr2, c))
                for dc in (-1, 1):
                    nc = c + dc
                    if 0 <= nc < 8:
                        dest = self.board[nr][nc]
                        if (
                            dest != Square.EMPTY and dest.name[0] != piece_color
                        ) or self.enPassantPossible == (nr, nc):
                            targets.append((nr, nc))

        elif piece_kind == "N":
            for dr, dc in (
                (-2, -1), (-2, 1), (-1, -2), (-1, 2),
                (1, -2), (1, 2), (2, -1), (2, 1),
            ):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    dest = self.board[nr][nc]
                    if dest == Square.EMPTY or dest.name[0] != piece_color:
                        targets.append((nr, nc))

        elif piece_kind in ("R", "B", "Q"):
            directions: List[Tuple[int, int]] = []
            if piece_kind in ("R", "Q"):
                directions.extend(((-1, 0), (1, 0), (0, -1), (0, 1)))
            if piece_kind in ("B", "Q"):
                directions.extend(((-1, -1), (-1, 1), (1, -1), (1, 1)))
            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                while 0 <= nr < 8 and 0 <= nc < 8:
                    dest = self.board[nr][nc]
                    if dest == Square.EMPTY:
                        targets.append((nr, nc))
                    else:
                        if dest.name[0] != piece_color:
                            targets.append((nr, nc))
                        break
                    nr += dr
                    nc += dc

        elif piece_kind == "K":
            for dr, dc in (
                (-1, -1), (-1, 0), (-1, 1),
                (0, -1), (0, 1),
                (1, -1), (1, 0), (1, 1),
            ):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    dest = self.board[nr][nc]
                    if dest == Square.EMPTY or dest.name[0] != piece_color:
                        targets.append((nr, nc))
            home_row = 7 if piece_color == "w" else 0
            if r == home_row and c == 4:
                if piece_color == "w":
                    if self.castlingRights.wks:
                        targets.append((home_row, 6))
                    if self.castlingRights.wqs:
                        targets.append((home_row, 2))
                else:
                    if self.castlingRights.bks:
                        targets.append((home_row, 6))
                    if self.castlingRights.bqs:
                        targets.append((home_row, 2))

        return targets

    def get_all_possible_moves(self) -> List[Move]:
        """Get all legal moves for the current player, expanding promotions into Q/R/B/N."""
        moves: List[Move] = []
        active_prefix = "w" if self.whiteToMove else "b"
        promo_options = (
            (Square.wQ, Square.wR, Square.wB, Square.wN)
            if self.whiteToMove
            else (Square.bQ, Square.bR, Square.bB, Square.bN)
        )

        for r in range(8):
            for c in range(8):
                piece = self.board[r][c]
                if piece != Square.EMPTY and piece.name[0] == active_prefix:
                    for end_r, end_c in self._get_piece_candidate_targets(r, c, piece):
                        move = Move((r, c), (end_r, end_c), self)
                        self.checkMoveValidity(move)
                        if move.valid:
                            if move.isPawnPromotion:
                                for promo_piece in promo_options:
                                    promo_move = Move(
                                        (r, c),
                                        (end_r, end_c),
                                        self,
                                        promotedPiece=promo_piece,
                                    )
                                    promo_move.isPawnPromotion = True
                                    promo_move.valid = True
                                    moves.append(promo_move)
                            else:
                                moves.append(move)
        return moves

    def _has_legal_en_passant(self) -> bool:
        """Return True iff the active player has at least one strictly legal en-passant capture."""
        if not self.enPassantPossible:
            return False
        ep_row, ep_col = self.enPassantPossible
        pawn_row = ep_row + 1 if self.whiteToMove else ep_row - 1
        own_pawn = Square.wp if self.whiteToMove else Square.bp
        if not (0 <= pawn_row < 8):
            return False
        for dc in (-1, 1):
            pc = ep_col + dc
            if 0 <= pc < 8 and self.board[pawn_row][pc] == own_pawn:
                candidate = Move((pawn_row, pc), (ep_row, ep_col), self)
                self.checkMoveValidity(candidate)
                if candidate.valid:
                    return True
        return False

    def _get_repetition_key(self) -> tuple:
        """Build canonical FIDE repetition key (board, turn, effective castling, legal EP square)."""
        board_key = tuple(tuple(row) for row in self.board)
        eff_castling = (
            self.castlingRights.wks and self.board[7][4] == Square.wK and self.board[7][7] == Square.wR,
            self.castlingRights.wqs and self.board[7][4] == Square.wK and self.board[7][0] == Square.wR,
            self.castlingRights.bks and self.board[0][4] == Square.bK and self.board[0][7] == Square.bR,
            self.castlingRights.bqs and self.board[0][4] == Square.bK and self.board[0][0] == Square.bR,
        )
        ep_key = self.enPassantPossible if self._has_legal_en_passant() else ()
        return (board_key, self.whiteToMove, eff_castling, ep_key)

    def _is_insufficient_material(self) -> bool:
        """Check FIDE dead-position insufficient mating material."""
        num_knights = 0
        bishop_colors: set[int] = set()

        for r in range(8):
            for c in range(8):
                sq = self.board[r][c]
                if sq in (Square.EMPTY, Square.wK, Square.bK):
                    continue
                kind = sq.name[1]
                if kind in ("p", "R", "Q"):
                    return False
                if kind == "N":
                    num_knights += 1
                    if num_knights > 1 or bishop_colors:
                        return False
                elif kind == "B":
                    if num_knights > 0:
                        return False
                    bishop_colors.add((r + c) % 2)
                    if len(bishop_colors) > 1:
                        return False

        return True

    def update_game_state(self) -> None:
        """Update check, checkmate, stalemate, and automatic FIDE draw status."""
        self.in_check = self.is_in_check()
        possible_moves = self.get_all_possible_moves()

        self.checkmate = False
        self.stalemate = False
        self.draw = False
        self.drawReason = None

        if not possible_moves:
            if self.in_check:
                self.checkmate = True
                log.info(f"Checkmate! {'Black' if self.whiteToMove else 'White'} wins!")
            else:
                self.stalemate = True
                self.draw = True
                self.drawReason = "stalemate"
                log.info("Stalemate!")
            return

        if self._is_insufficient_material():
            self.draw = True
            self.drawReason = "insufficient-material"
            log.info("Draw by insufficient material!")
        elif self.halfmoveClock >= 100:
            self.draw = True
            self.drawReason = "fifty-move-rule"
            log.info("Draw by fifty-move rule!")
        elif self.positionCounts.get(self._get_repetition_key(), 0) >= 3:
            self.draw = True
            self.drawReason = "threefold-repetition"
            log.info("Draw by threefold repetition!")


