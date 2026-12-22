from abc import ABC, abstractmethod
import logging as log
from typing import List, Tuple
from src.constants import Square, Player, PieceType, BoardPositions, MoveRules

class MoveValidator(ABC):
    """
    Abstract base class for chess piece move validation.
    
    This class provides common validation methods used by all chess pieces
    and defines the interface that specific piece validators must implement.
    """
    
    @abstractmethod
    def validate(self, move) -> bool:
        """
        Validate if a move is legal for a specific piece type.
        
        Args:
            move: The move to validate, containing start/end positions and game state.
            
        Returns:
            bool: True if the move is valid, False otherwise.
        """
        pass
    
    def _is_path_clear(self, move, path_positions: List[Tuple[int, int]]) -> bool:
        """
        Check if there are any pieces between start and end position.
        
        Args:
            move: The move being validated
            path_positions: List of (row, col) tuples representing the path
            
        Returns:
            bool: True if path is clear, False if blocked
        """
        for row, col in path_positions[1:-1]:  # Exclude start and end squares
            if move.board[row][col] != Square.EMPTY:
                return False
        return True
    
    def _is_friendly_piece_at_destination(self, move) -> bool:
        """
        Check if destination contains a friendly piece.
        
        Args:
            move: The move being validated
            
        Returns:
            bool: True if a friendly piece is at the destination, False otherwise
        """
        if move.pieceCaptured == Square.EMPTY:
            return False
        moved_piece_color = Square(move.pieceMoved)[0]
        captured_piece_color = Square(move.pieceCaptured)[0]
        return moved_piece_color == captured_piece_color

    def _get_path_positions(self, move) -> List[Tuple[int, int]]:
        """
        Get all positions between start and end (inclusive).
        
        Args:
            move: The move being validated
            
        Returns:
            List[Tuple[int, int]]: List of (row, col) positions along the move path
        """
        positions = []
        row_diff = move.endRow - move.startRow
        col_diff = move.endCol - move.startCol
        
        steps = max(abs(row_diff), abs(col_diff))
        row_step = row_diff // steps if steps > 0 else 0
        col_step = col_diff // steps if steps > 0 else 0
        
        for i in range(steps + 1):
            row = move.startRow + (i * row_step)
            col = move.startCol + (i * col_step)
            positions.append((row, col))
            
        return positions

class PawnMoveValidator(MoveValidator):
    """
    Validates pawn moves including normal moves, captures, en passant, and promotions.
    
    Handles:
    - Single square forward moves
    - Initial two-square moves
    - Diagonal captures
    - En passant captures
    - Pawn promotion detection
    """
    def validate(self, move) -> bool:
        if self._is_friendly_piece_at_destination(move):
            return False

        piece_color = Square(move.pieceMoved)[0]
        direction = 1 if piece_color == Player.BLACK else -1

        is_promo_rank = (
            (piece_color == Player.WHITE and move.endRow == BoardPositions.EIGHTH_RANK)
            or (piece_color == Player.BLACK and move.endRow == BoardPositions.FIRST_RANK)
        )
        if move.promotedPiece is not None:
            valid_promos = (
                (Square.wQ, Square.wR, Square.wB, Square.wN)
                if piece_color == Player.WHITE
                else (Square.bQ, Square.bR, Square.bB, Square.bN)
            )
            if not is_promo_rank or move.promotedPiece not in valid_promos:
                return False
        move.isPawnPromotion = is_promo_rank

        # Normal one-square move
        if move.pieceCaptured == Square.EMPTY and (
            (move.startRow + direction, move.startCol) == (move.endRow, move.endCol)
        ):
            return True

        # Initial two-square move
        if move.pieceCaptured == Square.EMPTY and (
            (piece_color == Player.WHITE and move.startRow == BoardPositions.WHITE_PAWN_RANK)
            or (piece_color == Player.BLACK and move.startRow == BoardPositions.BLACK_PAWN_RANK)
        ):
            target_row = move.startRow + MoveRules.PAWN_FIRST_MOVE * direction
            if (target_row, move.startCol) == (move.endRow, move.endCol):
                intermediate_row = move.startRow + direction
                if move.board[intermediate_row][move.startCol] != Square.EMPTY:
                    return False
                return True

        # Regular capture moves
        if move.pieceCaptured != Square.EMPTY and (
            (move.startRow + MoveRules.PAWN_REGULAR_MOVE * direction, move.startCol - 1) == (move.endRow, move.endCol)
            or (move.startRow + MoveRules.PAWN_REGULAR_MOVE * direction, move.startCol + 1) == (move.endRow, move.endCol)
        ):
            return True

        # En passant
        if hasattr(move.gameState, "enPassantPossible") and move.gameState.enPassantPossible:
            enPassant_row, enPassant_col = move.gameState.enPassantPossible
            if (move.endRow, move.endCol) == (enPassant_row, enPassant_col):
                if (
                    abs(move.startCol - move.endCol) == MoveRules.PAWN_REGULAR_MOVE
                    and move.endRow == move.startRow + direction
                ):
                    move.isEnPassant = True
                    move.enPassantCaptureRow = move.startRow
                    move.enPassantCaptureCol = move.endCol
                    return True

        return False

class RookMoveValidator(MoveValidator):
    """
    Validates rook moves along ranks and files.
    
    Ensures moves are strictly horizontal or vertical and path is clear.
    """
    def validate(self, move) -> bool:
        if not (move.startRow == move.endRow or move.startCol == move.endCol):
            return False
            
        if self._is_friendly_piece_at_destination(move):
            return False
            
        path = self._get_path_positions(move)
        return self._is_path_clear(move, path)

class KnightMoveValidator(MoveValidator):
    """
    Validates knight moves in L-shaped patterns.
    
    Ensures moves follow the 2-1 pattern and doesn't capture friendly pieces.
    """
    def validate(self, move) -> bool:
        if self._is_friendly_piece_at_destination(move):
            return False
            
        row_diff = abs(move.endRow - move.startRow)
        col_diff = abs(move.endCol - move.startCol)
        return (row_diff == MoveRules.PAWN_FIRST_MOVE and col_diff == MoveRules.PAWN_REGULAR_MOVE) or \
               (row_diff == MoveRules.PAWN_REGULAR_MOVE and col_diff == MoveRules.PAWN_FIRST_MOVE)

class BishopMoveValidator(MoveValidator):
    """
    Validates bishop moves along diagonals.
    
    Ensures moves are strictly diagonal and path is clear.
    """
    def validate(self, move) -> bool:
        if abs(move.endRow - move.startRow) != abs(move.endCol - move.startCol):
            return False
            
        if self._is_friendly_piece_at_destination(move):
            return False
            
        path = self._get_path_positions(move)
        return self._is_path_clear(move, path)

class QueenMoveValidator(MoveValidator):
    """
    Validates queen moves combining rook and bishop movement patterns.
    
    Ensures moves are either straight or diagonal and path is clear.
    """
    def validate(self, move) -> bool:
        # Queen combines Rook and Bishop movements
        is_straight = move.startRow == move.endRow or move.startCol == move.endCol
        is_diagonal = abs(move.endRow - move.startRow) == abs(move.endCol - move.startCol)
        
        if not (is_straight or is_diagonal):
            return False
            
        if self._is_friendly_piece_at_destination(move):
            return False
            
        path = self._get_path_positions(move)
        return self._is_path_clear(move, path)

class KingMoveValidator(MoveValidator):
    """
    Validates king moves including normal moves and castling.
    
    Handles:
    - Single square moves in any direction
    - Kingside and queenside castling with appropriate validation
    """
    def validate(self, move) -> bool:
        if self._is_friendly_piece_at_destination(move):
            return False
            
        row_diff = abs(move.endRow - move.startRow)
        col_diff = abs(move.endCol - move.startCol)
        
        # Normal king moves
        if row_diff <= MoveRules.MAX_KING_MOVE and col_diff <= MoveRules.MAX_KING_MOVE:
            return True
            
        # Castling
        if row_diff == 0 and col_diff == MoveRules.KING_CASTLING_DISTANCE:
            # Check if this is a castling attempt
            is_white = Square(move.pieceMoved)[0] == Player.WHITE
            is_kingside = move.endCol > move.startCol
            
            # Verify king and rook positions
            if is_white and move.startRow != BoardPositions.WHITE_PIECES_RANK:
                return False
            if not is_white and move.startRow != BoardPositions.BLACK_PIECES_RANK:
                return False
            if move.startCol != BoardPositions.KING_START_FILE:
                return False
                
            # Check castling rights for the specific wing
            cr = move.gameState.castlingRights
            if is_white:
                has_right = cr.wks if is_kingside else cr.wqs
            else:
                has_right = cr.bks if is_kingside else cr.bqs
            if not has_right:
                return False

            # Check if all squares strictly between king and rook are empty
            # Kingside: cols 5, 6 (f, g); Queenside: cols 1, 2, 3 (b, c, d)
            rook_col = BoardPositions.KINGSIDE_ROOK_FILE if is_kingside else BoardPositions.QUEENSIDE_ROOK_FILE
            between_cols = (5, 6) if is_kingside else (1, 2, 3)
            if any(move.board[move.startRow][c] != Square.EMPTY for c in between_cols):
                return False
                
            # Verify rook presence
            expected_rook = Square.wR if is_white else Square.bR
            if move.board[move.startRow][rook_col] != expected_rook:
                return False
                
            # Set castling info
            move.isCastling = True
            move.rookMove.startRow = move.startRow
            move.rookMove.startCol = rook_col
            move.rookMove.endRow = move.startRow
            move.rookMove.endCol = move.startCol + (1 if is_kingside else -1)
            
            return True
            
        return False

class MoveValidatorFactory:
    """
    Factory class for creating appropriate move validators for each piece type.
    
    Maintains a mapping of piece types to their corresponding validator instances
    and provides access through the get_validator method.
    """
    
    _validators = {
        PieceType.PAWN: PawnMoveValidator(),
        PieceType.ROOK: RookMoveValidator(),
        PieceType.KNIGHT: KnightMoveValidator(),
        PieceType.BISHOP: BishopMoveValidator(),
        PieceType.QUEEN: QueenMoveValidator(),
        PieceType.KING: KingMoveValidator()
    }
    
    @classmethod
    def get_validator(cls, piece_type: PieceType) -> MoveValidator:
        """
        Get the appropriate move validator for a piece type.
        
        Args:
            piece_type: The type of chess piece needing validation
            
        Returns:
            MoveValidator: The validator instance for the piece type
        """
        return cls._validators.get(piece_type)