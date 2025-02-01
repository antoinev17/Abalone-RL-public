import numpy as np
from typing import Tuple, List, Optional, Dict

class AbaloneBoard:
    """Represents the Abalone game board."""
    
    def __init__(self, size: int = 9):
        self.size = size
        self.board = np.zeros((size, size), dtype=np.int8)
        self.directions = [
            (1, 0),    # right
            (-1, 0),   # left
            (0, 1),    # top-left
            (0, -1),   # bottom-right
            (1, 1),    # top-right
            (-1, -1)   # bottom-left
        ]
        
    def initialize_board(self) -> None:
        """Set up the initial board state with marbles."""
        # Black marbles (1)
        black_positions = [
            (-4, -4), (-3, -4), (-2, -4), (-1, -4), (0, -4),      # Bottom row (5 marbles)
            (-4, -3), (-3, -3), (-2, -3), (-1, -3), (0, -3), (1, -3),  # Middle row (6 marbles)
            (-2, -2), (-1, -2), (-0, -2)                        # Top row (3 marbles)
        ]
        
        # White marbles (2)
        white_positions = [
            (0, 4), (1, 4), (2, 4), (3, 4), (4, 4),      # Top row (5 marbles)
            (-1, 3), (0, 3), (1, 3), (2, 3), (3, 3) ,(4, 3),  # Middle row (6 marbles)
            (0, 2), (1, 2), (2, 2)                        # bottom row (3 marbles)
        ]
        
        for pos in black_positions:
            self.board[pos] = 1
            
        for pos in white_positions:
            self.board[pos] = 2
    
    def is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """Check if a position is valid on the hexagonal board."""
        x, y = pos
        
        if x >= 0 and y >= 0:      # Top-right quadrant
            steps = max(x, y)
        elif x >= 0 and y < 0:     # Bottom-right quadrant
            steps = x + abs(y)
        elif x < 0 and y >= 0:     # Top-left quadrant
            steps = abs(x) + y
        else:                      # Bottom-left quadrant (x < 0 and y < 0)
            steps = max(abs(x), abs(y))
        
        return steps <= 4
    
    def get_valid_moves(self, player: int) -> Dict[Tuple[Tuple], List[Tuple]]:
        """Get all valid moves for the current player.
        Returns a dictionary mapping player moves (as tuples) to complete moves (including opponent marbles)."""
        valid_moves = {}
        
        # 1. Find all player's marbles
        player_positions = [(x, y) for x in range(-4, 5) for y in range(-4, 5) 
                           if self.is_valid_position((x, y)) and self.board[x, y] == player]
        
        # 2. Get single marble moves
        for pos in player_positions:
            for move in self._get_single_marble_moves(pos):
                player_move = tuple((from_pos, to_pos) for from_pos, to_pos in move 
                                  if self.board[from_pos[0], from_pos[1]] == player)
                valid_moves[player_move] = move
        
        # 3. Get group moves (2-3 marbles)
        groups = self._find_marble_groups(player_positions)
        for group in groups:
            for move in self._get_group_moves(group):
                player_move = tuple((from_pos, to_pos) for from_pos, to_pos in move 
                                  if self.board[from_pos[0], from_pos[1]] == player)
                valid_moves[player_move] = move
        
        return valid_moves
    
    def _get_single_marble_moves(self, pos: Tuple[int, int]) -> List[List[Tuple]]:
        """Get valid moves for a single marble."""
        moves = []
        x, y = pos
        
        for dx, dy in self.directions:
            new_pos = (x + dx, y + dy)
            if self.is_valid_position(new_pos) and self.board[new_pos] == 0:
                moves.append([(pos, new_pos)])  # Wrap in list to match group moves format
        
        return moves
    
    def _find_marble_groups(self, positions: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        """Find all valid groups of 2-3 marbles."""
        groups = []
        positive_directions = [
            (1, 0),    # right
            (1, 1),    # top-right
            (0, 1),    # top-left
        ]
        
        # Sort positions to ensure consistent ordering
        positions = sorted(positions)
        
        for pos in positions:
            for dx, dy in positive_directions:
                group = [pos]
                next_pos = (pos[0] + dx, pos[1] + dy)
                
                # Check for 2-marble group
                if next_pos in positions:
                    group.append(next_pos)
                    groups.append(group[:])  # Add the 2-marble group
                    
                    # Check for 3-marble group
                    next_next_pos = (next_pos[0] + dx, next_pos[1] + dy)
                    if next_next_pos in positions:
                        group.append(next_next_pos)
                        groups.append(group[:])  # Add the 3-marble group
        
        return groups
    
    def _get_group_moves(self, group: List[Tuple[int, int]]) -> List[Tuple]:
        """Get valid moves for a group of marbles."""
        moves = []
        
        # Get inline moves
        if self._is_inline_group(group):
            moves.extend(self._get_inline_moves(group))
        
        # Get broadside moves
        moves.extend(self._get_broadside_moves(group))
        
        return moves
    
    def make_move(self, move: List[Tuple], player: int) -> bool:
        """
        Attempt to make a move on the board.
        move: List of (from_pos, to_pos) tuples representing the player's marble movements only.
             The opponent's marbles movements are handled internally.
        player: The player making the move (1 or 2)
        Returns True if the move was successful, False otherwise.
        """
        # Get valid moves dictionary
        valid_moves = self.get_valid_moves(player)
        
        # Convert move list to tuple for dictionary lookup
        move_tuple = tuple(move)
        if move_tuple not in valid_moves:
            return False
        
        # Execute the complete move
        complete_move = valid_moves[move_tuple]
        new_board = self.board.copy()
        for from_pos, to_pos in complete_move:
            if to_pos is None:  # Expulsion
                new_board[from_pos] = 0
            else:
                new_board[to_pos] = new_board[from_pos]
                new_board[from_pos] = 0
        
        self.board = new_board
        return True
    
    def get_state(self) -> np.ndarray:
        """Return the current board state."""
        return self.board.copy()

    def _is_inline_group(self, group: List[Tuple[int, int]]) -> bool:
        """Check if a group of marbles forms a straight line with no gaps."""
        if len(group) <= 1:
            return False
        
        # Get the direction from first to second marble
        x0, y0 = group[0]
        x1, y1 = group[1]
        dx = x1 - x0
        dy = y1 - y0
        
        # Check if marbles are adjacent (no gaps)
        if abs(dx) > 1 or abs(dy) > 1:
            return False
        
        # Check if all subsequent marbles follow the same direction and are adjacent
        for i in range(2, len(group)):
            xi, yi = group[i]
            xi_1, yi_1 = group[i-1]  # Previous marble
            if xi - xi_1 != dx or yi - yi_1 != dy:  # Check direction
                return False
            
        return True

    def _get_inline_moves(self, group: List[Tuple[int, int]]) -> List[List[Tuple[Tuple[int, int], Tuple[int, int]]]]:
        """Get valid inline moves for a group, including pushing moves in both directions.
        A marble pushed off the board is represented by a destination of None.
        Returns list of moves, where each move is a list of (from_pos, to_pos) for each marble,
        ordered from front to back to represent the sequence of moves needed.
        """
        moves = []
        opponent = 3 - self.board[group[0]]  # If we're 1, opponent is 2 and vice versa
        
        # Get the direction from first to second marble
        x0, y0 = group[0]
        x1, y1 = group[1]
        dx = x1 - x0
        dy = y1 - y0
        
        # Forward move
        front_pos = (group[-1][0] + dx, group[-1][1] + dy)
        if self.is_valid_position(front_pos):
            if self.board[front_pos] == 0:
                # Normal forward move (front to back)
                move = []
                for pos in reversed(group):  # Reversed to go front to back
                    new_pos = (pos[0] + dx, pos[1] + dy)
                    move.append((pos, new_pos))
                moves.append(move)
            elif self.board[front_pos] == opponent:
                # Try pushing opponent marbles
                opponent_positions = []
                current_pos = front_pos
                while (self.is_valid_position(current_pos) and 
                       self.board[current_pos] == opponent and 
                       len(opponent_positions) < 2):
                    opponent_positions.append(current_pos)
                    current_pos = (current_pos[0] + dx, current_pos[1] + dy)
                    
                # Only allow push if we have more marbles and there's space
                if (len(opponent_positions) < len(group) and 
                    (not self.is_valid_position(current_pos) or self.board[current_pos] == 0)):
                    move = []
                    # Move opponent marbles first (front to back)
                    for pos in reversed(opponent_positions):  # Reversed to go front to back
                        new_pos = (pos[0] + dx, pos[1] + dy)
                        if not self.is_valid_position(new_pos):
                            new_pos = None
                        move.append((pos, new_pos))
                    # Then move our marbles (front to back)
                    for pos in reversed(group):  # Reversed to go front to back
                        new_pos = (pos[0] + dx, pos[1] + dy)
                        move.append((pos, new_pos))
                    moves.append(move)
        
        # Backward move
        back_pos = (group[0][0] - dx, group[0][1] - dy)
        if self.is_valid_position(back_pos):
            if self.board[back_pos] == 0:
                # Normal backward move (back to front)
                move = []
                for pos in group:  # Already in back to front order
                    new_pos = (pos[0] - dx, pos[1] - dy)
                    move.append((pos, new_pos))
                moves.append(move)
            elif self.board[back_pos] == opponent:
                # Try pushing opponent marbles backward
                opponent_positions = []
                current_pos = back_pos
                while (self.is_valid_position(current_pos) and 
                       self.board[current_pos] == opponent and 
                       len(opponent_positions) < 2):
                    opponent_positions.append(current_pos)
                    current_pos = (current_pos[0] - dx, current_pos[1] - dy)
                    
                if (len(opponent_positions) < len(group) and 
                    (not self.is_valid_position(current_pos) or self.board[current_pos] == 0)):
                    move = []
                    # Move opponent marbles first (front to back)
                    for pos in reversed(opponent_positions):  # Reversed to go front to back
                        new_pos = (pos[0] - dx, pos[1] - dy)
                        if not self.is_valid_position(new_pos):
                            new_pos = None
                        move.append((pos, new_pos))
                    # Then move our marbles (back to front)
                    for pos in group:  # Already in back to front order
                        new_pos = (pos[0] - dx, pos[1] - dy)
                        move.append((pos, new_pos))
                    moves.append(move)
        
        return moves

    def _get_broadside_moves(self, group: List[Tuple[int, int]]) -> List[List[Tuple[Tuple[int, int], Tuple[int, int]]]]:
        """Get valid broadside moves for a group.
        Returns list of moves, where each move is a list of (from_pos, to_pos) for each marble.
        """
        moves = []
        
        # Get the direction from first to second marble
        x0, y0 = group[0]
        x1, y1 = group[1]
        line_dx = x1 - x0
        line_dy = y1 - y0
        
        # Get perpendicular directions
        if line_dx == 0:  # top-left diagonal axis
            perp_dirs = [(1,0), (-1,0),     # right/left
                        (1,1), (-1,-1)]      # top-right/bottom-left
        elif line_dy == 0:  # horizontal axis
            perp_dirs = [(0,1), (0,-1),     # top-left/bottom-right
                        (1,1), (-1,-1)]      # top-right/bottom-left
        else:  # top-right diagonal axis
            perp_dirs = [(1,0), (-1,0),     # right/left
                        (0,1), (0,-1)]       # top-left/bottom-right
        
        # Try moving the whole group in each perpendicular direction
        for dx, dy in perp_dirs:
            valid = True
            move = []
            
            # Check if all new positions are valid and empty
            for pos in group:
                new_pos = (pos[0] + dx, pos[1] + dy)
                if not self.is_valid_position(new_pos) or self.board[new_pos] != 0:
                    valid = False
                    break
                move.append((pos, new_pos))
            
            if valid:
                moves.append(move)
        
        return moves