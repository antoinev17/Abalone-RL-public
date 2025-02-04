import numpy as np
from typing import Tuple, List, Optional, Dict
from utils.visualization import visualize_board


class AbaloneBoard:
    """Represents the Abalone game board."""
    
    def __init__(self, size: int = 9):
        """Initialize the board.Only size: 9 is supported currently"""
        self.size = size
        # Initialize empty board as numpy array
        self._board = np.zeros((self.size, self.size), dtype=np.int8)  # Note the underscore prefix
        self.directions = [
            (1, 0),    # right
            (-1, 0),   # left
            (0, 1),    # top-left
            (0, -1),   # bottom-right
            (1, 1),    # top-right
            (-1, -1)   # bottom-left
        ]

    @property
    def board(self):
        """Access the board using natural coordinates."""
        class BoardAccessor:
            def __init__(self, board_array):
                self._board = board_array
                
            def __getitem__(self, key):
                if isinstance(key, tuple):
                    x, y = key
                    if isinstance(x, slice):
                        # Convert natural coordinates to internal coordinates
                        start = None if x.start is None else x.start + 4
                        stop = None if x.stop is None else x.stop + 4
                        x_shifted = slice(start, stop, x.step)
                    else:
                        x_shifted = x + 4
                        
                    if isinstance(y, slice):
                        # Convert natural coordinates to internal coordinates
                        start = None if y.start is None else y.start + 4
                        stop = None if y.stop is None else y.stop + 4
                        y_shifted = slice(start, stop, y.step)
                    else:
                        y_shifted = y + 4
                        
                    return self._board[x_shifted, y_shifted]
                else:
                    raise IndexError("Board access requires both x and y coordinates")
                
            def __setitem__(self, key, value):
                if isinstance(key, tuple):
                    x, y = key
                    if isinstance(x, slice):
                        # Convert natural coordinates to internal coordinates
                        start = None if x.start is None else x.start + 4
                        stop = None if x.stop is None else x.stop + 4
                        x_shifted = slice(start, stop, x.step)
                    else:
                        x_shifted = x + 4
                        
                    if isinstance(y, slice):
                        # Convert natural coordinates to internal coordinates
                        start = None if y.start is None else y.start + 4
                        stop = None if y.stop is None else y.stop + 4
                        y_shifted = slice(start, stop, y.step)
                    else:
                        y_shifted = y + 4
                        
                    self._board[x_shifted, y_shifted] = value
                else:
                    raise IndexError("Board access requires both x and y coordinates")

            def copy(self):
                return BoardAccessor(np.copy(self._board))
        
        return BoardAccessor(self._board)

    @board.setter
    def board(self, new_board):
        """Set the board array. Only accepts 9x9 arrays."""
        if isinstance(new_board, np.ndarray):
            if new_board.shape != (self.size, self.size):
                raise ValueError(f"Board must have shape ({self.size}, {self.size})")
            self._board = new_board.copy()
        else:
            try:
                # If it's a BoardAccessor, get the underlying array
                self._board = new_board._board.copy()
            except AttributeError:
                raise ValueError("Board must be a numpy array or BoardAccessor")
    
    def initialize_board(self) -> None:
        """Set up the initial board state with marbles."""
        # Reset board to empty
        self._board = np.zeros((self.size, self.size), dtype=np.int8)
  
        # Black marbles (1)
        black_positions = [
            (-4, -4), (-3, -4), (-2, -4), (-1, -4), (0, -4),      # Bottom row (5 marbles)
            (-4, -3), (-3, -3), (-2, -3), (-1, -3), (0, -3), (1, -3),  # Middle row (6 marbles)
            (-2, -2), (-1, -2), (0, -2)                        # Top row (3 marbles)
        ]
        
        # White marbles (2)
        white_positions = [
            (0, 4), (1, 4), (2, 4), (3, 4), (4, 4),      # Top row (5 marbles)
            (-1, 3), (0, 3), (1, 3), (2, 3), (3, 3), (4, 3),  # Middle row (6 marbles)
            (0, 2), (1, 2), (2, 2)                        # Bottom row (3 marbles)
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
        """Return the board state as 3 channels (empty, black, white).
        Returns a (3, 61) array where each channel represents:
        - Channel 0: Empty positions (1 where empty, 0 elsewhere)
        - Channel 1: Black marbles (1 where present, 0 elsewhere)
        - Channel 2: White marbles (1 where present, 0 elsewhere)
        """
        state = np.zeros((3, 61), dtype=np.int8)
        
        # For each valid position
        idx = 0
        for y in range(4, -5, -1):  # Top to bottom
            for x in range(-4, 5):  # Left to right
                if self.is_valid_position((x, y)):
                    val = self.board[x, y]
                    # Set exactly one channel to 1
                    if val == 0:
                        state[0, idx] = 1  # Empty
                    elif val == 1:
                        state[1, idx] = 1  # Black
                    else:  # val == 2
                        state[2, idx] = 1  # White
                    idx += 1
        
        return state

    def _coord_to_index(self, pos: Tuple[int, int]) -> int:
        """Convert axial coordinates to 1D index (0-60).
        The board is indexed row by row from top to bottom:
        Row 0 (y=4):   [0-4]     (0,4) (1,4) (2,4) (3,4) (4,4)           # 5 positions
        Row 1 (y=3):   [5-10]    (-1,3) (0,3) (1,3) (2,3) (3,3) (4,3)   # 6 positions
        Row 2 (y=2):   [11-17]   (-2,2) (-1,2) (0,2) (1,2) (2,2) (3,2) (4,2)  # 7 positions
        Row 3 (y=1):   [18-25]   (-3,1) (-2,1) (-1,1) (0,1) (1,1) (2,1) (3,1) (4,1)  # 8 positions
        Row 4 (y=0):   [26-34]   (-4,0) (-3,0) (-2,0) (-1,0) (0,0) (1,0) (2,0) (3,0) (4,0)  # 9 positions
        Row 5 (y=-1):  [35-42]   (-4,-1) (-3,-1) (-2,-1) (-1,-1) (0,-1) (1,-1) (2,-1) (3,-1)  # 8 positions
        Row 6 (y=-2):  [43-49]   (-4,-2) (-3,-2) (-2,-2) (-1,-2) (0,-2) (1,-2) (2,-2)  # 7 positions
        Row 7 (y=-3):  [50-55]   (-4,-3) (-3,-3) (-2,-3) (-1,-3) (0,-3) (1,-3)  # 6 positions
        Row 8 (y=-4):  [56-60]   (-4,-4) (-3,-4) (-2,-4) (-1,-4) (0,-4)  # 5 positions
        """
        x, y = pos
        row = 4 - y  # Convert y coordinate to row number (0-8)
        
        # Calculate starting index for this row
        row_start = sum(5 + i if i <= 4 else 13 - i for i in range(row))
        
        # Calculate x-offset within the row
        if row <= 4:
            x_offset = x - (-row)  # Subtract leftmost x-coordinate for this row
        else:
            x_offset = x - (-4)    # Subtract leftmost x-coordinate (-4) for bottom rows
        
        return row_start + x_offset

    def _index_to_coord(self, index: int) -> Tuple[int, int]:
        """Convert 1D index (0-60) back to axial coordinates."""
        # Find row number
        row = 0
        row_start = 0
        while index >= row_start + (5 + row if row <= 4 else 13 - row):
            row_start += 5 + row if row <= 4 else 13 - row
            row += 1
        
        # Calculate y coordinate
        y = 4 - row
        
        # Calculate x coordinate
        if row <= 4:
            x = (index - row_start) + (-row)  # Add leftmost x-coordinate for this row
        else:
            x = (index - row_start) + (-4)    # Add leftmost x-coordinate (-4) for bottom rows
        
        return (x, y)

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
                       len(opponent_positions) < len(group)):
                    opponent_positions.append(current_pos)
                    current_pos = (current_pos[0] + dx, current_pos[1] + dy)
                    
                # Only allow push if we have more marbles
                if len(opponent_positions) < len(group):
                    move = []
                    if not self.is_valid_position(current_pos):
                        # First, add the expulsion of the last opponent marble
                        move.append((opponent_positions[-1], None))
                        
                        # Then, move remaining opponent marbles one by one
                        for i in range(len(opponent_positions)-2, -1, -1):
                            move.append((opponent_positions[i], opponent_positions[i+1]))
                        
                        # Finally, move our marbles
                        for pos in reversed(group):
                            new_pos = (pos[0] + dx, pos[1] + dy)
                            move.append((pos, new_pos))
                        moves.append(move)
                    else:
                        if self.board[current_pos] == 0:
                            # Move opponent marbles
                            for pos in reversed(opponent_positions):
                                new_pos = (pos[0] + dx, pos[1] + dy)
                                move.append((pos, new_pos))
                            
                            # Move our marbles
                            for pos in reversed(group):
                                new_pos = (pos[0] + dx, pos[1] + dy)
                                move.append((pos, new_pos))
                            moves.append(move)
    
        # Backward move (similar logic but in reverse direction)
        back_pos = (group[0][0] - dx, group[0][1] - dy)
        if self.is_valid_position(back_pos):
            if self.board[back_pos] == 0:
                move = []
                for pos in group:
                    new_pos = (pos[0] - dx, pos[1] - dy)
                    move.append((pos, new_pos))
                moves.append(move)
            elif self.board[back_pos] == opponent:
                opponent_positions = []
                current_pos = back_pos
                while (self.is_valid_position(current_pos) and 
                       self.board[current_pos] == opponent and 
                       len(opponent_positions) < len(group)):
                    opponent_positions.append(current_pos)
                    current_pos = (current_pos[0] - dx, current_pos[1] - dy)
                    
                if len(opponent_positions) < len(group):
                    move = []
                    if not self.is_valid_position(current_pos):
                        # First, add the expulsion of the last opponent marble
                        move.append((opponent_positions[-1], None))
                        
                        # Then, move remaining opponent marbles one by one
                        for i in range(len(opponent_positions)-2, -1, -1):
                            move.append((opponent_positions[i], opponent_positions[i+1]))
                        
                        # Finally, move our marbles
                        for pos in group:
                            new_pos = (pos[0] - dx, pos[1] - dy)
                            move.append((pos, new_pos))
                        moves.append(move)
                    else:
                        if self.board[current_pos] == 0:
                            # Move opponent marbles
                            for pos in reversed(opponent_positions):
                                new_pos = (pos[0] - dx, pos[1] - dy)
                                move.append((pos, new_pos))
                            
                            # Move our marbles
                            for pos in group:
                                new_pos = (pos[0] - dx, pos[1] - dy)
                                move.append((pos, new_pos))
                            moves.append(move)
        
        return moves

    def _get_broadside_moves(self, group: List[Tuple[int, int]]) -> List[List[Tuple[Tuple[int, int], Tuple[int, int]]]]:
        """Get valid broadside moves for a group.
        Returns list of moves, where each move is a list of (from_pos, to_pos) for each marble.
        Warning: the marbles position must be provide from left to right (horizontal axis) or bottom to top (top-right or top-left axis).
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

    def empty_board(self) -> None:
        """Reset the board to empty state (all zeros)."""
        self._board = np.zeros((self.size, self.size), dtype=np.int8)

    def __str__(self) -> str:
        """String representation of the board."""
        return visualize_board(self)