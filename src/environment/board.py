import numpy as np
from typing import Tuple, List, Optional, Dict
from utils.visualization import visualize_board
from multiprocessing import Pool, cpu_count, get_context
from functools import partial
import os
import signal
import atexit
import time

# Global process pool to avoid creation/destruction overhead
_process_pool = None

def cleanup_pool():
    """Cleanup function to terminate the process pool."""
    global _process_pool
    if _process_pool is not None:
        _process_pool.terminate()
        _process_pool.join()
        _process_pool = None

# Register cleanup function to run on exit
atexit.register(cleanup_pool)

# Handle keyboard interrupts
def handle_interrupt(signum, frame):
    cleanup_pool()
    # Re-raise the interrupt signal
    signal.signal(signal.SIGINT, signal.default_int_handler)
    raise KeyboardInterrupt()

signal.signal(signal.SIGINT, handle_interrupt)

def get_process_pool(processes=None):
    """Get or create the global process pool."""
    global _process_pool
    if _process_pool is None:
        # Use half of available CPUs by default to avoid overwhelming the system
        if processes is None:
            processes = max(1, cpu_count() // 2)
        ctx = get_context('spawn')
        _process_pool = ctx.Pool(processes=processes)
    return _process_pool

class _BoardHelper:
    """Helper class for parallel processing to reuse board methods."""
    def __init__(self, board_array, size=9):
        self.size = size
        self._board = board_array
        
    def is_valid_position(self, pos):
        if pos is None:  # Handle expulsion moves
            return False
            
        x, y = pos
        # If x and y have the same sign (both positive or both negative), use max
        # Otherwise, use sum of absolute values
        steps = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
        return steps <= 4

def _process_single_marble(args):
    """Static method for parallel processing of single marble moves."""
    try:
        pos, board_array = args
        moves = []
        x, y = pos
        
        # Define directions inline to avoid class dependency
        directions = [
            (1, 0), (-1, 0),   # right/left
            (0, 1), (0, -1),   # top-left/bottom-right
            (1, 1), (-1, -1)   # top-right/bottom-left
        ]
        
        for dx, dy in directions:
            new_x, new_y = x + dx, y + dy
            # Optimized validity check using the same logic as is_valid_position
            steps = max(abs(new_x), abs(new_y)) if new_x * new_y >= 0 else abs(new_x) + abs(new_y)
            if steps <= 4:
                # Convert to internal coordinates for board access
                new_x_shifted, new_y_shifted = new_x + 4, new_y + 4
                if board_array[new_x_shifted, new_y_shifted] == 0:
                    moves.append([(pos, (new_x, new_y))])
        return moves
    except Exception as e:
        print(f"Error in _process_single_marble: {e}")
        return []

def _get_inline_moves_helper(group: List[Tuple[int, int]], board_array: np.ndarray, board_helper: _BoardHelper) -> List[List[Tuple]]:
    """Helper function to get inline moves for a group of marbles."""
    def _process_direction(start_pos, group_order, dx, dy):
        """Process moves in a given direction.
        start_pos: Position to check for empty space/opponent
        group_order: Group positions in the order they should be moved
        dx, dy: Direction vector (normalized)
        """
        next_x = start_pos[0] + dx
        next_y = start_pos[1] + dy
        
        # Optimized validity check
        steps = max(abs(next_x), abs(next_y)) if next_x * next_y >= 0 else abs(next_x) + abs(next_y)
        if steps <= 4:
            next_value = board_array[next_x + 4, next_y + 4]
            
            if next_value == 0:  # Empty space - normal move
                move = []
                for pos in group_order:
                    new_x = pos[0] + dx
                    new_y = pos[1] + dy
                    move.append((pos, (new_x, new_y)))
                moves.append(move)
            elif next_value == opponent:  # Opponent marble - potential pushing move
                # Find the opponent's marbles (stop counting after finding as many as we have)
                opponent_positions = []
                curr_x, curr_y = next_x, next_y
                
                while True:
                    # Break early if we've found too many opponents
                    if len(opponent_positions) >= len(group):
                        break
                        
                    # Check position validity
                    steps = max(abs(curr_x), abs(curr_y)) if curr_x * curr_y >= 0 else abs(curr_x) + abs(curr_y)
                    if steps > 4:
                        break
                        
                    # Check if it's an opponent marble
                    curr_x_shifted = curr_x + 4
                    curr_y_shifted = curr_y + 4
                    if board_array[curr_x_shifted, curr_y_shifted] != opponent:
                        break
                        
                    opponent_positions.append((curr_x, curr_y))
                    curr_x += dx
                    curr_y += dy
                
                # Only allow push if we have more marbles than opponents
                if opponent_positions and len(opponent_positions) < len(group):
                    # Check the space after the last opponent
                    steps = max(abs(curr_x), abs(curr_y)) if curr_x * curr_y >= 0 else abs(curr_x) + abs(curr_y)
                    is_valid = steps <= 4
                    curr_x_shifted = curr_x + 4
                    curr_y_shifted = curr_y + 4
                    
                    if not is_valid:  # Expulsion move
                        move = []
                        # First, add the expulsion of the last opponent marble
                        move.append((opponent_positions[-1], None))
                        # Then, move remaining opponent marbles
                        for i in range(len(opponent_positions)-2, -1, -1):
                            move.append((opponent_positions[i], opponent_positions[i+1]))
                        # Finally, move our marbles
                        for pos in group_order:
                            new_x = pos[0] + dx
                            new_y = pos[1] + dy
                            move.append((pos, (new_x, new_y)))
                        moves.append(move)
                    elif board_array[curr_x_shifted, curr_y_shifted] == 0:  # Push to empty space
                        move = []
                        # Move opponent marbles first
                        for pos in reversed(opponent_positions):
                            new_x = pos[0] + dx
                            new_y = pos[1] + dy
                            move.append((pos, (new_x, new_y)))
                        # Then move our marbles
                        for pos in group_order:
                            new_x = pos[0] + dx
                            new_y = pos[1] + dy
                            move.append((pos, (new_x, new_y)))
                        moves.append(move)
    
    moves = []
    if len(group) < 2:
        return moves
        
    first_pos = group[0]
    last_pos = group[-1]
    
    # Calculate direction vector from first to last marble
    dx = last_pos[0] - first_pos[0]
    dy = last_pos[1] - first_pos[1]
    length = len(group)
    
    # Normalize direction
    if length > 1:
        dx = dx // (length - 1)
        dy = dy // (length - 1)
    
    # Get the player number from the first marble position
    x_shifted, y_shifted = first_pos[0] + 4, first_pos[1] + 4
    player = board_array[x_shifted, y_shifted]
    opponent = 3 - player  # If player is 1, opponent is 2, and vice versa
    
    # Forward move (in direction of group orientation)
    _process_direction(last_pos, reversed(group), dx, dy)
    
    # Backward move (opposite direction)
    _process_direction(first_pos, group, -dx, -dy)
    
    return moves

def _get_broadside_moves_helper(group: List[Tuple[int, int]], board_array: np.ndarray, board_helper: _BoardHelper) -> List[List[Tuple]]:
    """Helper function to get broadside moves for a group of marbles."""
    moves = []
    if len(group) < 2:
        return moves
        
    # Sort group to ensure first and last positions are correct
    group = sorted(group)
    first_pos = group[0]
    last_pos = group[-1]
    
    # Calculate direction vector from first to last marble
    dx = last_pos[0] - first_pos[0]
    dy = last_pos[1] - first_pos[1]
    length = len(group)
    
    # Normalize direction
    if length > 1:
        dx = dx // (length - 1)
        dy = dy // (length - 1)
        
    # Get perpendicular directions based on group orientation
    # Pre-calculate all possible perpendicular directions
    perp_dirs = []
    if dx == 1 and dy == 0:  # Horizontal group
        perp_dirs = [(0,1), (0,-1), (1,1), (-1,-1)]  # Up/down and diagonals
    elif dx == 0 and dy == 1:  # Top-left diagonal group
        perp_dirs = [(1,0), (-1,0), (1,1), (-1,-1)]  # Left/right and diagonals
    else:  # dx == 1 and dy == 1, Top-right diagonal group
        perp_dirs = [(1,0), (-1,0), (0,1), (0,-1)]  # Horizontal and vertical
            
    # Try each perpendicular direction
    for ddx, ddy in perp_dirs:
        valid = True
        move = []
        # Pre-allocate move list to avoid repeated appends
        move_positions = []
        
        # First check all positions without creating tuples
        for pos in group:
            new_x = pos[0] + ddx
            new_y = pos[1] + ddy
            
            # Optimized validity check
            steps = max(abs(new_x), abs(new_y)) if new_x * new_y >= 0 else abs(new_x) + abs(new_y)
            if steps > 4:
                valid = False
                break
                
            # Convert to internal coordinates for board access

            if board_array[new_x + 4, new_y + 4] != 0:
                valid = False
                break
                
            move_positions.append((pos, new_x, new_y))
        
        # Only create tuples if the move is valid
        if valid:
            for pos, new_x, new_y in move_positions:
                move.append((pos, (new_x, new_y)))
            moves.append(move)
                
    return moves

def _process_group_chunk(args):
    """Static method for parallel processing of group moves."""
    try:
        groups, board_array = args
        moves = []
        
        # Pre-calculate validity check function to avoid repeated function calls
        def is_valid_steps(x, y):
            return max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y) <= 4
        
        # Pre-allocate arrays for move construction
        move_buffer = []  # Reuse this list for constructing moves
        
        for group in groups:
            length = len(group)
            if length < 2:
                continue
                
            # Get direction from first two marbles
            x0, y0 = group[0]
            x1, y1 = group[1]
            dx = x1 - x0
            dy = y1 - y0
            
            # Quick check for adjacency
            if abs(dx) <= 1 and abs(dy) <= 1:
                # Fast inline check using array indexing
                is_inline = True
                prev_x, prev_y = x1, y1
                
                # Only check remaining marbles if length > 2
                if length > 2:
                    for i in range(2, length):
                        curr_x, curr_y = group[i]
                        if curr_x - prev_x != dx or curr_y - prev_y != dy:
                            is_inline = False
                            break
                        prev_x, prev_y = curr_x, curr_y
                
                if is_inline:
                    # Process inline moves
                    inline_moves = _get_inline_moves_helper(group, board_array, None)
                    
                    # Pre-calculate group set once for all moves
                    group_set = frozenset(group)
                    move_buffer.clear()
                    
                    # Process inline moves
                    for move in inline_moves:
                        # Filter player moves more efficiently
                        player_move = []
                        for from_pos, to_pos in move:
                            if from_pos in group_set:
                                player_move.append((from_pos, to_pos))
                        if player_move:  # Only add if we have player moves
                            moves.append((tuple(player_move), move))
                    
                    # Process broadside moves - all moves are player moves
                    broadside_moves = _get_broadside_moves_helper(group, board_array, None)
                    for move in broadside_moves:
                        moves.append((tuple(move), move))
        
        return moves
    except Exception as e:
        print(f"Error in _process_group_chunk: {e}")
        return []

def _process_position_chunk(args):
    """Static method for parallel processing of position chunks."""
    try:
        positions, board = args
        moves = []
        for pos in positions:
            moves.extend(_process_single_marble((pos, board)))
        return moves
    except Exception as e:
        print(f"Error in _process_position_chunk: {e}")
        return []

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
        if pos is None:  # Handle expulsion moves
            return False
            
        x, y = pos
        # If x and y have the same sign (both positive or both negative), use max
        # Otherwise, use sum of absolute values
        steps = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
        return steps <= 4
    
    def get_valid_moves(self, player: int) -> Dict[Tuple[Tuple], List[Tuple]]:
        """Get all valid moves for the current player using sequential processing."""
        valid_moves = {}
        
        # Pre-calculate board array once
        board_array = self._board
        
        # Find all player's marbles efficiently
        player_positions = []
        for x in range(-4, 5):
            for y in range(-4, 5):
                pos = (x, y)
                if self.is_valid_position(pos) and board_array[x + 4, y + 4] == player:
                    player_positions.append(pos)
        
        # Process single marble moves
        for pos in player_positions:
            x, y = pos
            for dx, dy in self.directions:
                new_x, new_y = x + dx, y + dy
                # Fast validity check using the same logic as is_valid_position
                steps = max(abs(new_x), abs(new_y)) if new_x * new_y >= 0 else abs(new_x) + abs(new_y)
                if steps <= 4:
                    new_pos = (new_x, new_y)
                    if board_array[new_x + 4, new_y + 4] == 0:
                        move = [(pos, new_pos)]
                        valid_moves[tuple(move)] = move
        
        # Find groups and process them
        groups = self._find_marble_groups(player_positions)
        for group in groups:
            # Process inline moves
            if self._is_inline_group(group):
                for move in self._get_inline_moves(group):
                    player_move = tuple((from_pos, to_pos) for from_pos, to_pos in move 
                                    if from_pos in group)
                    valid_moves[player_move] = move
            
            # Process broadside moves
            for move in self._get_broadside_moves(group):
                valid_moves[tuple(move)] = move
        
        return valid_moves

    def get_valid_moves_parallel(self, player: int) -> Dict[Tuple[Tuple], List[Tuple]]:
        """Get all valid moves for the current player using parallel processing."""
        valid_moves = {}
        
        # Pre-calculate board array once
        board_array = self._board
        
        # Find all player's marbles efficiently while respecting the hexagonal board
        player_positions = []
        # Use numpy for efficient iteration over the valid coordinate ranges
        x_range = np.arange(-4, 5)
        y_range = np.arange(-4, 5)
        for x, y in np.nditer([x_range[:, None], y_range[None, :]]):
            pos = (int(x), int(y))
            if self.is_valid_position(pos):
                if board_array[x + 4, y + 4] == player:
                    player_positions.append(pos)
        
        try:
            pool = get_process_pool()
            num_processes = len(pool._pool)
            
            # Process single marble moves in parallel with larger chunks
            chunk_size = max(1, len(player_positions) // (num_processes * 2))
            position_chunks = [player_positions[i:i + chunk_size] 
                             for i in range(0, len(player_positions), chunk_size)]
            
            # Pre-allocate board array copies for each chunk
            board_copies = [board_array.copy() for _ in range(len(position_chunks))]
            single_marble_args = list(zip(position_chunks, board_copies))
            
            # Process chunks using the global function
            single_moves_results = pool.map(_process_position_chunk, single_marble_args)
            
            # Add single marble moves to valid_moves
            for chunk_moves in single_moves_results:
                for move in chunk_moves:
                    if move:  # Skip empty moves
                        valid_moves[tuple(move)] = move
            
            # Find groups and process them in parallel
            groups = self._find_marble_groups(player_positions)
            if groups:
                # Use larger chunks for group processing
                chunk_size = max(1, len(groups) // num_processes)
                group_chunks = [groups[i:i + chunk_size] for i in range(0, len(groups), chunk_size)]
                
                # Reuse board copies
                board_copies = board_copies[:len(group_chunks)]
                if len(board_copies) < len(group_chunks):
                    board_copies.extend([board_array.copy() for _ in range(len(group_chunks) - len(board_copies))])
                
                group_chunk_args = list(zip(group_chunks, board_copies))
                group_moves_results = pool.map(_process_group_chunk, group_chunk_args)
                
                # Add group moves to valid_moves
                for chunk_moves in group_moves_results:
                    for player_move, complete_move in chunk_moves:
                        if complete_move:  # Skip empty moves
                            valid_moves[player_move] = complete_move
        
        except Exception as e:
            print(f"Error in parallel processing: {e}. Falling back to sequential processing.")
            return self._get_valid_moves_sequential(player)
            
        return valid_moves
    
    def _find_marble_groups(self, positions: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        """Find all valid groups of 2-3 marbles."""
        if len(positions) < 2:
            return []
            
        # Convert to set for O(1) lookups
        pos_set = frozenset(positions)
        groups = []
        
        # Pre-calculate all possible offsets for 2 and 3 marble groups
        # Each tuple is (dx1, dy1, dx2, dy2) where dx2,dy2 is the offset for the third marble
        group_offsets = [
            (1, 0, 2, 0),     # right
            (1, 1, 2, 2),     # top-right
            (0, 1, 0, 2),     # top-left
        ]
        
        # Pre-allocate arrays for better memory efficiency
        group2 = [None] * 2  # For 2-marble groups
        group3 = [None] * 3  # For 3-marble groups
        
        # Process each position
        for x, y in positions:
            # Check each direction
            for dx1, dy1, dx2, dy2 in group_offsets:
                # Calculate positions for 2nd and 3rd marbles
                next_pos = (x + dx1, y + dy1)
                
                # Check for 2-marble group
                if next_pos in pos_set:
                    # Add 2-marble group
                    group2[0] = (x, y)
                    group2[1] = next_pos
                    groups.append(group2[:])
                    
                    # Check for 3-marble group
                    next_next_pos = (x + dx2, y + dy2)
                    if next_next_pos in pos_set:
                        # Add 3-marble group
                        group3[0] = (x, y)
                        group3[1] = next_pos
                        group3[2] = next_next_pos
                        groups.append(group3[:])
        
        return groups
    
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
    
    def get_state(self, fast_mode=False):
        """Get the board state as a numpy array.
        
        Args:
            fast_mode (bool): If True, only compute basic features and fill others with 0
                             for faster computation when full features aren't needed.
        
        Returns:
            np.ndarray: State representation with shape (9, 61):
                - Channel 0: Empty spaces
                - Channel 1: Black marbles
                - Channel 2: White marbles
                - Channel 3: Distance from center
                - Channel 4: Distance from edge
                - Channel 5: Friendly neighbors
                - Channel 6: Enemy neighbors
                - Channel 7: Maximum group size
                - Channel 8: Under threat
        """
        # Always create a 9-channel state
        state = np.zeros((9, 61), dtype=np.float32)
        
        # Pre-calculate player positions for both players if needed
        if not fast_mode:
            player_1_positions = []
            player_2_positions = []
            pos_to_idx = {}  # Map board positions to state indices
            rim_positions = []  # Track positions on the rim
        
        # For each valid position
        idx = 0
        for y in range(4, -5, -1):
            for x in range(-4, 5):
                pos = (x, y)
                if self.is_valid_position(pos):
                    # Set occupancy channels (0-2)
                    val = self.board[pos]
                    if val == 0:
                        state[0, idx] = 1
                    elif val == 1:
                        state[1, idx] = 1
                        if not fast_mode:
                            player_1_positions.append(pos)
                            pos_to_idx[pos] = idx
                            if max(abs(x), abs(y)) == 4:  # On rim
                                rim_positions.append((pos, idx, 1))
                    else:  # val == 2
                        state[2, idx] = 1
                        if not fast_mode:
                            player_2_positions.append(pos)
                            pos_to_idx[pos] = idx
                            if max(abs(x), abs(y)) == 4:  # On rim
                                rim_positions.append((pos, idx, 2))
                    
                    # Distance features (channels 3-4)
                    dist_from_center = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
                    state[3, idx] = dist_from_center / 4.0
                    state[4, idx] = (4 - dist_from_center) / 4.0

                    if not fast_mode:                       
                        # Neighbor counts (channels 5-6)
                        if val != 0:
                            # Count friendly and enemy neighbors (channels 5-6)
                            friendly_neighbors = 0
                            enemy_neighbors = 0
                            for dx, dy in self.directions:
                                neighbor = (x + dx, y + dy)
                                if self.is_valid_position(neighbor):
                                    neighbor_val = self.board[neighbor]
                                    if neighbor_val == val:
                                        friendly_neighbors += 1
                                    elif neighbor_val != 0:
                                        enemy_neighbors += 1
                            
                            state[5, idx] = friendly_neighbors / 6.0  # Max 6 neighbors
                            state[6, idx] = enemy_neighbors / 6.0
                    
                    idx += 1
        
        if not fast_mode:
            # Calculate groups once for each player
            groups_1 = self._find_marble_groups(player_1_positions)
            groups_2 = self._find_marble_groups(player_2_positions)
            
            # Update group membership (channel 7)
            for groups, positions in [(groups_1, player_1_positions), (groups_2, player_2_positions)]:
                for pos in positions:
                    idx = pos_to_idx[pos]
                    max_group_size = 1
                    for group in groups:
                        if pos in group:
                            max_group_size = max(max_group_size, len(group))
                    state[7, idx] = (max_group_size - 1) / 2.0
            
            # Calculate threats (channel 8) - only for rim positions
            for pos, idx, player in rim_positions:
                x, y = pos
                enemy_val = 3 - player
                
                # Get rim and inward directions
                rim_dirs = []
                inward_dirs = []
                for dx, dy in self.directions:
                    neighbor = (x + dx, y + dy)
                    if self.is_valid_position(neighbor):
                        nx, ny = neighbor
                        if max(abs(nx), abs(ny)) == 4:
                            rim_dirs.append((dx, dy))
                        else:
                            inward_dirs.append((dx, dy))
                
                # Check for threats
                is_under_threat = False
                
                # Check rim threats (2 enemy marbles in line)
                for dx, dy in rim_dirs + inward_dirs:
                    back_x, back_y = x + dx, y + dy
                    if self.is_valid_position((back_x, back_y)):
                        back2_x, back2_y = back_x + dx, back_y + dy
                        if (self.is_valid_position((back2_x, back2_y)) and
                            self.board[(back_x, back_y)] == enemy_val and
                            self.board[(back2_x, back2_y)] == enemy_val):
                            is_under_threat = True
                            break
                
                # If not under rim threat, check for expulsion threats
                if not is_under_threat:
                    for dx, dy in inward_dirs + rim_dirs:
                        front_x, front_y = x + dx, y + dy
                        if self.board[(front_x, front_y)] == player:
                            # Look for 3 enemy marbles in line
                            count = 0
                            curr_x, curr_y = front_x + dx, front_y + dy
                            while (self.is_valid_position((curr_x, curr_y)) and 
                                   self.board[(curr_x, curr_y)] == enemy_val):
                                count += 1
                                if count == 3:
                                    is_under_threat = True
                                    break
                                curr_x, curr_y = curr_x + dx, curr_y + dy
                            if is_under_threat:
                                break
                
                state[8, idx] = float(is_under_threat)
        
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

    def empty_board(self) -> None:
        """Reset the board to empty state (all zeros)."""
        self._board = np.zeros((self.size, self.size), dtype=np.int8)

    def __str__(self) -> str:
        """String representation of the board."""
        return visualize_board(self)
    
    def _get_inline_moves(self, group: List[Tuple[int, int]]) -> List[List[Tuple]]:
        """Get all valid inline moves for a group."""
        board_helper = _BoardHelper(self._board)
        return _get_inline_moves_helper(group, self._board, board_helper)

    def _get_broadside_moves(self, group: List[Tuple[int, int]]) -> List[List[Tuple]]:
        """Get all valid broadside moves for a group."""
        board_helper = _BoardHelper(self._board)
        return _get_broadside_moves_helper(group, self._board, board_helper)
    
    def flip_state_for_player_2(self, state):
        """
        Flip the state so White (player 2) sees the board as if they were Black at bottom.
        This involves:
        1. Swapping Black and White channels (channels 1 and 2)
        2. Inverting the board through central symmetry (x,y) -> (-x,-y)
        3. Maintaining distance features as they are symmetric
        4. Swapping friendly/enemy neighbor counts
        5. Flipping group and threat indicators
        """
        # Create a new array to store the flipped state
        flipped_state = np.zeros_like(state)
        
        # Create a mapping for flipped indices
        flipped_indices = np.zeros(61, dtype=np.int32)
        for idx in range(61):
            x, y = self._index_to_coord(idx)
            # Flip coordinates through center (0,0)
            flipped_indices[idx] = self._coord_to_index((-x, -y))
        
        # 1 & 2. Handle occupancy channels with position flipping
        flipped_state[0] = state[0][flipped_indices]  # Empty spaces
        flipped_state[1] = state[2][flipped_indices]  # White becomes Black
        flipped_state[2] = state[1][flipped_indices]  # Black becomes White
        
        # 3. Copy distance features (they remain the same under rotation)
        flipped_state[3] = state[3][flipped_indices]  # Distance from center
        flipped_state[4] = state[4][flipped_indices]  # Distance from edge
        
        # 4. Swap friendly/enemy neighbor counts
        flipped_state[5] = state[6][flipped_indices]  # Enemy becomes friendly
        flipped_state[6] = state[5][flipped_indices]  # Friendly becomes enemy
        
        # 5. Flip group and threat indicators
        # Group membership is independent of marble color, just flip positions
        flipped_state[7] = state[7][flipped_indices]  # Group membership (0: single, 0.5: pair, 1.0: triple)
        flipped_state[8] = state[8][flipped_indices]  # Threat indicator
        
        return flipped_state
    

    ############################################################################
    # Deprecated methods
    ############################################################################

    def _get_valid_moves_sequential(self, player: int) -> Dict[Tuple[Tuple], List[Tuple]]:
        """Sequential fallback for valid moves calculation."""
        valid_moves = {}
        
        # Find all player's marbles
        player_positions = [(x, y) for x in range(-4, 5) for y in range(-4, 5) 
                           if self.is_valid_position((x, y)) and self.board[x, y] == player]
        
        # Process single marble moves
        for pos in player_positions:
            for move in self._get_single_marble_moves(pos):
                # Single marble moves are already player-only
                valid_moves[tuple(move)] = move
        
        # Process group moves
        groups = self._find_marble_groups(player_positions)
        for group in groups:
            for move in self._get_group_moves(group):
                # Filter to include only player marbles in the key
                player_move = tuple((from_pos, to_pos) for from_pos, to_pos in move 
                                  if from_pos in group)  # Only include moves from our group
                valid_moves[player_move] = move
        
        return valid_moves
    
    def _get_group_moves(self, group: List[Tuple[int, int]]) -> List[List[Tuple]]:
        """Get valid moves for a group of marbles."""
        moves = []
        
        # Get inline moves
        if self._is_inline_group(group):
            moves.extend(self._get_inline_moves(group))
        
        # Get broadside moves
        moves.extend(self._get_broadside_moves(group))
        
        return moves
    
    def _get_single_marble_moves(self, pos: Tuple[int, int]) -> List[List[Tuple]]:
        """Get valid moves for a single marble."""
        moves = []
        x, y = pos
        
        for dx, dy in self.directions:
            new_pos = (x + dx, y + dy)
            if self.is_valid_position(new_pos) and self.board[new_pos] == 0:
                moves.append([(pos, new_pos)])  # Wrap in list to match group moves format
        
        return moves
        
