"""
Optimized Abalone Board Implementation for MCTS

Key optimizations:
1. Single flat index coordinate system (0-60) - no coordinate conversions
2. Pre-computed group compositions and move targets
3. Vectorized legal move generation
4. Numpy operations throughout for maximum speed
"""

import numpy as np
from typing import Tuple, List, Optional, Dict
from numba import njit
from utils.visualization import visualize_board


@njit
def _jit_check_inline_2(board, neighbors, neighbors_1, neighbors_2, cell1, cell2, move_dir, opponent):
    """JIT-compiled inline move checker for 2 marbles."""
    # Determine front cell
    if neighbors_1[move_dir] == cell2:
        front = cell2
    elif neighbors_2[move_dir] == cell1:
        front = cell1
    else:
        return False

    next_idx = neighbors[front, move_dir]
    if next_idx == -1:
        return False

    next_val = board[next_idx]
    if next_val == 0:
        return True

    if next_val == opponent:
        # Check behind the opponent
        behind_idx = neighbors[next_idx, move_dir]
        if behind_idx == -1:
            return True  # Pushing off edge
        return board[behind_idx] == 0

    return False


@njit
def _jit_check_inline_3(board, neighbors, neighbors_1, neighbors_2, neighbors_3,
                        cell1, cell2, cell3, move_dir, opponent):
    """JIT-compiled inline move checker for 3 marbles."""
    # Determine front cell
    if neighbors_1[move_dir] == cell2 and neighbors_2[move_dir] == cell3:
        front = cell3
    elif neighbors_3[move_dir] == cell2 and neighbors_2[move_dir] == cell1:
        front = cell1
    else:
        return False

    next_idx = neighbors[front, move_dir]
    if next_idx == -1:
        return False

    next_val = board[next_idx]
    if next_val == 0:
        return True

    if next_val == opponent:
        # Can push 1 or 2 opponents
        check_idx = neighbors[next_idx, move_dir]
        if check_idx == -1:
            return True  # Pushing 1 opponent off edge

        if board[check_idx] == opponent:
            # Two opponents - check behind second
            behind_idx = neighbors[check_idx, move_dir]
            if behind_idx == -1:
                return True  # Pushing 2 opponents off edge
            return board[behind_idx] == 0
        else:
            # One opponent, space behind
            return board[check_idx] == 0

    return False


@njit
def _jit_get_valid_moves(board, player, neighbors, group_directions):
    """JIT-compiled valid move generation."""
    legal_moves = np.zeros((61, 3, 3, 6), dtype=np.bool_)
    opponent = 3 - player

    # Find player's marbles
    my_cells = []
    for idx in range(61):
        if board[idx] == player:
            my_cells.append(idx)

    # Process each marble
    for cell_idx in my_cells:
        cell_neighbors = neighbors[cell_idx]

        # Single marble moves
        for move_dir in range(6):
            target_idx = cell_neighbors[move_dir]
            if target_idx != -1 and board[target_idx] == 0:
                legal_moves[cell_idx, 0, 0, move_dir] = True

        # Group moves
        for group_dir_idx in range(3):
            actual_group_dir = group_directions[group_dir_idx]
            second_cell = cell_neighbors[actual_group_dir]

            if second_cell == -1 or board[second_cell] != player:
                continue

            second_neighbors = neighbors[second_cell]

            # 2-marble inline moves
            for inline_dir in (actual_group_dir, (actual_group_dir + 3) % 6):
                if _jit_check_inline_2(board, neighbors, cell_neighbors, second_neighbors,
                                      cell_idx, second_cell, inline_dir, opponent):
                    legal_moves[cell_idx, group_dir_idx, 1, inline_dir] = True

            # 2-marble broadside moves
            for move_dir in range(6):
                if move_dir == actual_group_dir or move_dir == (actual_group_dir + 3) % 6:
                    continue
                target1 = cell_neighbors[move_dir]
                target2 = second_neighbors[move_dir]
                if target1 >= 0 and target2 >= 0:
                    if board[target1] == 0 and board[target2] == 0:
                        legal_moves[cell_idx, group_dir_idx, 1, move_dir] = True

            # 3-marble group
            third_cell = second_neighbors[actual_group_dir]
            if third_cell == -1 or board[third_cell] != player:
                continue

            third_neighbors = neighbors[third_cell]

            # 3-marble inline moves
            for inline_dir in (actual_group_dir, (actual_group_dir + 3) % 6):
                if _jit_check_inline_3(board, neighbors, cell_neighbors, second_neighbors, third_neighbors,
                                      cell_idx, second_cell, third_cell, inline_dir, opponent):
                    legal_moves[cell_idx, group_dir_idx, 2, inline_dir] = True

            # 3-marble broadside moves
            for move_dir in range(6):
                if move_dir == actual_group_dir or move_dir == (actual_group_dir + 3) % 6:
                    continue
                target1 = cell_neighbors[move_dir]
                target2 = second_neighbors[move_dir]
                target3 = third_neighbors[move_dir]
                if target1 >= 0 and target2 >= 0 and target3 >= 0:
                    if board[target1] == 0 and board[target2] == 0 and board[target3] == 0:
                        legal_moves[cell_idx, group_dir_idx, 2, move_dir] = True

    return legal_moves


class AbaloneBoard:
    """High-performance Abalone game board using flat indexing."""

    # Class-level pre-computed data (shared across all instances)
    _initialized = False
    _idx_to_hex = None  # For visualization only
    _hex_to_idx = None  # For initialization only
    _neighbors = None  # [61, 6] neighbor indices (-1 for invalid)
    _group_composition = None  # [61, 3, 3, 61] - which cells form each group
    _group_directions = None  # [0, 2, 4] - three unique group orientations

    @classmethod
    def _initialize_static_data(cls):
        """Pre-compute all static board data (called once)."""
        if cls._initialized:
            return

        # Hexagonal directions: right, top-right, top-left, left, bottom-left, bottom-right
        hex_directions = [
            (1, 0),    # 0: right
            (1, 1),    # 1: top-right
            (0, 1),    # 2: top-left
            (-1, 0),   # 3: left
            (-1, -1),  # 4: bottom-left
            (0, -1)    # 5: bottom-right
        ]

        # Build coordinate mappings
        cls._idx_to_hex = []
        cls._hex_to_idx = {}

        idx = 0
        for y in range(4, -5, -1):  # Top to bottom
            for x in range(-4, 5): # Left to right
                pos = (x, y)
                if cls._is_valid_hex_position(pos):
                    cls._idx_to_hex.append(pos)
                    cls._hex_to_idx[pos] = idx
                    idx += 1

        assert len(cls._idx_to_hex) == 61, "Should have exactly 61 positions"

        # Pre-compute neighbors [61, 6]
        cls._neighbors = np.full((61, 6), -1, dtype=np.int8)

        for idx in range(61):
            x, y = cls._idx_to_hex[idx]
            for dir_idx, (dx, dy) in enumerate(hex_directions):
                neighbor_hex = (x + dx, y + dy)
                if neighbor_hex in cls._hex_to_idx:
                    cls._neighbors[idx, dir_idx] = cls._hex_to_idx[neighbor_hex]

        # Group directions: use only 3 directions for pre-computation
        # This allows finding groups starting from the top-left marble
        cls._group_directions = [0, 2, 4]  # For reference: right, top-left, bottom-left

        # Pre-compute group compositions and move targets
        cls._build_action_masks()

        cls._initialized = True

    @staticmethod
    def _is_valid_hex_position(pos: Tuple[int, int]) -> bool:
        """Check if hexagonal position is valid."""
        x, y = pos
        steps = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
        return steps <= 4

    @classmethod
    def _build_action_masks(cls):
        """Build pre-computed group compositions."""
        cls._group_composition = np.zeros((61, 3, 3, 61), dtype=bool)

        for cell_idx in range(61):
            # Size 1 (single marble) - group direction doesn't matter
            cls._group_composition[cell_idx, 0, 0, cell_idx] = True

            # Sizes 2 and 3 for each group direction
            for group_dir_idx, direction in enumerate(cls._group_directions):
                # Size 2: cell + one neighbor in group direction
                cell2_idx = cls._neighbors[cell_idx, direction]
                if cell2_idx != -1:
                    cls._group_composition[cell_idx, group_dir_idx, 1, cell_idx] = True
                    cls._group_composition[cell_idx, group_dir_idx, 1, cell2_idx] = True

                    # Size 3: cell + two neighbors in group direction
                    cell3_idx = cls._neighbors[cell2_idx, direction]
                    if cell3_idx != -1:
                        cls._group_composition[cell_idx, group_dir_idx, 2, cell_idx] = True
                        cls._group_composition[cell_idx, group_dir_idx, 2, cell2_idx] = True
                        cls._group_composition[cell_idx, group_dir_idx, 2, cell3_idx] = True

    def __init__(self, size: int = 9):
        """Initialize the board."""
        if size != 9:
            raise ValueError("Only size 9 is supported")

        # Initialize static data if needed
        self.__class__._initialize_static_data()

        # Board state: flat array of 61 positions (0=empty, 1=black, 2=white)
        self._board = np.zeros(61, dtype=np.int8)

        # Cache for valid moves per player (cleared on board changes)
        self._move_cache = {}

        # For backward compatibility
        self.size = size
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
        self._board.fill(0)

        # Black marbles (1) - use hex coordinates then convert
        black_hex = [
            (-4, -4), (-3, -4), (-2, -4), (-1, -4), (0, -4),
            (-4, -3), (-3, -3), (-2, -3), (-1, -3), (0, -3), (1, -3),
            (-2, -2), (-1, -2), (0, -2)
        ]

        # White marbles (2)
        white_hex = [
            (0, 4), (1, 4), (2, 4), (3, 4), (4, 4),
            (-1, 3), (0, 3), (1, 3), (2, 3), (3, 3), (4, 3),
            (0, 2), (1, 2), (2, 2)
        ]

        for pos in black_hex:
            self._board[self._hex_to_idx[pos]] = 1

        for pos in white_hex:
            self._board[self._hex_to_idx[pos]] = 2

        self._move_cache.clear()

    def get_valid_moves(self, player: int) -> np.ndarray:
        """
        Get all valid moves for the current player.
        Uses JIT-compiled version for maximum performance.

        Returns:
            np.ndarray of shape [61, 3, 3, 6] - boolean array of legal moves
            Dimensions: [starting_cell, group_direction, group_size, move_direction]
        """
        # Check cache (cache is per-player)
        if player in self._move_cache:
            return self._move_cache[player]

        # Call JIT-compiled version
        legal_moves = _jit_get_valid_moves(
            self._board,
            player,
            self._neighbors,
            self._group_directions
        )

        # Cache result
        self._move_cache[player] = legal_moves

        return legal_moves

    def _is_move_valid(self, cell_idx: int, group_dir_idx: int, group_size_idx: int, move_dir: int, player: int) -> bool:
        """
        Check if a SPECIFIC move is valid. Much faster than generating all moves.

        Returns:
            True if this exact move is legal, False otherwise
        """
        board = self._board
        opponent = 3 - player
        neighbors = self._neighbors[cell_idx]

        # Single marble move
        if group_size_idx == 0:
            target_idx = neighbors[move_dir]
            if target_idx == -1:
                return False
            return board[target_idx] == 0

        # Group moves (2 or 3 marbles)
        actual_group_dir = self._group_directions[group_dir_idx]

        # Check if group exists
        second_cell = neighbors[actual_group_dir]
        if second_cell == -1 or board[second_cell] != player:
            return False

        # 2-marble group
        if group_size_idx == 1:
            # Check if inline or broadside
            is_inline = (move_dir == actual_group_dir or move_dir == (actual_group_dir + 3) % 6)

            if is_inline:
                return self._check_inline_move_fast(cell_idx, second_cell, move_dir, player, opponent)
            else:
                # Broadside: check targets are empty
                target1 = neighbors[move_dir]
                target2 = self._neighbors[second_cell, move_dir]
                if target1 == -1 or target2 == -1:
                    return False
                return board[target1] == 0 and board[target2] == 0

        # 3-marble group
        else:  # group_size_idx == 2
            third_cell = self._neighbors[second_cell, actual_group_dir]
            if third_cell == -1 or board[third_cell] != player:
                return False

            # Check if inline or broadside
            is_inline = (move_dir == actual_group_dir or move_dir == (actual_group_dir + 3) % 6)

            if is_inline:
                return self._check_inline_move_3marbles(cell_idx, second_cell, third_cell, move_dir, player, opponent)
            else:
                # Broadside: check targets are empty
                target1 = neighbors[move_dir]
                target2 = self._neighbors[second_cell, move_dir]
                target3 = self._neighbors[third_cell, move_dir]
                if target1 == -1 or target2 == -1 or target3 == -1:
                    return False
                return board[target1] == 0 and board[target2] == 0 and board[target3] == 0

    def _check_inline_move_fast(self, cell1: int, cell2: int, move_dir: int, player: int, opponent: int) -> bool:
        """Check inline move for 2-marble group. No numpy calls."""
        board = self._board

        # Determine which cell is front (in direction of movement)
        if self._neighbors[cell1, move_dir] == cell2:
            # cell1 -> cell2, so cell2 is front
            front = cell2
        elif self._neighbors[cell2, move_dir] == cell1:
            # cell2 -> cell1, so cell1 is front
            front = cell1
        else:
            return False  # Not inline

        # Check what's in front
        next_idx = self._neighbors[front, move_dir]
        if next_idx == -1:
            return False  # Can't move off board without pushing

        next_val = board[next_idx]

        # Empty: simple move
        if next_val == 0:
            return True

        # Opponent: check if we can push
        if next_val == opponent:
            # Check if there's 1 opponent and space/edge behind
            behind_idx = self._neighbors[next_idx, move_dir]
            if behind_idx == -1:
                return True  # Expulsion
            return board[behind_idx] == 0

        return False  # Our own marble

    def _check_inline_move_3marbles(self, cell1: int, cell2: int, cell3: int,
                                     move_dir: int, player: int, opponent: int) -> bool:
        """Check inline move for 3-marble group. No numpy calls."""
        board = self._board

        # Determine front cell
        front = None
        if self._neighbors[cell1, move_dir] == cell2 and self._neighbors[cell2, move_dir] == cell3:
            front = cell3  # cell1 -> cell2 -> cell3
        elif self._neighbors[cell3, move_dir] == cell2 and self._neighbors[cell2, move_dir] == cell1:
            front = cell1  # cell3 -> cell2 -> cell1
        else:
            return False  # Not inline

        # Check what's in front
        next_idx = self._neighbors[front, move_dir]
        if next_idx == -1:
            return False

        next_val = board[next_idx]

        if next_val == 0:
            return True

        if next_val == opponent:
            # Can push 1 or 2 opponents
            opp_count = 1
            check_idx = self._neighbors[next_idx, move_dir]

            if check_idx != -1 and board[check_idx] == opponent:
                opp_count = 2
                check_idx = self._neighbors[check_idx, move_dir]

            # Check space/edge behind opponents
            if check_idx == -1:
                return True  # Expulsion
            return board[check_idx] == 0

        return False

    def _check_inline_move_valid(
        self,
        cell_idx: int,
        group_dir_idx: int,
        group_size_idx: int,
        move_dir: int,
        player: int,
        opponent: int
    ) -> bool:
        """Check if an inline move is valid (includes both simple and push moves)."""
        group_size = group_size_idx + 1

        # Get group cells
        group_mask = self._group_composition[cell_idx, group_dir_idx, group_size_idx]
        group_cells = np.where(group_mask)[0]

        # Find front cell (the one that doesn't have a group neighbor in move direction)
        front_idx = None
        for idx in group_cells:
            neighbor_idx = self._neighbors[idx, move_dir]
            # If this neighbor is not in the group, this is the front cell
            if neighbor_idx == -1 or neighbor_idx not in group_cells:
                front_idx = idx
                break

        if front_idx is None:
            return False  # Shouldn't happen

        # Check what's in front of the group
        next_idx = self._neighbors[front_idx, move_dir]

        # Case 1: Moving off the board (invalid for inline move without pushing)
        if next_idx == -1:
            return False

        next_value = self._board[next_idx]

        # Case 2: Empty space in front - simple inline move
        if next_value == 0:
            return True

        # Case 3: Opponent marbles in front - check if we can push
        if next_value == opponent:
            # Count opponents in a line
            opponent_count = 0
            current_idx = next_idx

            while current_idx != -1 and self._board[current_idx] == opponent:
                opponent_count += 1
                if opponent_count >= group_size:
                    return False  # Too many opponents, can't push
                current_idx = self._neighbors[current_idx, move_dir]

            # Check space/edge behind opponents
            if current_idx == -1:
                return True  # Pushing off board (expulsion)

            return self._board[current_idx] == 0  # Space is empty

        # Case 4: Our own marble in front - invalid (group should have included it)
        return False

    def _check_push_move(
        self,
        cell_idx: int,
        group_dir_idx: int,
        group_size_idx: int,
        move_dir: int,
        my_marbles: np.ndarray,
        opponent_marbles: np.ndarray,
        empty: np.ndarray
    ) -> bool:
        """Check if a push move is valid."""
        group_size = group_size_idx + 1

        # Determine if this is an inline push
        actual_group_dir = self._group_directions[group_dir_idx]
        opposite_group_dir = (actual_group_dir + 3) % 6
        is_inline = (move_dir == actual_group_dir or move_dir == opposite_group_dir)

        if not is_inline:
            # Broadside move: already checked that targets aren't all empty
            # so this can't be a simple broadside move
            return False

        # Inline push: need to check if we're pushing 1-2 opponent marbles
        # Get the group cells in order (front to back relative to move direction)
        group_cells_mask = self._group_composition[cell_idx, group_dir_idx, group_size_idx]
        group_cells = np.where(group_cells_mask)[0]

        # Determine front marble (the one in the direction of movement)
        # If moving in group direction, the furthest cell is front
        # If moving opposite, the starting cell is front
        if move_dir == actual_group_dir:
            # Moving forward: last cell in group is front
            front_idx = group_cells[-1]
        else:
            # Moving backward: first cell in group is front
            front_idx = group_cells[0]

        # Check cells in front of the group
        current_idx = self._neighbors[front_idx, move_dir]
        if current_idx == -1:
            return False  # Can't push off the edge in inline move (this direction)

        # Count opponent marbles in a row
        opponent_count = 0
        check_idx = current_idx

        while check_idx != -1 and opponent_marbles[check_idx]:
            opponent_count += 1
            if opponent_count >= group_size:
                # Too many opponents, can't push
                return False
            check_idx = self._neighbors[check_idx, move_dir]

        if opponent_count == 0:
            # No opponents to push, this should have been caught as simple move
            return False

        # We found 1 or 2 opponents (less than our group size)
        # Check if there's space or edge behind them
        if check_idx == -1:
            # Pushing off the board (expulsion) - valid!
            return True

        # Check if space behind opponents is empty
        return empty[check_idx]

    def make_move(self, cell_idx: int, group_dir_idx: int, group_size_idx: int, move_dir: int, validate: bool = False) -> bool:
        """
        Execute a move on the board.

        Args:
            cell_idx: Starting cell index (0-60)
            group_dir_idx: Group direction index (0-2)
            group_size_idx: Group size index (0=1 marble, 1=2 marbles, 2=3 marbles)
            move_dir: Movement direction (0-5)
            validate: If True, check if move is legal (slower). Default False for MCTS performance.
                     WARNING: With validate=False, YOU must ensure the move is valid!
                     Only use validate=False with moves from get_valid_moves().

        Returns:
            True if move was successful, False otherwise
        """
        # Bounds check (fast, prevents crashes)
        if cell_idx < 0 or cell_idx >= 61:
            return False
        if group_dir_idx < 0 or group_dir_idx >= 3:
            return False
        if group_size_idx < 0 or group_size_idx >= 3:
            return False
        if move_dir < 0 or move_dir >= 6:
            return False

        # Get the current player from the starting cell
        player = self._board[cell_idx]
        if player == 0:
            return False

        # Full validation - check THIS specific move only (not all moves)
        if validate:
            if not self._is_move_valid(cell_idx, group_dir_idx, group_size_idx, move_dir, player):
                return False

        # Get group cells
        group_cells_mask = self._group_composition[cell_idx, group_dir_idx, group_size_idx]
        group_cells = np.where(group_cells_mask)[0]

        # Determine move type
        actual_group_dir = self._group_directions[group_dir_idx] if group_size_idx > 0 else 0
        opposite_group_dir = (actual_group_dir + 3) % 6
        is_inline = (move_dir == actual_group_dir or move_dir == opposite_group_dir)

        if is_inline and len(group_cells) >= 2:
            # Inline move - may involve pushing
            self._execute_inline_move(group_cells, move_dir, player)
        else:
            # Broadside or single marble move
            self._execute_simple_move(group_cells, move_dir)

        self._move_cache.clear()
        return True

    def _execute_simple_move(self, group_cells: np.ndarray, move_dir: int):
        """Execute a simple move (no pushing)."""
        # Move each marble in the group
        for cell_idx in group_cells:
            target_idx = self._neighbors[cell_idx, move_dir]
            if target_idx != -1:
                self._board[target_idx] = self._board[cell_idx]
                self._board[cell_idx] = 0

    def _execute_inline_move(self, group_cells: np.ndarray, move_dir: int, player: int):
        """Execute an inline move (may involve pushing opponents)."""
        opponent = 3 - player

        # Build push chain FROM BACK TO FRONT (in movement order)
        # Find which end is in the direction of movement
        # The front marble is the one whose neighbor in move_dir is NOT in the group
        if len(group_cells) > 1 and self._neighbors[group_cells[0], move_dir] == group_cells[1]:
            # First cell connects to second cell in move_dir, so first cell is back
            front_idx = group_cells[-1]
            push_chain = list(group_cells)  # Back to front: [back, ..., front]
        else:
            # Last cell is back (or single marble)
            front_idx = group_cells[0]
            push_chain = list(reversed(group_cells))  # Back to front: [back, ..., front]

        # Add opponent marbles to the front of the chain
        current_idx = self._neighbors[front_idx, move_dir]
        while current_idx != -1 and self._board[current_idx] == opponent:
            push_chain.append(current_idx)
            current_idx = self._neighbors[current_idx, move_dir]

        # Execute push from FRONT to BACK (reverse order to avoid overwriting)
        # This way we move the frontmost marble first, making space for the others
        for i in range(len(push_chain) - 1, -1, -1):
            cell_idx = push_chain[i]
            target_idx = self._neighbors[cell_idx, move_dir]

            if target_idx != -1:
                # Move marble to target
                self._board[target_idx] = self._board[cell_idx]

        # Clear the source cell of the backmost marble (which is now empty)
        # The back marble is push_chain[0]
        self._board[push_chain[0]] = 0

    def get_state(self, fast_mode=False) -> np.ndarray:
        """
        Get the board state for neural network input.

        Returns:
            np.ndarray of shape (9, 61) with channels:
                0: Empty spaces
                1: Black marbles (player 1)
                2: White marbles (player 2)
                3: Distance from center
                4: Distance from edge
                5-8: Additional features (if not fast_mode)
        """
        state = np.zeros((9, 61), dtype=np.float32)

        # Channels 0-2: Occupancy (one-hot encoding)
        state[0] = (self._board == 0).astype(np.float32)
        state[1] = (self._board == 1).astype(np.float32)
        state[2] = (self._board == 2).astype(np.float32)

        # Channels 3-4: Distance features (pre-computed would be even faster)
        for idx in range(61):
            x, y = self._idx_to_hex[idx]
            dist_from_center = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
            state[3, idx] = dist_from_center / 4.0
            state[4, idx] = (4 - dist_from_center) / 4.0

        if not fast_mode:
            # Channels 5-6: Neighbor counts
            for idx in range(61):
                if self._board[idx] != 0:
                    player = self._board[idx]
                    friendly = 0
                    enemy = 0
                    for neighbor_idx in self._neighbors[idx]:
                        if neighbor_idx != -1:
                            if self._board[neighbor_idx] == player:
                                friendly += 1
                            elif self._board[neighbor_idx] != 0:
                                enemy += 1
                    state[5, idx] = friendly / 6.0
                    state[6, idx] = enemy / 6.0

        return state

    def copy(self) -> 'AbaloneBoard':
        """Create a deep copy of the board."""
        new_board = AbaloneBoard()
        new_board._board = self._board.copy()
        # Cache is already empty from __init__, but clear it to be explicit
        new_board._move_cache.clear()
        return new_board

    def flip_state_for_player_2(self, state: np.ndarray) -> np.ndarray:
        """Flip the state for player 2's perspective (180-degree rotation)."""
        flipped_state = np.zeros_like(state)

        # Create flipped index mapping
        flipped_indices = np.zeros(61, dtype=np.int32)
        for idx in range(61):
            x, y = self._idx_to_hex[idx]
            flipped_hex = (-x, -y)
            flipped_indices[idx] = self._hex_to_idx[flipped_hex]

        # Flip occupancy with position reversal
        flipped_state[0] = state[0][flipped_indices]
        flipped_state[1] = state[2][flipped_indices]  # Swap black/white
        flipped_state[2] = state[1][flipped_indices]

        # Distance features (symmetric)
        flipped_state[3] = state[3][flipped_indices]
        flipped_state[4] = state[4][flipped_indices]

        # Neighbor counts (swap friendly/enemy)
        flipped_state[5] = state[6][flipped_indices]
        flipped_state[6] = state[5][flipped_indices]

        # Group and threat features
        flipped_state[7] = state[7][flipped_indices]
        flipped_state[8] = state[8][flipped_indices]

        return flipped_state

    def _index_to_coord(self, index: int) -> Tuple[int, int]:
        """Convert 1D index (0-60) back to axial coordinates."""
        return self._idx_to_hex[index]

    def _coord_to_index(self, coord: Tuple[int, int]) -> int:
        """Convert axial coordinates to 1D index."""
        return self._hex_to_idx[coord]

    def empty_board(self) -> None:
        """Reset the board to empty state (all zeros) (backward compatibility)."""
        self._board.fill(0)
        self._move_cache.clear()

    def __str__(self) -> str:
        """String representation of the board."""
        return visualize_board(self)

    # Helper methods for compatibility with old interface
    def get_valid_moves_list(self, player: int) -> List[Tuple]:
        """
        Get valid moves as a list of tuples (for compatibility).

        Returns:
            List of (cell_idx, group_dir_idx, group_size_idx, move_dir) tuples
        """
        legal_moves = self.get_valid_moves(player)
        move_list = []

        indices = np.argwhere(legal_moves)
        for cell_idx, group_dir_idx, group_size_idx, move_dir in indices:
            move_list.append((cell_idx, group_dir_idx, group_size_idx, move_dir))

        return move_list

    @classmethod
    def idx_to_hex(cls, idx: int) -> Tuple[int, int]:
        """Convert flat index to hex coordinates (for debugging)."""
        if not cls._initialized:
            cls._initialize_static_data()
        return cls._idx_to_hex[idx]

    @classmethod
    def hex_to_idx(cls, hex_pos: Tuple[int, int]) -> int:
        """Convert hex coordinates to flat index (for setup)."""
        if not cls._initialized:
            cls._initialize_static_data()
        return cls._hex_to_idx[hex_pos]
