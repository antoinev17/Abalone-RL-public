"""
Optimized Abalone Board Implementation for MCTS

Key optimizations:
1. Single flat index coordinate system (0-60) - no coordinate conversions
2. Geometric action encoding for simpler, faster moves
3. JIT-compiled move execution and validation
4. Vectorized legal move generation
5. Numpy operations throughout for maximum speed
"""

import numpy as np
from typing import Tuple, List, Optional, Dict
from numba import njit
from src.utils.visualization import visualize_board
from src.environment.geometric_actions import (
    SINGLE_MARBLE, INLINE_2, LATERAL_2_RIGHT, LATERAL_2_LEFT,
    INLINE_3, LATERAL_3_RIGHT, LATERAL_3_LEFT
)


@njit
def _make_move_geometric_jit(board, player, front_marble, move_direction,
                             move_type, neighbors):
    """
    JIT-compiled function to execute a geometric move.

    Args:
        board: Board state [61] - WILL BE MODIFIED
        player: Current player (1 or 2)
        front_marble: Front marble cell index
        move_direction: Direction of movement [0-5]
        move_type: Type of move [0-6]
        neighbors: Neighbor array [61, 6]

    Returns:
        True if move was executed successfully
    """
    opponent = 3 - player

    # Get perpendicular directions
    right_dir = (move_direction + 2) % 6
    left_dir = (move_direction + 4) % 6
    back_dir = (move_direction + 3) % 6

    if move_type == SINGLE_MARBLE:
        # Single marble move - can ONLY move to empty space, CANNOT push
        if board[front_marble] != player:
            return False

        target = neighbors[front_marble, move_direction]
        if target == -1:
            return False

        if board[target] == 0:
            # Empty target - simple move
            board[target] = player
            board[front_marble] = 0
            return True

        # Single marble cannot push - this is an invalid move
        return False

    elif move_type == INLINE_2:
        # 2-marble inline
        back_marble = neighbors[front_marble, back_dir]
        if back_marble == -1 or board[back_marble] != player or board[front_marble] != player:
            return False

        # Check target
        target = neighbors[front_marble, move_direction]
        if target == -1:
            return False

        if board[target] == 0:
            # Simple push
            board[target] = player
            board[front_marble] = player
            board[back_marble] = 0
            return True
        elif board[target] == opponent:
            # Try to push opponents
            target2 = neighbors[target, move_direction]
            if target2 == -1:
                # Push 1 opponent off
                board[target] = player
                board[front_marble] = player
                board[back_marble] = 0
                return True
            elif board[target2] == 0:
                # Push 1 opponent into empty
                board[target2] = opponent
                board[target] = player
                board[front_marble] = player
                board[back_marble] = 0
                return True
            elif board[target2] == opponent:
                # 2 opponents - can't push
                return False

        return False

    elif move_type in [LATERAL_2_RIGHT, LATERAL_2_LEFT]:
        # 2-marble lateral
        perp_dir = right_dir if move_type == LATERAL_2_RIGHT else left_dir
        side_marble = neighbors[front_marble, perp_dir]

        if side_marble == -1 or board[side_marble] != player or board[front_marble] != player:
            return False

        # Check both targets
        target_front = neighbors[front_marble, move_direction]
        target_side = neighbors[side_marble, move_direction]

        if (target_front == -1 or target_side == -1 or
            board[target_front] != 0 or board[target_side] != 0):
            return False

        # Execute lateral move
        board[target_front] = player
        board[target_side] = player
        board[front_marble] = 0
        board[side_marble] = 0
        return True

    elif move_type == INLINE_3:
        # 3-marble inline
        back1 = neighbors[front_marble, back_dir]
        if back1 == -1 or board[back1] != player:
            return False

        back2 = neighbors[back1, back_dir]
        if back2 == -1 or board[back2] != player or board[front_marble] != player:
            return False

        # Check target
        target = neighbors[front_marble, move_direction]
        if target == -1:
            return False

        if board[target] == 0:
            # Simple push
            board[target] = player
            board[front_marble] = player
            board[back1] = player
            board[back2] = 0
            return True
        elif board[target] == opponent:
            # Try to push opponents (can push 1 or 2)
            target2 = neighbors[target, move_direction]
            if target2 == -1:
                # Push 1 off
                board[target] = player
                board[front_marble] = player
                board[back1] = player
                board[back2] = 0
                return True
            elif board[target2] == 0:
                # Push 1 into empty
                board[target2] = opponent
                board[target] = player
                board[front_marble] = player
                board[back1] = player
                board[back2] = 0
                return True
            elif board[target2] == opponent:
                # 2 opponents
                target3 = neighbors[target2, move_direction]
                if target3 == -1:
                    # Push 1 opponent off the edge, 1 opponent shifts
                    # The marble at target2 goes off, marble at target shifts to target2
                    board[target2] = opponent  # opponent shifts to target2
                    board[target] = player     # our marble moves to target
                    board[front_marble] = player
                    board[back1] = player
                    board[back2] = 0
                    return True
                elif board[target3] == 0:
                    # Push 2 into empty
                    board[target3] = opponent
                    board[target2] = opponent
                    board[target] = player
                    board[front_marble] = player
                    board[back1] = player
                    board[back2] = 0
                    return True

        return False

    elif move_type in [LATERAL_3_RIGHT, LATERAL_3_LEFT]:
        # 3-marble lateral
        perp_dir = right_dir if move_type == LATERAL_3_RIGHT else left_dir

        side1 = neighbors[front_marble, perp_dir]
        if side1 == -1 or board[side1] != player:
            return False

        side2 = neighbors[side1, perp_dir]
        if side2 == -1 or board[side2] != player or board[front_marble] != player:
            return False

        # Check all 3 targets
        target_front = neighbors[front_marble, move_direction]
        target_side1 = neighbors[side1, move_direction]
        target_side2 = neighbors[side2, move_direction]

        if (target_front == -1 or target_side1 == -1 or target_side2 == -1 or
            board[target_front] != 0 or board[target_side1] != 0 or board[target_side2] != 0):
            return False

        # Execute lateral move
        board[target_front] = player
        board[target_side1] = player
        board[target_side2] = player
        board[front_marble] = 0
        board[side1] = 0
        board[side2] = 0
        return True

    return False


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
        Get all valid moves for the current player using geometric encoding.
        Uses JIT-compiled version for maximum performance.

        Returns:
            np.ndarray of shape [61, 6, 7] - boolean array of legal moves
            Dimensions: [front_marble, move_direction, move_type]

            Move types:
            0: Single marble
            1: 2-marble inline
            2: 2-marble lateral right
            3: 2-marble lateral left
            4: 3-marble inline
            5: 3-marble lateral right
            6: 3-marble lateral left
        """
        # Check cache (cache is per-player)
        if player in self._move_cache:
            return self._move_cache[player]

        # Import here to avoid circular dependency
        from .geometric_moves import _jit_get_valid_moves_geometric

        # Call JIT-compiled geometric version
        legal_moves = _jit_get_valid_moves_geometric(
            self._board,
            player,
            self._neighbors
        )

        # Cache result
        self._move_cache[player] = legal_moves

        return legal_moves

    def make_move(self, front_marble: int, move_direction: int, move_type: int, validate: bool = False) -> bool:
        """
        Execute a move on the board using geometric encoding.

        Args:
            front_marble: Front marble cell index (0-60)
            move_direction: Direction of movement (0-5)
            move_type: Type of move (0-6):
                0: Single marble
                1: 2-marble inline
                2: 2-marble lateral right
                3: 2-marble lateral left
                4: 3-marble inline
                5: 3-marble lateral right
                6: 3-marble lateral left
            validate: If True, check if move is legal (slower). Default False for MCTS performance.

        Returns:
            True if move was successful, False otherwise
        """
        # Bounds check (fast, prevents crashes)
        if front_marble < 0 or front_marble >= 61:
            return False
        if move_direction < 0 or move_direction >= 6:
            return False
        if move_type < 0 or move_type >= 7:
            return False

        # Get the current player from the front marble
        player = self._board[front_marble]
        if player == 0:
            return False

        # Full validation - check THIS specific move only
        if validate:
            valid_moves = self.get_valid_moves(player)
            if not valid_moves[front_marble, move_direction, move_type]:
                return False

        # Execute the move using JIT-compiled geometric implementation
        success = _make_move_geometric_jit(
            self._board,
            player,
            front_marble,
            move_direction,
            move_type,
            self._neighbors
        )

        if success:
            self._move_cache.clear()

        return success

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

        # Create flipped index mapping using class methods
        flipped_indices = np.zeros(61, dtype=np.int32)
        for idx in range(61):
            x, y = AbaloneBoard.idx_to_hex(idx)
            flipped_hex = (-x, -y)
            flipped_indices[idx] = AbaloneBoard.hex_to_idx(flipped_hex)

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

    def flip_board_for_player_2(self) -> np.ndarray:
        """Flip the board array for player 2's perspective (180-degree rotation with player swap).

        Returns:
            np.ndarray: Flipped board array where positions are rotated and players are swapped
        """
        flipped_board = np.zeros(61, dtype=np.int8)

        # Create flipped index mapping (cached computation)
        for idx in range(61):
            x, y = AbaloneBoard.idx_to_hex(idx)
            flipped_hex = (-x, -y)
            flipped_idx = AbaloneBoard.hex_to_idx(flipped_hex)

            # Swap players: 1->2, 2->1, 0->0
            if self._board[idx] == 1:
                flipped_board[flipped_idx] = 2
            elif self._board[idx] == 2:
                flipped_board[flipped_idx] = 1
            else:
                flipped_board[flipped_idx] = 0

        return flipped_board

    def empty_board(self) -> None:
        """Reset the board to empty state (all zeros) (backward compatibility)."""
        self._board.fill(0)
        self._move_cache.clear()

    def __str__(self) -> str:
        """String representation of the board."""
        return visualize_board(self)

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
