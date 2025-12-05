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
from typing import Tuple, List, Optional, Dict, NamedTuple
from numba import njit
from src.utils.visualization import visualize_board


class MoveRecord(NamedTuple):
    """Record of cells changed by a move for efficient undo."""
    positions: Tuple[int, ...]  # Positions that changed
    old_values: Tuple[int, ...]  # Their old values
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
    """High-performance Abalone game board using flat indexing.

    Supports different board sizes based on radius:
    - radius 2: 5×5 board with 19 positions
    - radius 3: 7×7 board with 37 positions
    - radius 4: 9×9 board with 61 positions (standard)
    """

    # Class-level cache for pre-computed data (keyed by radius)
    _static_cache = {}  # radius -> {idx_to_hex, hex_to_idx, neighbors, group_composition}
    _group_directions = [0, 2, 4]  # Three unique group orientations (shared across all sizes)

    @classmethod
    def _initialize_static_data(cls, radius: int):
        """Pre-compute all static board data for a given radius.

        Args:
            radius: Board radius (2, 3, or 4)

        Returns:
            dict with keys: idx_to_hex, hex_to_idx, neighbors, group_composition, num_positions
        """
        # Check cache first
        if radius in cls._static_cache:
            return cls._static_cache[radius]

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
        idx_to_hex = []
        hex_to_idx = {}

        idx = 0
        for y in range(radius, -radius - 1, -1):  # Top to bottom
            for x in range(-radius, radius + 1):  # Left to right
                pos = (x, y)
                if cls._is_valid_hex_position(pos, radius):
                    idx_to_hex.append(pos)
                    hex_to_idx[pos] = idx
                    idx += 1

        num_positions = len(idx_to_hex)

        # Expected positions for each radius
        expected_positions = {2: 19, 3: 37, 4: 61}
        assert num_positions == expected_positions[radius], \
            f"Radius {radius} should have {expected_positions[radius]} positions, got {num_positions}"

        # Pre-compute neighbors [num_positions, 6]
        neighbors = np.full((num_positions, 6), -1, dtype=np.int8)

        for idx in range(num_positions):
            x, y = idx_to_hex[idx]
            for dir_idx, (dx, dy) in enumerate(hex_directions):
                neighbor_hex = (x + dx, y + dy)
                if neighbor_hex in hex_to_idx:
                    neighbors[idx, dir_idx] = hex_to_idx[neighbor_hex]

        # Pre-compute group compositions and move targets
        group_composition = cls._build_action_masks_for_radius(num_positions, neighbors)

        # Cache the results
        data = {
            'idx_to_hex': idx_to_hex,
            'hex_to_idx': hex_to_idx,
            'neighbors': neighbors,
            'group_composition': group_composition,
            'num_positions': num_positions
        }
        cls._static_cache[radius] = data

        return data

    @staticmethod
    def _is_valid_hex_position(pos: Tuple[int, int], radius: int = 4) -> bool:
        """Check if hexagonal position is valid for given radius.

        Args:
            pos: (x, y) position in axial coordinates
            radius: Board radius (2, 3, or 4)
        """
        x, y = pos
        steps = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
        return steps <= radius

    @classmethod
    def _build_action_masks_for_radius(cls, num_positions: int, neighbors: np.ndarray):
        """Build pre-computed group compositions for a given board size.

        Args:
            num_positions: Number of positions on the board
            neighbors: Neighbor array [num_positions, 6]

        Returns:
            Group composition array [num_positions, 3, 3, num_positions]
        """
        group_composition = np.zeros((num_positions, 3, 3, num_positions), dtype=bool)

        for cell_idx in range(num_positions):
            # Size 1 (single marble) - group direction doesn't matter
            group_composition[cell_idx, 0, 0, cell_idx] = True

            # Sizes 2 and 3 for each group direction
            for group_dir_idx, direction in enumerate(cls._group_directions):
                # Size 2: cell + one neighbor in group direction
                cell2_idx = neighbors[cell_idx, direction]
                if cell2_idx != -1:
                    group_composition[cell_idx, group_dir_idx, 1, cell_idx] = True
                    group_composition[cell_idx, group_dir_idx, 1, cell2_idx] = True

                    # Size 3: cell + two neighbors in group direction
                    cell3_idx = neighbors[cell2_idx, direction]
                    if cell3_idx != -1:
                        group_composition[cell_idx, group_dir_idx, 2, cell_idx] = True
                        group_composition[cell_idx, group_dir_idx, 2, cell2_idx] = True
                        group_composition[cell_idx, group_dir_idx, 2, cell3_idx] = True

        return group_composition

    def __init__(self, size: int = 9):
        """Initialize the board.

        Args:
            size: Board size (5, 7, or 9)
                  5 -> radius 2 (19 positions)
                  7 -> radius 3 (37 positions)
                  9 -> radius 4 (61 positions, standard Abalone)
        """
        # Map size to radius
        size_to_radius = {5: 2, 7: 3, 9: 4}
        if size not in size_to_radius:
            raise ValueError(f"Size must be 5, 7, or 9, got {size}")

        self.size = size
        self.radius = size_to_radius[size]

        # Initialize static data for this radius
        static_data = self.__class__._initialize_static_data(self.radius)

        # Store instance-specific data
        self._idx_to_hex = static_data['idx_to_hex']
        self._hex_to_idx = static_data['hex_to_idx']
        self._neighbors = static_data['neighbors']
        self._group_composition = static_data['group_composition']
        self.num_positions = static_data['num_positions']

        # Board state: flat array of positions (0=empty, 1=black, 2=white)
        self._board = np.zeros(self.num_positions, dtype=np.int8)

        # Cache for valid moves per player (cleared on board changes)
        self._move_cache = {}

        # For backward compatibility
        self.directions = [
            (1, 0),    # right
            (-1, 0),   # left
            (0, 1),    # top-left
            (0, -1),   # bottom-right
            (1, 1),    # top-right
            (-1, -1)   # bottom-left
        ]

    def initialize_board(self) -> None:
        """Set up the initial board state with marbles for different board sizes.

        Symmetric starting configuration:
        - Black marbles at bottom (player 1)
        - White marbles at top (player 2)
        - Radius 2 (5×5): 7 marbles per player
        - Radius 3 (7×7): 11 marbles per player
        - Radius 4 (9×9): 14 marbles per player (standard Abalone)
        """
        self._board.fill(0)

        # Define starting positions based on radius
        if self.radius == 2:
            # Radius 2: 5×5 board, 19 positions
            # Each player gets 7 marbles (symmetric)
            black_hex = [
                (-2, -2), (-1, -2), (0, -2),
                (-2, -1), (-1, -1), (0, -1), (1, -1)
            ]
            white_hex = [
                (0, 2), (1, 2), (2, 2),
                (-1, 1), (0, 1), (1, 1), (2, 1)
            ]

        elif self.radius == 3:
            # Radius 3: 7×7 board, 37 positions
            # Each player gets 11 marbles (symmetric and centered)
            black_hex = [
                (-3, -3), (-2, -3), (-1, -3), (0, -3),
                (-3, -2), (-2, -2), (-1, -2), (0, -2), (1, -2),
                (-1, -1), (0, -1)
            ]
            white_hex = [
                (0, 3), (1, 3), (2, 3), (3, 3),
                (-1, 2), (0, 2), (1, 2), (2, 2), (3, 2),
                (0, 1), (1, 1)
            ]

        elif self.radius == 4:
            # Radius 4: 9×9 board, 61 positions (standard Abalone)
            # Each player gets 14 marbles
            black_hex = [
                (-4, -4), (-3, -4), (-2, -4), (-1, -4), (0, -4),
                (-4, -3), (-3, -3), (-2, -3), (-1, -3), (0, -3), (1, -3),
                (-2, -2), (-1, -2), (0, -2)
            ]
            white_hex = [
                (0, 4), (1, 4), (2, 4), (3, 4), (4, 4),
                (-1, 3), (0, 3), (1, 3), (2, 3), (3, 3), (4, 3),
                (0, 2), (1, 2), (2, 2)
            ]

        else:
            raise ValueError(f"Unsupported radius: {self.radius}")

        # Place marbles on board
        for pos in black_hex:
            if pos in self._hex_to_idx:
                self._board[self._hex_to_idx[pos]] = 1

        for pos in white_hex:
            if pos in self._hex_to_idx:
                self._board[self._hex_to_idx[pos]] = 2

        self._move_cache.clear()

    def get_valid_moves(self, player: int) -> np.ndarray:
        """
        Get all valid moves for the current player using geometric encoding.
        Uses JIT-compiled version for maximum performance.

        Returns:
            np.ndarray of shape [num_positions, 6, 7] - boolean array of legal moves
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
            front_marble: Front marble cell index (0 to num_positions-1)
            move_direction: Direction of movement (0-5)
            move_type: Type of move (0-6):
                0: Single marble
                1: 2-marble inline
                2: 2-marble lateral right
                3: 2-marble lateral left
                4: 3-marble inline
                5: 3-marble lateral right
                6: 3-marble lateral left
            validate: If True, check if move is legal and raise error if not. Default False for MCTS performance.

        Returns:
            True if move was successful, False otherwise (only when validate=False)

        Raises:
            ValueError: If validate=True and the move is invalid
        """
        # Bounds check (fast, prevents crashes)
        if front_marble < 0 or front_marble >= self.num_positions:
            if validate:
                raise ValueError(
                    f"front_marble {front_marble} out of range [0, {self.num_positions-1}] "
                    f"for board size {self.size}"
                )
            return False

        if move_direction < 0 or move_direction >= 6:
            if validate:
                raise ValueError(f"move_direction {move_direction} out of range [0, 5]")
            return False

        if move_type < 0 or move_type >= 7:
            if validate:
                raise ValueError(f"move_type {move_type} out of range [0, 6]")
            return False

        # Get the current player from the front marble
        player = self._board[front_marble]
        if player == 0:
            if validate:
                raise ValueError(
                    f"No marble at position {front_marble} to move "
                    f"(board[{front_marble}] = {player})"
                )
            return False

        # Full validation - check THIS specific move only
        if validate:
            valid_moves = self.get_valid_moves(player)
            if not valid_moves[front_marble, move_direction, move_type]:
                # Get marble counts for context
                black_count = np.count_nonzero(self._board == 1)
                white_count = np.count_nonzero(self._board == 2)

                raise ValueError(
                    f"Invalid move for player {player}!\n"
                    f"  Front marble: {front_marble}\n"
                    f"  Direction: {move_direction}\n"
                    f"  Move type: {move_type}\n"
                    f"  Board state: B={black_count}, W={white_count}\n"
                    f"  This move is not in the valid moves set."
                )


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
        elif validate:
            # Move validation passed but execution failed - this indicates a bug
            raise RuntimeError(
                f"Move execution failed after validation passed!\n"
                f"  This indicates a bug in the move execution logic.\n"
                f"  Player: {player}\n"
                f"  Front marble: {front_marble}\n"
                f"  Direction: {move_direction}\n"
                f"  Move type: {move_type}"
            )

        return success

    def save_state(self) -> np.ndarray:
        """
        Save current board state for later restoration.

        Returns:
            Copy of the board array for use with unmake_move()
        """
        return self._board.copy()

    def make_move_reversible(self, front_marble: int, move_direction: int, move_type: int) -> Optional[np.ndarray]:
        """
        Execute a move and return full board state for reversal.

        Simple, correct implementation that saves full board state.
        Still faster than copy() because we don't create a new AbaloneBoard object.

        Args:
            front_marble: Front marble cell index
            move_direction: Direction of movement (0-5)
            move_type: Type of move (0-6)

        Returns:
            Copy of board state before move, or None if move failed
        """
        # Save full board state
        board_before = self._board.copy()

        # Make the move
        player = self._board[front_marble]
        if player == 0:
            return None

        success = _make_move_geometric_jit(
            self._board,
            player,
            front_marble,
            move_direction,
            move_type,
            self._neighbors
        )

        if not success:
            # Restore if failed
            self._board[:] = board_before
            return None

        self._move_cache.clear()
        return board_before

    def unmake_move(self, board_state: np.ndarray) -> None:
        """
        Restore board to a previous state.

        Args:
            board_state: Board array from make_move_reversible()
        """
        self._board[:] = board_state
        self._move_cache.clear()

    def get_state(self, fast_mode=False) -> np.ndarray:
        """
        Get the board state for neural network input.

        Returns:
            np.ndarray of shape (9, num_positions) with channels:
                0: Empty spaces
                1: Black marbles (player 1)
                2: White marbles (player 2)
                3: Distance from center
                4: Distance from edge
                5-8: Additional features (if not fast_mode)
        """
        state = np.zeros((9, self.num_positions), dtype=np.float32)

        # Channels 0-2: Occupancy (one-hot encoding)
        state[0] = (self._board == 0).astype(np.float32)
        state[1] = (self._board == 1).astype(np.float32)
        state[2] = (self._board == 2).astype(np.float32)

        # Channels 3-4: Distance features (pre-computed would be even faster)
        for idx in range(self.num_positions):
            x, y = self._idx_to_hex[idx]
            dist_from_center = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
            state[3, idx] = dist_from_center / self.radius
            state[4, idx] = (self.radius - dist_from_center) / self.radius

        if not fast_mode:
            # Channels 5-6: Neighbor counts
            for idx in range(self.num_positions):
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
        new_board = AbaloneBoard(size=self.size)
        new_board._board = self._board.copy()
        # Cache is already empty from __init__, but clear it to be explicit
        new_board._move_cache.clear()
        return new_board

    def flip_state_for_player_2(self, state: np.ndarray) -> np.ndarray:
        """Flip the state for player 2's perspective (180-degree rotation).

        Works with any board size.
        """
        flipped_state = np.zeros_like(state)

        # Create flipped index mapping using instance data
        flipped_indices = np.zeros(self.num_positions, dtype=np.int32)
        for idx in range(self.num_positions):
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

    def swap_colors(self) -> np.ndarray:
        """Swap player colors (1<->2) without rotating board.

        This is used for canonical form when combined with random symmetries.
        The network always sees the current player as "1" (Black).

        Returns:
            np.ndarray: Board with colors swapped
        """
        swapped_board = self._board.copy()
        # Swap 1->2 and 2->1, leave 0 unchanged
        swapped_board[self._board == 1] = 2
        swapped_board[self._board == 2] = 1
        return swapped_board

    def flip_board_for_player_2(self) -> np.ndarray:
        """Flip the board array for player 2's perspective (180-degree rotation with player swap).

        DEPRECATED: Use swap_colors() instead when using random symmetries in MCTS.
        This method combines rotation and color swap, which is too rigid.

        Works with any board size.

        Returns:
            np.ndarray: Flipped board array where positions are rotated and players are swapped
        """
        flipped_board = np.zeros(self.num_positions, dtype=np.int8)

        # Create flipped index mapping using instance data
        for idx in range(self.num_positions):
            x, y = self._idx_to_hex[idx]
            flipped_hex = (-x, -y)
            flipped_idx = self._hex_to_idx[flipped_hex]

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
    def idx_to_hex(cls, idx: int, radius: int = 4) -> Tuple[int, int]:
        """Convert flat index to hex coordinates (for debugging).

        Args:
            idx: Flat index
            radius: Board radius (default 4 for standard board)
        """
        if radius not in cls._static_cache:
            cls._initialize_static_data(radius)
        return cls._static_cache[radius]['idx_to_hex'][idx]

    @classmethod
    def hex_to_idx(cls, hex_pos: Tuple[int, int], radius: int = 4) -> int:
        """Convert hex coordinates to flat index (for setup).

        Args:
            hex_pos: Hex coordinates (x, y)
            radius: Board radius (default 4 for standard board)
        """
        if radius not in cls._static_cache:
            cls._initialize_static_data(radius)
        return cls._static_cache[radius]['hex_to_idx'][hex_pos]

    @classmethod
    def flip_action_for_player_2(cls, action_idx: int, radius: int = 4) -> int:
        """
        Flip action from player 2's canonical perspective to real board space.

        When board is flipped for player 2:
        - Position (x, y) becomes (-x, -y)
        - Direction d becomes (d + 3) % 6 (opposite direction)
        - Move type stays the same

        This is the canonical method used by both AbaloneEnv and AlphaZeroTrainer.

        Args:
            action_idx: Action in canonical space (geometric encoding)
            radius: Board radius (2 for size 5, 3 for size 7, 4 for size 9)

        Returns:
            Action in real board space
        """
        # Decode action: action = front_marble * 42 + move_direction * 7 + move_type
        front_marble = action_idx // 42
        remainder = action_idx % 42
        move_direction = remainder // 7
        move_type = remainder % 7

        # Flip front marble position (180° rotation)
        hex_pos = cls.idx_to_hex(front_marble, radius=radius)
        flipped_hex = (-hex_pos[0], -hex_pos[1])
        flipped_front_marble = cls.hex_to_idx(flipped_hex, radius=radius)

        # Flip direction (opposite direction)
        flipped_direction = (move_direction + 3) % 6

        # Move type stays the same (geometric encoding is symmetric)
        flipped_move_type = move_type

        # Encode flipped action
        return flipped_front_marble * 42 + flipped_direction * 7 + flipped_move_type
