"""
Game interface for AlphaZero MCTS.

This class wraps the Abalone board to provide the interface expected by
the MCTS algorithm, following the pattern from alpha-zero-general.

Performance optimizations:
- Fast shallow copying instead of deepcopy for board states
- Direct numpy array access for marble counting
- Lazy evaluation of game-ending conditions
- Only process non-zero policy entries in symmetries
"""

import numpy as np

from src.environment.board import AbaloneBoard
from src.environment.symmetry_geometric import GeometricSymmetry


class AbaloneGame:
    """
    Game interface for AlphaZero MCTS.

    Provides methods required by MCTS:
    - State representation and manipulation
    - Action validity checking
    - Game outcome determination
    - Canonical form (current player perspective)
    - Symmetries for data augmentation
    """

    def __init__(self, board_size=9):
        """
        Initialize game with board and symmetry handler.

        Args:
            board_size: Board size (5, 7, or 9) - default 9
        """
        self.size = board_size
        # Calculate positions and action size based on board size
        num_positions = {5: 19, 7: 37, 9: 61}[board_size]
        self.board_size = num_positions
        self.action_size = num_positions * 6 * 7  # positions * directions * move types
        self.symmetry = GeometricSymmetry(board_size=board_size)

    def getInitBoard(self):
        """
        Return the initial board state.

        Returns:
            AbaloneBoard: Fresh board in starting position

        Note: For random starting player, use getInitBoardAndPlayer() instead.
        """
        board = AbaloneBoard(size=self.size)
        board.initialize_board()  # Set up initial marble positions
        return board

    def getInitBoardAndPlayer(self):
        """
        Return the initial board state with randomized starting player.

        This matches the behavior of AbaloneEnv.reset() for consistency.

        Returns:
            tuple: (board, starting_player)
                - board: AbaloneBoard in starting position
                - starting_player: 1 or 2 (randomly chosen)
        """
        board = self.getInitBoard()
        starting_player = np.random.choice([1, 2])
        return board, starting_player

    def getBoardSize(self):
        """
        Return the board dimensions.

        Returns:
            tuple: (61,) for the flattened hexagonal board
        """
        return (self.board_size,)

    def getActionSize(self):
        """
        Return the number of possible actions.

        Returns:
            int: 2562 (geometric action space)
        """
        return self.action_size

    def getNextState(self, board, player, action):
        """
        Execute an action and return the resulting state.

        Args:
            board: AbaloneBoard instance
            player: Current player (1=Black, 2=White)
            action: Action index in [0, 2561]

        Returns:
            tuple: (next_board, next_player)

        Raises:
            ValueError: If action is invalid for the current board state
        """
        # Validate action is in valid range
        if action < 0 or action >= self.action_size:
            raise ValueError(
                f"Action {action} out of range [0, {self.action_size-1}] "
                f"for board size {self.size}"
            )

        # Validate action is legal for current player
        valid_moves = self.getValidMoves(board, player)
        if not valid_moves[action]:
            # Decode action for error message
            front_marble = action // 42
            remainder = action % 42
            move_direction = remainder // 7
            move_type = remainder % 7

            # Get marble counts for context
            black_count = np.count_nonzero(board._board == 1)
            white_count = np.count_nonzero(board._board == 2)

            raise ValueError(
                f"Invalid move attempted!\n"
                f"  Player: {player}\n"
                f"  Action: {action} (marble={front_marble}, dir={move_direction}, type={move_type})\n"
                f"  Board state: B={black_count}, W={white_count}\n"
                f"  Board hash: {self.stringRepresentation(board)[:32].hex()}"
            )

        # PERFORMANCE: Use fast shallow copy for board state only
        # AbaloneBoard has minimal state - just _board array and caches
        next_board = AbaloneBoard(size=self.size)
        next_board._board = board._board.copy()  # Fast numpy copy
        # Don't copy caches - they'll be regenerated if needed

        # Decode flat action to (front_marble, direction, move_type)
        # Action encoding: front_marble * 42 + direction * 7 + move_type
        # Total: 61 * 6 * 7 = 2562
        front_marble = action // 42
        remainder = action % 42
        move_direction = remainder // 7
        move_type = remainder % 7

        # Execute the move (we already validated, so this should succeed)
        success = next_board.make_move(front_marble, move_direction, move_type, validate=False)

        # Double-check that move succeeded (should never fail after validation)
        if not success:
            raise RuntimeError(
                f"Move execution failed after validation!\n"
                f"  This indicates a bug in the move validation or execution logic.\n"
                f"  Action: {action} (marble={front_marble}, dir={move_direction}, type={move_type})\n"
                f"  Player: {player}"
            )

        # Switch player
        next_player = 3 - player  # Toggle between 1 and 2

        return next_board, next_player

    def getValidMoves(self, board, player):
        """
        Get binary mask of valid moves for the current player.

        Args:
            board: AbaloneBoard instance
            player: Current player (1=Black, 2=White)

        Returns:
            np.ndarray: Binary array [action_size] where 1=valid, 0=invalid
        """
        # get_valid_moves returns (61, 6, 7) - flatten to (2562,)
        valid_moves_3d = board.get_valid_moves(player)
        return valid_moves_3d.flatten().astype(np.uint8)

    def getGameEnded(self, board, player):
        """
        Check if game has ended and return outcome from current player's perspective.

        Args:
            board: AbaloneBoard instance
            player: Current player (1=Black, 2=White)

        Returns:
            float:
                0 if game continues
                +1 if current player won
                -1 if current player lost
        """
        # PERFORMANCE: Fast marble counting using direct board access
        # Count 1s (black) and 2s (white) in the flat board array
        black_count = np.count_nonzero(board._board == 1)
        white_count = np.count_nonzero(board._board == 2)

        # Get win threshold based on board size
        # Size 5: 7 marbles, lose when <4 (lost 3+)
        # Size 7: 11 marbles, lose when <6 (lost 5+)
        # Size 9: 14 marbles, lose when <8 (lost 6+)
        size_to_threshold = {5: 4, 7: 6, 9: 8}
        threshold = size_to_threshold[self.size]

        # Check win conditions
        if black_count <= threshold:
            # Black lost
            return -1.0 if player == 1 else 1.0
        elif white_count <= threshold:
            # White lost
            return 1.0 if player == 1 else -1.0

        # Game continues
        # NOTE: Stalemate (no valid moves) is impossible in Abalone.
        # If a player has marbles and hasn't lost by count, they can always move.
        # If the game doesn't end naturally, it will hit the move limit.
        return 0

    def getCanonicalForm(self, board, player):
        """
        Return board from current player's perspective.

        For AlphaZero, the network always sees the board as if it's playing
        as "Player 1". When it's Player 2's turn, we swap colors (not rotate).

        Combined with random symmetries in MCTS, this provides full diversity
        without the rigid 180° rotation that caused mirror-play issues.

        Args:
            board: AbaloneBoard instance
            player: Current player (1=Black, 2=White)

        Returns:
            AbaloneBoard: Board from current player's perspective
        """
        if player == 1:
            # Black's turn - return copy for consistency
            canonical_board = AbaloneBoard(size=self.size)
            canonical_board._board = board._board.copy()
            return canonical_board
        else:
            # White's turn - swap colors so White appears as "Black"
            # Random symmetries in MCTS provide orientation diversity
            canonical_board = AbaloneBoard(size=self.size)
            canonical_board._board = board.swap_colors()
            return canonical_board

    def stringRepresentation(self, board):
        """
        Return a hashable string representation of the board state.

        Used by MCTS for caching visited states.

        Args:
            board: AbaloneBoard instance

        Returns:
            str: Unique string identifying this board state
        """
        # Use the board's internal array representation
        return board._board.tobytes()

    def getSymmetries(self, board, pi):
        """
        Return all symmetric variations of (board, policy) pairs.

        AlphaZero uses symmetries to augment training data.
        For Abalone, we have 12 symmetries (6 rotations + 6 reflections).

        PERFORMANCE NOTE: This is called during training data collection,
        not during MCTS search, so it's less performance-critical.

        Args:
            board: AbaloneBoard instance
            pi: Policy vector [action_size]

        Returns:
            list: [(board_i, pi_i), ...] for all symmetries
        """
        symmetries = []

        # Get the board's flat state (61-element array)
        board_state = board._board.copy()

        # Apply each of the 12 symmetries
        # 0-5: Rotations by k*60° (k=0,1,2,3,4,5)
        # 6-11: Reflection then rotation by k*60° (k=0,1,2,3,4,5)
        for symmetry_id in range(12):
            # Create transformed board and policy
            transformed_board = AbaloneBoard(size=board.size)
            transformed_pi = np.zeros_like(pi)

            # PERFORMANCE: Only transform non-zero policy entries
            # Instead of looping through all 2562 actions
            nonzero_indices = np.nonzero(pi)[0]
            for action_idx in nonzero_indices:
                # Apply symmetry to action
                _, transformed_action = self.symmetry.apply_symmetry(
                    board_state, action_idx, symmetry_id
                )
                if transformed_action != -1:  # Valid transformation
                    transformed_pi[transformed_action] = pi[action_idx]

            # Transform the board state using apply_symmetry
            transformed_state, _ = self.symmetry.apply_symmetry(
                board_state, 0, symmetry_id  # Use dummy action 0
            )
            transformed_board._board = transformed_state

            symmetries.append((transformed_board, transformed_pi))

        return symmetries

    def display(self, board):
        """
        Print a human-readable representation of the board.

        Args:
            board: AbaloneBoard instance
        """
        print(board)
