"""Test Abalone push rules - especially that 1v1 pushes are NOT allowed"""

import pytest
from environment.board import AbaloneBoard
from environment.abalone_env import AbaloneEnv
from types import SimpleNamespace
import numpy as np


class TestPushRules:
    @pytest.fixture
    def env(self):
        config = SimpleNamespace()
        config.environment = SimpleNamespace()
        config.environment.board_size = 9
        return AbaloneEnv(config)

    def test_1v1_push_not_allowed(self, env):
        """Test that 1 marble cannot push 1 marble - this is NOT allowed in Abalone"""
        # Set up: 1 black marble facing 1 white marble
        env.board.empty_board()

        black_pos = (-1, 0)
        white_pos = (0, 0)

        black_idx = AbaloneBoard.hex_to_idx(black_pos)
        white_idx = AbaloneBoard.hex_to_idx(white_pos)

        env.board._board[black_idx] = 1  # Black
        env.board._board[white_idx] = 2  # White
        env.current_player = 1

        # Try to push right (direction 0) from black to white
        direction = 0  # right
        move_type = 0  # SINGLE_MARBLE

        # Check valid moves marks this as invalid
        valid_moves = env.board.get_valid_moves(1)
        is_valid = valid_moves[black_idx, direction, move_type]

        assert not is_valid, "1v1 push should NOT be marked as valid"

        # Try to execute anyway - should be rejected
        action = env.encode_action(black_idx, direction, move_type)
        state, reward, done, truncated, info = env.step(action, fast_mode=True)

        assert info.get('invalid_move', False), "1v1 push should be rejected during execution"

    def test_1v1_push_with_space_behind(self, env):
        """Test that 1 marble cannot push 1 marble even with space behind opponent"""
        env.board.empty_board()

        black_pos = (-1, 0)
        white_pos = (0, 0)
        # (1, 0) is empty

        black_idx = AbaloneBoard.hex_to_idx(black_pos)
        white_idx = AbaloneBoard.hex_to_idx(white_pos)

        env.board._board[black_idx] = 1  # Black
        env.board._board[white_idx] = 2  # White
        env.current_player = 1

        # Try to push
        valid_moves = env.board.get_valid_moves(1)
        is_valid = valid_moves[black_idx, 0, 0]  # direction 0 (right), SINGLE_MARBLE

        assert not is_valid, "1v1 push should NOT be valid even with space behind"

    def test_2v1_push_is_allowed(self, env):
        """Test that 2 marbles CAN push 1 marble - this IS allowed"""
        env.board.empty_board()

        # Place 2 black marbles and 1 white
        black1_pos = (-2, 0)
        black2_pos = (-1, 0)
        white_pos = (0, 0)

        black1_idx = AbaloneBoard.hex_to_idx(black1_pos)
        black2_idx = AbaloneBoard.hex_to_idx(black2_pos)
        white_idx = AbaloneBoard.hex_to_idx(white_pos)

        env.board._board[black1_idx] = 1
        env.board._board[black2_idx] = 1
        env.board._board[white_idx] = 2

        env.current_player = 1

        # Try 2-marble inline push
        valid_moves = env.board.get_valid_moves(1)
        is_valid = valid_moves[black2_idx, 0, 1]  # direction 0 (right), INLINE_2

        assert is_valid, "2v1 push should be valid"

        # Execute the move
        action = env.encode_action(black2_idx, 0, 1)
        state, reward, done, truncated, info = env.step(action, fast_mode=True)

        assert not info.get('invalid_move', False), "2v1 push should execute successfully"

        # Verify positions after push
        assert env.board._board[black1_idx] == 0, "Original black1 position should be empty"
        assert env.board._board[black2_idx] == 1, "Black marble should be at black2 position"
        assert env.board._board[white_idx] == 1, "Black marble should be at white position"

        pushed_white_idx = AbaloneBoard.hex_to_idx((1, 0))
        assert env.board._board[pushed_white_idx] == 2, "White marble should be pushed to (1,0)"

    def test_3v1_push_is_allowed(self, env):
        """Test that 3 marbles CAN push 1 marble"""
        env.board.empty_board()

        # Place 3 black marbles and 1 white
        black1_pos = (-3, 0)
        black2_pos = (-2, 0)
        black3_pos = (-1, 0)
        white_pos = (0, 0)

        black1_idx = AbaloneBoard.hex_to_idx(black1_pos)
        black2_idx = AbaloneBoard.hex_to_idx(black2_pos)
        black3_idx = AbaloneBoard.hex_to_idx(black3_pos)
        white_idx = AbaloneBoard.hex_to_idx(white_pos)

        env.board._board[black1_idx] = 1
        env.board._board[black2_idx] = 1
        env.board._board[black3_idx] = 1
        env.board._board[white_idx] = 2

        env.current_player = 1

        # Try 3-marble inline push
        valid_moves = env.board.get_valid_moves(1)
        is_valid = valid_moves[black3_idx, 0, 4]  # direction 0 (right), INLINE_3

        assert is_valid, "3v1 push should be valid"

        # Execute the move
        action = env.encode_action(black3_idx, 0, 4)
        state, reward, done, truncated, info = env.step(action, fast_mode=True)

        assert not info.get('invalid_move', False), "3v1 push should execute successfully"

    def test_3v2_push_is_allowed(self, env):
        """Test that 3 marbles CAN push 2 marbles"""
        env.board.empty_board()

        # Place 3 black marbles and 2 white
        black1_pos = (-3, 0)
        black2_pos = (-2, 0)
        black3_pos = (-1, 0)
        white1_pos = (0, 0)
        white2_pos = (1, 0)

        black1_idx = AbaloneBoard.hex_to_idx(black1_pos)
        black2_idx = AbaloneBoard.hex_to_idx(black2_pos)
        black3_idx = AbaloneBoard.hex_to_idx(black3_pos)
        white1_idx = AbaloneBoard.hex_to_idx(white1_pos)
        white2_idx = AbaloneBoard.hex_to_idx(white2_pos)

        env.board._board[black1_idx] = 1
        env.board._board[black2_idx] = 1
        env.board._board[black3_idx] = 1
        env.board._board[white1_idx] = 2
        env.board._board[white2_idx] = 2

        env.current_player = 1

        # Try 3-marble inline push
        valid_moves = env.board.get_valid_moves(1)
        is_valid = valid_moves[black3_idx, 0, 4]  # direction 0 (right), INLINE_3

        assert is_valid, "3v2 push should be valid"

        # Execute the move
        action = env.encode_action(black3_idx, 0, 4)
        state, reward, done, truncated, info = env.step(action, fast_mode=True)

        assert not info.get('invalid_move', False), "3v2 push should execute successfully"

    def test_3v2_push_off_edge_only_expels_one(self, env):
        """Test that pushing 2 marbles off edge with 3 marbles only expels 1 marble"""
        env.board.empty_board()

        # Place 3 black marbles and 2 white marbles near the edge
        # Direction 0 is right, so we need position (4, 0) to be near the edge
        black1_pos = (1, 0)
        black2_pos = (2, 0)
        black3_pos = (3, 0)
        white1_pos = (4, 0)
        white2_pos = (4, 1)  # This is at the edge in direction 2

        # Actually, let's use a clearer setup - push towards the edge at x=4
        # Use direction 0 (right) to push along the x-axis
        black1_pos = (1, 0)
        black2_pos = (2, 0)
        black3_pos = (3, 0)
        white1_pos = (4, 0)
        white2_pos = (4, 1)

        # Wait, (4,1) is not in line. Let me reconsider the geometry.
        # For direction 0 (right in axial coords), we go (q+1, r)
        # At the edge, the rightmost valid position is around q=4
        # Let's set up: blacks at (1,0), (2,0), (3,0) and whites at (4,0), (4,1)
        # No wait, that's not inline.

        # For inline push in direction 0, all marbles must be in same row
        # Direction 0 is East: (q, r) -> (q+1, r)
        # Edge is at q=4 for r=0
        # So: blacks at (0,0), (1,0), (2,0) pushing whites at (3,0), (4,0)
        # After push, white at (4,0) goes off, white at (3,0) stays but shifts

        black1_pos = (0, 0)
        black2_pos = (1, 0)
        black3_pos = (2, 0)
        white1_pos = (3, 0)
        white2_pos = (4, 0)  # This one will be expelled

        black1_idx = AbaloneBoard.hex_to_idx(black1_pos)
        black2_idx = AbaloneBoard.hex_to_idx(black2_pos)
        black3_idx = AbaloneBoard.hex_to_idx(black3_pos)
        white1_idx = AbaloneBoard.hex_to_idx(white1_pos)
        white2_idx = AbaloneBoard.hex_to_idx(white2_pos)

        env.board._board[black1_idx] = 1
        env.board._board[black2_idx] = 1
        env.board._board[black3_idx] = 1
        env.board._board[white1_idx] = 2
        env.board._board[white2_idx] = 2

        env.current_player = 1

        # Count white marbles before
        white_count_before = np.sum(env.board._board == 2)
        assert white_count_before == 2, "Should start with 2 white marbles"

        # Execute 3-marble inline push to the right
        action = env.encode_action(black3_idx, 0, 4)  # direction 0 (right), INLINE_3
        state, reward, done, truncated, info = env.step(action, fast_mode=True)

        assert not info.get('invalid_move', False), "3v2 push should execute successfully"

        # Count white marbles after - should be 1 (only one expelled)
        white_count_after = np.sum(env.board._board == 2)
        assert white_count_after == 1, f"Should have 1 white marble after push (only 1 expelled), but found {white_count_after}"

        # Verify the remaining white marble is at the correct position (4, 0)
        assert env.board._board[white2_idx] == 2, "White marble should remain at (4,0) after push"

        # Verify black marbles advanced
        assert env.board._board[black1_idx] == 0, "Black marble should have moved from (0,0)"
        assert env.board._board[black2_idx] == 1, "Black marble should be at (1,0)"
        assert env.board._board[black3_idx] == 1, "Black marble should be at (2,0)"
        assert env.board._board[white1_idx] == 1, "Black marble should have moved to (3,0)"

    def test_2v2_push_not_allowed(self, env):
        """Test that 2 marbles CANNOT push 2 marbles - equal numbers"""
        env.board.empty_board()

        # Place 2 black marbles and 2 white
        black1_pos = (-2, 0)
        black2_pos = (-1, 0)
        white1_pos = (0, 0)
        white2_pos = (1, 0)

        black1_idx = AbaloneBoard.hex_to_idx(black1_pos)
        black2_idx = AbaloneBoard.hex_to_idx(black2_pos)
        white1_idx = AbaloneBoard.hex_to_idx(white1_pos)
        white2_idx = AbaloneBoard.hex_to_idx(white2_pos)

        env.board._board[black1_idx] = 1
        env.board._board[black2_idx] = 1
        env.board._board[white1_idx] = 2
        env.board._board[white2_idx] = 2

        env.current_player = 1

        # Try 2-marble inline push
        valid_moves = env.board.get_valid_moves(1)
        is_valid = valid_moves[black2_idx, 0, 1]  # direction 0 (right), INLINE_2

        assert not is_valid, "2v2 push should NOT be valid (equal numbers)"

    def test_3v3_push_not_allowed(self, env):
        """Test that 3 marbles CANNOT push 3 marbles - too many opponents"""
        env.board.empty_board()

        # Place 3 black marbles and 3 white
        black_positions = [(-3, 0), (-2, 0), (-1, 0)]
        white_positions = [(0, 0), (1, 0), (2, 0)]

        for pos in black_positions:
            idx = AbaloneBoard.hex_to_idx(pos)
            env.board._board[idx] = 1

        for pos in white_positions:
            idx = AbaloneBoard.hex_to_idx(pos)
            env.board._board[idx] = 2

        env.current_player = 1

        # Try 3-marble inline push
        black3_idx = AbaloneBoard.hex_to_idx((-1, 0))
        valid_moves = env.board.get_valid_moves(1)
        is_valid = valid_moves[black3_idx, 0, 4]  # direction 0 (right), INLINE_3

        assert not is_valid, "3v3 push should NOT be valid (too many opponents)"

    def test_single_marble_can_move_to_empty(self, env):
        """Test that single marble CAN move to an empty space"""
        env.board.empty_board()

        marble_pos = (0, 0)
        marble_idx = AbaloneBoard.hex_to_idx(marble_pos)
        env.board._board[marble_idx] = 1
        env.current_player = 1

        # Try to move to empty space (right)
        valid_moves = env.board.get_valid_moves(1)
        is_valid = valid_moves[marble_idx, 0, 0]  # direction 0 (right), SINGLE_MARBLE

        assert is_valid, "Single marble should be able to move to empty space"

        # Execute the move
        action = env.encode_action(marble_idx, 0, 0)
        state, reward, done, truncated, info = env.step(action, fast_mode=True)

        assert not info.get('invalid_move', False), "Move to empty should succeed"

        # Verify marble moved
        new_pos_idx = AbaloneBoard.hex_to_idx((1, 0))
        assert env.board._board[marble_idx] == 0, "Old position should be empty"
        assert env.board._board[new_pos_idx] == 1, "New position should have the marble"
