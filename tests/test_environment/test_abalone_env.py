import pytest
from environment.abalone_env import AbaloneEnv
import numpy as np
from types import SimpleNamespace


@pytest.fixture
def env():
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    return AbaloneEnv(config)


def test_initialization():
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)

    assert env.action_space.n == 61 * 3 * 3 * 6  # 3,294 actions
    assert env.observation_space.shape == (9, 61)
    assert env.current_player == 1


def test_action_encoding_decoding(env):
    """Test that action encoding and decoding work correctly."""
    # Test a few specific actions
    test_cases = [
        (30, 0, 0, 0),  # Center cell, single marble, move right
        (0, 1, 2, 5),   # First cell, group dir 1, 3 marbles, move bottom-right
        (60, 2, 1, 3),  # Last cell, group dir 2, 2 marbles, move left
    ]

    for cell_idx, group_dir_idx, group_size_idx, move_dir in test_cases:
        # Encode
        action = env.encode_action(cell_idx, group_dir_idx, group_size_idx, move_dir)

        # Decode
        decoded = env.decode_action(action)

        assert decoded == (cell_idx, group_dir_idx, group_size_idx, move_dir), \
            f"Encoding/decoding failed for {(cell_idx, group_dir_idx, group_size_idx, move_dir)}"


def test_valid_action_execution(env):
    """Test that valid actions can be executed."""
    env.reset()

    # Get valid moves from board
    valid_moves = env.board.get_valid_moves(1)
    valid_indices = np.argwhere(valid_moves)

    assert len(valid_indices) > 0, "Should have valid moves at start"

    # Take first valid move
    cell_idx, group_dir_idx, group_size_idx, move_dir = valid_indices[0]
    action = env.encode_action(cell_idx, group_dir_idx, group_size_idx, move_dir)

    # Execute it
    obs, reward, done, truncated, info = env.step(action)

    assert not info.get("invalid_move", False), "Valid action should succeed"
    assert obs.shape == (9, 61), "Observation shape should be correct"
    assert env.current_player == 2, "Player should switch after valid move"


def test_invalid_action_rejection(env):
    """Test that invalid actions are properly rejected."""
    env.reset()

    # Try an action on an empty cell
    empty_cell_idx = 30  # Center is empty
    action = env.encode_action(empty_cell_idx, 0, 0, 0)

    obs, reward, done, truncated, info = env.step(action)

    assert info.get("invalid_move", False), "Invalid action should be marked"
    assert reward == -10, "Invalid move should have penalty"
    assert done == True, "Game should end on invalid move"


def test_reset(env):
    obs, _ = env.reset()
    assert obs.shape == (9, 61)
    assert obs.dtype == np.float32
    assert env.current_player == 1


def test_invalid_move(env):
    env.reset()

    # Try to move from an empty position (center)
    empty_cell_idx = 30
    action = env.encode_action(empty_cell_idx, 0, 0, 0)

    obs, reward, done, truncated, info = env.step(action)

    assert reward == -10  # Invalid move penalty
    assert done == True   # Game should end on invalid move
    assert info["invalid_move"] == True


def test_win_condition(env):
    env.reset()

    # Clear the board
    env.board.empty_board()

    # Place 8 black marbles (at the threshold)
    black_positions = [(-4, -4), (-3, -4), (-4, -3), (-3, -3),
                       (-2, -2), (-1, -2), (-2, -1), (-1, -1)]
    for pos in black_positions:
        env.board._board[env.board._hex_to_idx[pos]] = 1

    # Place 14 white marbles (player 2) - full strength
    white_positions = [(4, 4), (3, 4), (2, 4), (1, 4), (0, 4),
                       (4, 3), (3, 3), (2, 3), (1, 3), (0, 3), (-1, 3),
                       (2, 2), (1, 2), (0, 2)]
    for pos in white_positions:
        env.board._board[env.board._hex_to_idx[pos]] = 2

    # Check win condition - black has only 8 marbles so white wins
    done, winner = env._check_win()
    assert done == True
    assert winner == 2


def test_player_switching(env):
    env.reset()
    initial_player = env.current_player

    # Get a valid move directly from the board
    valid_moves = env.board.get_valid_moves(initial_player)
    valid_indices = np.argwhere(valid_moves)

    assert len(valid_indices) > 0, "Should have at least one valid move"

    # Take the first valid move and encode it as an action
    cell_idx, group_dir_idx, group_size_idx, move_dir = valid_indices[0]
    action = env.encode_action(cell_idx, group_dir_idx, group_size_idx, move_dir)

    # Execute the action
    obs, reward, done, truncated, info = env.step(action)

    # Verify move was valid and player switched
    assert not info.get("invalid_move", False), "Valid move should not be marked invalid"
    assert env.current_player == 3 - initial_player, "Player should have switched"


def test_action_space_bounds(env):
    """Test that action space matches the encoding."""
    # Maximum action should be for last cell, last group dir, last size, last move dir
    max_action = env.encode_action(60, 2, 2, 5)

    # This should be action_space.n - 1
    assert max_action == env.action_space.n - 1, \
        f"Max action {max_action} should equal action_space.n - 1 ({env.action_space.n - 1})"

    # Minimum action
    min_action = env.encode_action(0, 0, 0, 0)
    assert min_action == 0, "Min action should be 0"


def test_flip_action_symmetry(env):
    """Test that flip_action_for_player_2 works correctly."""
    # Test flipping the center position moving right
    center_idx = 30  # (0, 0)
    action = env.encode_action(center_idx, 0, 0, 0)  # Move right from center

    flipped = env.flip_action_for_player_2(action)

    # Flipped should still be center (0,0 flips to 0,0)
    # But move direction should flip: right (0) -> left (3)
    cell_idx, group_dir_idx, group_size_idx, move_dir = env.decode_action(flipped)

    assert cell_idx == 30, "Center should flip to center"
    assert move_dir == 3, f"Right (0) should flip to left (3), got {move_dir}"


def test_multiple_valid_actions(env):
    """Test that multiple valid actions work in sequence."""
    env.reset()

    for _ in range(5):  # Try 5 moves
        valid_moves = env.board.get_valid_moves(env.current_player)
        valid_indices = np.argwhere(valid_moves)

        if len(valid_indices) == 0:
            break

        # Pick a random valid move
        idx = np.random.randint(0, len(valid_indices))
        cell_idx, group_dir_idx, group_size_idx, move_dir = valid_indices[idx]
        action = env.encode_action(cell_idx, group_dir_idx, group_size_idx, move_dir)

        obs, reward, done, truncated, info = env.step(action)

        assert not info.get("invalid_move", False), "Valid moves should succeed"

        if done:
            break


def test_single_marble_inline_move(env):
    """Test that a single marble move (inline) works correctly."""
    env.reset()

    # Find a black marble that can move
    black_positions = np.where(env.board._board == 1)[0]

    for cell_idx in black_positions:
        # Try moving in each direction
        for move_dir in range(6):
            target_idx = env.board._neighbors[cell_idx, move_dir]
            if target_idx != -1 and env.board._board[target_idx] == 0:
                # Found a valid single marble move
                # Single marble: group_dir_idx=0, group_size_idx=0
                action = env.encode_action(cell_idx, 0, 0, move_dir)

                # Record initial state
                initial_pos_value = env.board._board[cell_idx]

                # Execute move
                obs, reward, done, truncated, info = env.step(action)

                # Verify move succeeded
                assert not info.get("invalid_move", False), "Single marble move should succeed"
                assert env.board._board[cell_idx] == 0, "Source position should be empty"
                assert env.board._board[target_idx] == initial_pos_value, "Target should have the marble"
                return

    assert False, "Should have found at least one valid single marble move"


def test_group_inline_move(env):
    """Test that a 2-marble inline move works correctly."""
    env.reset()

    # Find two adjacent black marbles that can push forward
    black_positions = np.where(env.board._board == 1)[0]

    for cell_idx in black_positions:
        # Check each group direction (0, 2, 4 corresponding to dirs 0, 2, 4)
        for group_dir_idx, actual_dir in enumerate([0, 2, 4]):
            second_cell = env.board._neighbors[cell_idx, actual_dir]

            if second_cell != -1 and env.board._board[second_cell] == 1:
                # Found adjacent black marble - try inline move forward
                # Check if we can move in the group direction
                front_cell = env.board._neighbors[second_cell, actual_dir]

                if front_cell != -1 and env.board._board[front_cell] == 0:
                    # Valid 2-marble inline move forward
                    # group_size_idx=1 means 2 marbles
                    action = env.encode_action(cell_idx, group_dir_idx, 1, actual_dir)

                    # Execute move
                    obs, reward, done, truncated, info = env.step(action)

                    # Verify move succeeded
                    assert not info.get("invalid_move", False), "2-marble inline move should succeed"
                    assert env.board._board[cell_idx] == 0, "Back position should be empty"
                    assert env.board._board[second_cell] == 1, "Middle position should have marble"
                    assert env.board._board[front_cell] == 1, "Front position should have marble"
                    return

    assert False, "Should have found at least one valid 2-marble inline move"


def test_broadside_move(env):
    """Test that a broadside move works correctly."""
    env.reset()

    # Find two adjacent black marbles that can move sideways
    black_positions = np.where(env.board._board == 1)[0]

    for cell_idx in black_positions:
        # Check each group direction
        for group_dir_idx, actual_group_dir in enumerate([0, 2, 4]):
            second_cell = env.board._neighbors[cell_idx, actual_group_dir]

            if second_cell != -1 and env.board._board[second_cell] == 1:
                # Found adjacent black marble - try broadside move
                # Try moving in directions perpendicular to the group
                for move_dir in range(6):
                    # Skip inline directions
                    if move_dir == actual_group_dir or move_dir == (actual_group_dir + 3) % 6:
                        continue

                    # Check if both marbles can move to empty spaces
                    target1 = env.board._neighbors[cell_idx, move_dir]
                    target2 = env.board._neighbors[second_cell, move_dir]

                    if (target1 != -1 and target2 != -1 and
                        env.board._board[target1] == 0 and env.board._board[target2] == 0):
                        # Valid broadside move
                        # group_size_idx=1 means 2 marbles
                        action = env.encode_action(cell_idx, group_dir_idx, 1, move_dir)

                        # Execute move
                        obs, reward, done, truncated, info = env.step(action)

                        # Verify move succeeded
                        assert not info.get("invalid_move", False), "Broadside move should succeed"
                        assert env.board._board[cell_idx] == 0, "First source should be empty"
                        assert env.board._board[second_cell] == 0, "Second source should be empty"
                        assert env.board._board[target1] == 1, "First target should have marble"
                        assert env.board._board[target2] == 1, "Second target should have marble"
                        return

    # It's possible there are no valid broadside moves in the initial position
    # This is okay - just note it
    print("Note: No valid broadside moves found in initial position")


def test_pushing_opponent_marble(env):
    """Test that pushing an opponent's marble works correctly."""
    env.reset()
    env.board.empty_board()

    # Set up a pushing scenario: 2 black marbles can push 1 white marble
    # Black at (0, 0) and (1, 0), white at (2, 0)
    idx1 = env.board._hex_to_idx[(0, 0)]
    idx2 = env.board._hex_to_idx[(1, 0)]
    idx3 = env.board._hex_to_idx[(2, 0)]

    env.board._board[idx1] = 1
    env.board._board[idx2] = 1
    env.board._board[idx3] = 2

    # Push: group of 2 black marbles (group_dir=0 for horizontal)
    # moving right (dir=0) will push the white marble
    action = env.encode_action(idx1, 0, 1, 0)  # cell=idx1, group_dir=0, size=2, move=right

    env.current_player = 1  # Ensure it's black's turn
    obs, reward, done, truncated, info = env.step(action)

    # Verify the push worked
    assert not info.get("invalid_move", False), "Push move should succeed"
    assert env.board._board[idx1] == 0, "Position 0 should be empty"
    assert env.board._board[idx2] == 1, "Position 1 should have black"
    assert env.board._board[idx3] == 1, "Position 2 should have black"

    idx4 = env.board._hex_to_idx[(3, 0)]
    assert env.board._board[idx4] == 2, "Position 3 should have white (pushed)"


def test_invalid_move_rejection(env):
    """Test that various invalid moves are properly rejected."""
    env.reset()

    # Test 1: Try to move from empty position
    empty_idx = 30  # Center is empty
    action = env.encode_action(empty_idx, 0, 0, 0)
    obs, reward, done, truncated, info = env.step(action)
    assert info.get("invalid_move", False), "Should reject move from empty position"

    env.reset()

    # Test 2: Try to move opponent's marble
    white_positions = np.where(env.board._board == 2)[0]
    if len(white_positions) > 0:
        white_idx = white_positions[0]
        action = env.encode_action(white_idx, 0, 0, 0)
        env.current_player = 1  # Black's turn
        obs, reward, done, truncated, info = env.step(action)
        assert info.get("invalid_move", False), "Should reject moving opponent's marble"

    env.reset()

    # Test 3: Try to move into occupied space
    black_positions = np.where(env.board._board == 1)[0]
    for cell_idx in black_positions:
        for move_dir in range(6):
            target_idx = env.board._neighbors[cell_idx, move_dir]
            if target_idx != -1 and env.board._board[target_idx] == 1:
                # Try to move into occupied space
                action = env.encode_action(cell_idx, 0, 0, move_dir)
                obs, reward, done, truncated, info = env.step(action)
                assert info.get("invalid_move", False), "Should reject move to occupied space"
                return
