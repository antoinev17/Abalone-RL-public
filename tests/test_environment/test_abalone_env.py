import pytest
from src.environment.abalone_env import AbaloneEnv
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

    assert env.action_space.n == 61 * 6 * 7  # 2,562 actions (geometric encoding)
    assert env.observation_space.shape == (9, 61)
    assert env.current_player == 1


def test_action_encoding_decoding(env):
    """Test that action encoding and decoding work correctly with geometric encoding."""
    # Test a few specific actions using geometric encoding: (front_marble, move_direction, move_type)
    test_cases = [
        (30, 0, 0),  # Cell 30, move right, single marble
        (0, 5, 1),   # Cell 0, move bottom-left, 2-marble inline
        (60, 3, 4),  # Cell 60, move left, 3-marble inline
    ]

    for front_marble, move_direction, move_type in test_cases:
        # Encode
        action = env.encode_action(front_marble, move_direction, move_type)

        # Decode
        decoded = env.decode_action(action)

        assert decoded == (front_marble, move_direction, move_type), \
            f"Encoding/decoding failed for {(front_marble, move_direction, move_type)}"


def test_valid_action_execution(env):
    """Test that valid actions can be executed."""
    env.reset()

    initial_player = env.current_player

    # Get valid moves from board for current player (geometric encoding: [61, 6, 7])
    valid_moves = env.board.get_valid_moves(initial_player)
    valid_indices = np.argwhere(valid_moves)

    assert len(valid_indices) > 0, "Should have valid moves at start"

    # Take first valid move (front_marble, move_direction, move_type)
    front_marble, move_direction, move_type = valid_indices[0]
    action = env.encode_action(front_marble, move_direction, move_type)

    # Execute it
    obs, reward, done, truncated, info = env.step(action)

    assert not info.get("invalid_move", False), "Valid action should succeed"
    assert obs.shape == (9, 61), "Observation shape should be correct"
    assert env.current_player == (3 - initial_player), "Player should switch after valid move"


def test_invalid_action_rejection(env):
    """Test that invalid actions are properly rejected."""
    env.reset()

    # Try an action on an empty cell (geometric encoding)
    empty_cell_idx = 30  # Center is empty
    action = env.encode_action(empty_cell_idx, 0, 0)  # front_marble, move_direction, move_type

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
    action = env.encode_action(empty_cell_idx, 0, 0)  # front_marble, move_direction, move_type

    obs, reward, done, truncated, info = env.step(action)

    assert reward == -10  # Invalid move penalty
    assert done == True   # Game should end on invalid move
    assert info["invalid_move"] == True


def test_win_condition(env):
    env.reset()

    # Clear the board
    env.board.empty_board()

    # Place 7 black marbles (below threshold of 8)
    black_positions = [(-4, -4), (-3, -4), (-4, -3), (-3, -3),
                       (-2, -2), (-1, -2), (-2, -1)]
    for pos in black_positions:
        env.board._board[env.board._hex_to_idx[pos]] = 1

    # Place 14 white marbles (player 2) - full strength
    white_positions = [(4, 4), (3, 4), (2, 4), (1, 4), (0, 4),
                       (4, 3), (3, 3), (2, 3), (1, 3), (0, 3), (-1, 3),
                       (2, 2), (1, 2), (0, 2)]
    for pos in white_positions:
        env.board._board[env.board._hex_to_idx[pos]] = 2

    # Check win condition - black has only 7 marbles (< 8 threshold) so white wins
    done, winner = env._check_win()
    assert done == True
    assert winner == 2


def test_player_switching(env):
    env.reset()
    initial_player = env.current_player

    # Get a valid move directly from the board (geometric encoding)
    valid_moves = env.board.get_valid_moves(initial_player)
    valid_indices = np.argwhere(valid_moves)

    assert len(valid_indices) > 0, "Should have at least one valid move"

    # Take the first valid move and encode it as an action
    front_marble, move_direction, move_type = valid_indices[0]
    action = env.encode_action(front_marble, move_direction, move_type)

    # Execute the action
    obs, reward, done, truncated, info = env.step(action)

    # Verify move was valid and player switched
    assert not info.get("invalid_move", False), "Valid move should not be marked invalid"
    assert env.current_player == 3 - initial_player, "Player should have switched"


def test_action_space_bounds(env):
    """Test that action space matches the encoding."""
    # Maximum action should be for last cell, last direction, last move type
    max_action = env.encode_action(60, 5, 6)  # front_marble=60, move_direction=5, move_type=6

    # This should be action_space.n - 1
    assert max_action == env.action_space.n - 1, \
        f"Max action {max_action} should equal action_space.n - 1 ({env.action_space.n - 1})"

    # Minimum action
    min_action = env.encode_action(0, 0, 0)  # front_marble=0, move_direction=0, move_type=0
    assert min_action == 0, "Min action should be 0"


def test_flip_action_symmetry(env):
    """Test that flip_action_for_player_2 works correctly."""
    # Test flipping the center position moving right
    center_idx = 30  # (0, 0)
    action = env.encode_action(center_idx+1, 0, 2)  # front_marble=center, move_direction=0 (right), move_type=2 (2-marble lateral right)

    flipped = env.flip_action_for_player_2(action)

    # Flipped should still be center (0,0 flips to 0,0)
    # But move direction should flip: right (0) -> left (3)
    front_marble, move_direction, move_type = env.decode_action(flipped)

    assert front_marble == 29, f"(1,0)) should flip to (-1,0), got {front_marble}"
    assert move_direction == 3, f"Right (0) should flip to left (3), got {move_direction}"
    assert move_type == 2, f"lateral left (2) should not change (2), got {move_type}"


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
        front_marble, move_direction, move_type = valid_indices[idx]
        action = env.encode_action(front_marble, move_direction, move_type)

        obs, reward, done, truncated, info = env.step(action)

        assert not info.get("invalid_move", False), "Valid moves should succeed"

        if done:
            break


def test_single_marble_inline_move(env):
    """Test that a single marble move (inline) works correctly."""
    env.reset()

    # Find marbles for current player
    current_player = env.current_player
    player_positions = np.where(env.board._board == current_player)[0]

    for front_marble in player_positions:
        # Try moving in each direction
        for move_direction in range(6):
            target_idx = env.board._neighbors[front_marble, move_direction]
            if target_idx != -1 and env.board._board[target_idx] == 0:
                # Found a valid single marble move
                # Single marble: move_type=0
                action = env.encode_action(front_marble, move_direction, 0)

                # Record initial state
                initial_pos_value = env.board._board[front_marble]

                # Execute move
                obs, reward, done, truncated, info = env.step(action)

                # Verify move succeeded
                assert not info.get("invalid_move", False), "Single marble move should succeed"
                assert env.board._board[front_marble] == 0, "Source position should be empty"
                assert env.board._board[target_idx] == initial_pos_value, "Target should have the marble"
                return

    assert False, "Should have found at least one valid single marble move"


def test_group_inline_move(env):
    """Test that a 2-marble inline move works correctly."""
    env.reset()

    # Find two adjacent black marbles that can push forward
    black_positions = np.where(env.board._board == 1)[0]

    for cell_idx in black_positions:
        # Check each direction
        for move_direction in range(6):
            second_cell = env.board._neighbors[cell_idx, move_direction]

            if second_cell != -1 and env.board._board[second_cell] == 1:
                # Found adjacent black marble - try inline move forward
                # Check if we can move in the same direction
                front_cell = env.board._neighbors[second_cell, move_direction]

                if front_cell != -1 and env.board._board[front_cell] == 0:
                    # Valid 2-marble inline move forward
                    # Geometric encoding: (front_marble, move_direction, move_type)
                    # front_marble = second_cell (the front marble)
                    # move_direction = same direction
                    # move_type = 1 (INLINE_2)
                    action = env.encode_action(second_cell, move_direction, 1)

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
    """Test that a lateral (broadside) move works correctly."""
    env.reset()

    # Get all valid moves and find a lateral move
    valid_moves = env.board.get_valid_moves(env.current_player)
    valid_indices = np.argwhere(valid_moves)

    for front_marble, move_direction, move_type in valid_indices:
        # Look for lateral moves: LATERAL_2_RIGHT=2 or LATERAL_2_LEFT=3
        if move_type == 2 or move_type == 3:
            # Found a lateral move! Execute it
            action = env.encode_action(front_marble, move_direction, move_type)

            # Record initial state
            initial_board = env.board._board.copy()

            # Execute move
            obs, reward, done, truncated, info = env.step(action)

            # Verify move succeeded
            assert not info.get("invalid_move", False), f"Lateral move should succeed: front={front_marble}, dir={move_direction}, type={move_type}"

            # Verify board changed
            assert not np.array_equal(initial_board, env.board._board), "Board should have changed"
            return

    # It's possible there are no valid lateral moves in the initial position
    # This is okay - just note it
    print("Note: No valid lateral moves found in initial position")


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

    # Push: 2 black marbles moving right will push the white marble
    # Geometric encoding: (front_marble, move_direction, move_type)
    # front_marble = idx2 (the front marble of the black group)
    # move_direction = 0 (right)
    # move_type = 1 (INLINE_2)
    action = env.encode_action(idx2, 0, 1)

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
    # Geometric encoding: (front_marble, move_direction, move_type)
    action = env.encode_action(empty_idx, 0, 0)
    obs, reward, done, truncated, info = env.step(action)
    assert info.get("invalid_move", False), "Should reject move from empty position"

    env.reset()

    # Test 2: Try to move opponent's marble
    white_positions = np.where(env.board._board == 2)[0]
    if len(white_positions) > 0:
        white_idx = white_positions[0]
        action = env.encode_action(white_idx, 0, 0)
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
                # Try to move into occupied space (single marble move)
                action = env.encode_action(cell_idx, move_dir, 0)
                obs, reward, done, truncated, info = env.step(action)
                assert info.get("invalid_move", False), "Should reject move to occupied space"
                return


def test_small_board_initialization():
    """Test that small board (size 5) initializes correctly."""
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 5
    env = AbaloneEnv(config)

    # Check action space (19 positions × 6 directions × 7 move types = 798)
    assert env.action_space.n == 19 * 6 * 7, f"Expected 798 actions, got {env.action_space.n}"

    # Check observation space (9 channels × 19 positions)
    assert env.observation_space.shape == (9, 19), f"Expected (9, 19), got {env.observation_space.shape}"

    # Reset and check state
    obs, info = env.reset()
    assert obs.shape == (9, 19)

    # Check marble counts (7 per player for size 5)
    black_count = np.sum(obs[1])
    white_count = np.sum(obs[2])
    assert black_count == 7, f"Expected 7 black marbles, got {black_count}"
    assert white_count == 7, f"Expected 7 white marbles, got {white_count}"


def test_medium_board_initialization():
    """Test that medium board (size 7) initializes correctly."""
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 7
    env = AbaloneEnv(config)

    # Check action space (37 positions × 6 directions × 7 move types = 1554)
    assert env.action_space.n == 37 * 6 * 7, f"Expected 1554 actions, got {env.action_space.n}"

    # Check observation space (9 channels × 37 positions)
    assert env.observation_space.shape == (9, 37), f"Expected (9, 37), got {env.observation_space.shape}"

    # Reset and check state
    obs, info = env.reset()
    assert obs.shape == (9, 37)

    # Check marble counts (11 per player for size 7)
    black_count = np.sum(obs[1])
    white_count = np.sum(obs[2])
    assert black_count == 11, f"Expected 11 black marbles, got {black_count}"
    assert white_count == 11, f"Expected 11 white marbles, got {white_count}"


def test_small_board_step():
    """Test that stepping works correctly on small board."""
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 5
    env = AbaloneEnv(config)
    env.reset()

    # Get a valid move
    valid_moves = env.board.get_valid_moves(env.current_player)
    assert valid_moves.shape == (19, 6, 7)

    valid_indices = np.argwhere(valid_moves)
    assert len(valid_indices) > 0, "Should have valid moves"

    front_marble, move_direction, move_type = valid_indices[0]
    action = env.encode_action(front_marble, move_direction, move_type)

    # Execute the move
    obs, reward, done, truncated, info = env.step(action)

    # Verify observation shape
    assert obs.shape == (9, 19)
    assert not info.get("invalid_move", False), "Valid move should succeed"


def test_win_condition_small_board():
    """Test win condition works correctly on small board.

    Size 5: Start with 7 marbles, lose when you lose 3 marbles (have <4 left).
    """
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 5
    env = AbaloneEnv(config)
    env.reset()

    # Test 1: White has 4 marbles (threshold) - should still be playing
    env.board._board.fill(0)
    for i in range(4):
        env.board._board[i] = 1  # 4 black marbles
    for i in range(4, 8):
        env.board._board[i] = 2  # 4 white marbles (at threshold)

    done, winner = env._check_win()
    assert not done, "Game should still be playing when white has exactly 4 marbles"

    # Test 2: White has 3 marbles (below threshold) - black wins
    env.board._board.fill(0)
    for i in range(4):
        env.board._board[i] = 1  # 4 black marbles
    for i in range(4, 7):
        env.board._board[i] = 2  # 3 white marbles (lost 4)

    done, winner = env._check_win()
    assert done, "Game should be over when white has <4 marbles"
    assert winner == 1, "Black should win when white has only 3 marbles"

    # Test 3: Black has 4 marbles (threshold) - should still be playing
    env.board._board.fill(0)
    for i in range(4):
        env.board._board[i] = 1  # 4 black marbles (at threshold)
    for i in range(4, 8):
        env.board._board[i] = 2  # 4 white marbles

    done, winner = env._check_win()
    assert not done, "Game should still be playing when black has exactly 4 marbles"

    # Test 4: Black has 3 marbles - white wins
    env.board._board.fill(0)
    for i in range(3):
        env.board._board[i] = 1  # 3 black marbles
    for i in range(3, 7):
        env.board._board[i] = 2  # 4 white marbles

    done, winner = env._check_win()
    assert done, "Game should be over when black has <4 marbles"
    assert winner == 2, "White should win when black has only 3 marbles"


def test_win_condition_medium_board():
    """Test win condition works correctly on medium board.

    Size 7: Start with 11 marbles, lose when you have <6 (lost 5 or more).
    """
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 7
    env = AbaloneEnv(config)
    env.reset()

    # Test 1: White has 6 marbles (at threshold) - should still be playing
    env.board._board.fill(0)
    for i in range(6):
        env.board._board[i] = 1  # 6 black marbles
    for i in range(6, 12):
        env.board._board[i] = 2  # 6 white marbles (at threshold)

    done, winner = env._check_win()
    assert not done, "Game should still be playing when white has exactly 6 marbles"

    # Test 2: White has 5 marbles (below threshold) - black wins
    env.board._board.fill(0)
    for i in range(6):
        env.board._board[i] = 1  # 6 black marbles
    for i in range(6, 11):
        env.board._board[i] = 2  # 5 white marbles

    done, winner = env._check_win()
    assert done, "Game should be over when white has <6 marbles"
    assert winner == 1, "Black should win when white has only 5 marbles"


def test_flip_action_small_board():
    """Test action flipping works on small board."""
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 5
    env = AbaloneEnv(config)
    env.reset()

    # Test a few positions
    test_cases = [
        (0, 0, 0),   # First position
        (9, 2, 1),   # Middle position
        (18, 5, 0),  # Last position
    ]

    for front_marble, move_direction, move_type in test_cases:
        # Encode original action
        action = env.encode_action(front_marble, move_direction, move_type)

        # Flip it
        flipped_action = env.flip_action_for_player_2(action)

        # Should not be -1 (invalid)
        assert flipped_action != -1, f"Flipping failed for position {front_marble}"

        # Decode flipped action
        f_marble, f_dir, f_type = env.decode_action(flipped_action)

        # Verify it's within bounds
        assert 0 <= f_marble < 19, f"Flipped marble {f_marble} out of bounds"
        assert 0 <= f_dir < 6
        assert 0 <= f_type < 7
