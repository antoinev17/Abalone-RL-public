import pytest
import numpy as np
from environment.abalone_env import AbaloneEnv
from types import SimpleNamespace

@pytest.fixture
def env():
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    return AbaloneEnv(config)

def test_initialization(env):
    assert env.current_player == 1
    assert env.action_space.n == 6 * 3 * 61 * 3  # directions * group_sizes * positions * move_types


def test_action_to_move_inline():
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    
    # Test inline move: 2 marbles at (-1,0) and (0,0) moving right
    # Position (0,0) is the front marble, (-1,0) is the rear marble
    # Encode: move_type=0 (inline), direction=0 (right), group_size=1 (2 marbles), position=30 (center)
    action = 0 + 0*3 + 1*18 + 30*54  # move_type + direction*3 + group_size*18 + position*54
    move = env._action_to_move(action)
    
    assert len(move) == 2  # Should be 2 marbles
    assert move[0] == ((0,0), (1,0))   # Front marble moves first, from (0,0) to (1,0)
    assert move[1] == ((-1,0), (0,0))  # Rear marble moves second, from (-1,0) to (0,0)

    # Test inline move with 3 marbles at (-2,0), (-1,0), and (0,0) moving right
    # Position (0,0) is the front marble
    action = 0 + 0*3 + 2*18 + 30*54  # move_type + direction*3 + group_size*18 + position*54
    move = env._action_to_move(action)
    
    assert len(move) == 3  # Should be 3 marbles
    assert move[0] == ((0,0), (1,0))    # Front marble moves first, from (0,0) to (1,0)
    assert move[1] == ((-1,0), (0,0))   # Middle marble moves second, from (-1,0) to (0,0)
    assert move[2] == ((-2,0), (-1,0))  # Back marble moves last, from (-2,0) to (-1,0)

def test_action_to_move_broadside():
    """Test conversion of action indices to broadside moves.
    
    For broadside moves:
    - Group is arranged perpendicular to movement direction
    - move_type 1: first perpendicular arrangement (vertical or horizontal)
    - move_type 2: second perpendicular arrangement (diagonal)
    """
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    center_pos = 30  # Index for position (0,0)
    
    # Test case 1: Moving right with perpendicular groups
    # First broadside orientation (move_type = 1): vertical arrangement
    action = 1 + 0*3 + 2*18 + center_pos*54  # move_type=1, direction=0(right), size=2(3 marbles), pos=center
    move = env._action_to_move(action)
    assert len(move) == 3
    assert move == (
        ((0, 0), (1, 0)),     # Bottom marble
        ((0, 1), (1, 1)),     # Middle marble
        ((0, 2), (1, 2))      # Top marble
    ), f"Got unexpected move: {move}"
    
    # Second broadside orientation (move_type = 2): diagonal arrangement
    action = 2 + 0*3 + 2*18 + center_pos*54
    move = env._action_to_move(action)
    assert len(move) == 3
    assert move == (
        ((0, 0), (1, 0)),     # Bottom marble
        ((1, 1), (2, 1)),     # Middle marble
        ((2, 2), (3, 2))      # Top marble
    ), f"Got unexpected move: {move}"
    
    # Test case 2: Moving up-left with perpendicular groups
    action = 1 + 2*3 + 2*18 + center_pos*54  # move_type=1, direction=2(up-left), size=2(3 marbles), pos=center
    move = env._action_to_move(action)
    assert len(move) == 3
    assert move == (
        ((0, 0), (0, 1)),     # Left marble
        ((1, 0), (1, 1)),     # Middle marble
        ((2, 0), (2, 1))      # Right marble
    ), f"Got unexpected move: {move}"
    
    # Test case 3: Moving up-right with perpendicular groups
    action = 1 + 4*3 + 2*18 + center_pos*54  # move_type=1, direction=4(up-right), size=2(3 marbles), pos=center
    move = env._action_to_move(action)
    assert len(move) == 3
    assert move == (
        ((0, 0), (1, 1)),     # Bottom marble
        ((1, 0), (2, 1)),     # Middle marble
        ((2, 0), (3, 1))      # Top marble
    ), f"Got unexpected move: {move}"

def test_reset(env):
    obs, _ = env.reset()
    assert obs.shape == (9, 61)  # Updated for 9-channel state
    assert obs.dtype == np.float32  # Updated to match new state type
    assert env.current_player == 1

    # Check initial marble positions
    state = env.board.get_state()
    
    # Test some black marble positions (channel 1)
    bottom_left_idx = env.board._coord_to_index((-4, -4))
    assert state[1, bottom_left_idx] == 1  # Bottom-left black marble
    
    # Test some white marble positions (channel 2)
    top_right_idx = env.board._coord_to_index((4, 4))
    assert state[2, top_right_idx] == 1  # Top-right white marble
    
    # Test empty center position (channel 0)
    center_idx = env.board._coord_to_index((0, 0))
    assert state[0, center_idx] == 1  # Center should be empty
    
    # Verify no overlap between channels
    assert not np.any(np.logical_and(state[0], state[1]))  # Empty vs Black
    assert not np.any(np.logical_and(state[0], state[2]))  # Empty vs White
    assert not np.any(np.logical_and(state[1], state[2]))  # Black vs White
    
    # Verify new channels are properly initialized
    assert np.all(state[3:5] >= 0) and np.all(state[3:5] <= 1)  # Distance features normalized
    assert np.all(state[5:7] >= 0) and np.all(state[5:7] <= 1)  # Neighbor counts normalized
    assert np.all(state[7] >= 0) and np.all(state[7] <= 1)      # Group indicator normalized
    assert np.all(state[8] >= 0) and np.all(state[8] <= 1)      # Threat indicator is binary

def test_invalid_move(env):
    env.reset()
    # Try an invalid move (moving from empty position)
    action = 0  # This should be an invalid move from top-left corner
    obs, reward, done, truncated, info = env.step(action)
    
    assert reward == -10  # Invalid move penalty
    assert done == True   # Game should end on invalid move
    assert info["invalid_move"] == True

def test_win_condition(env):
    env.reset()

    # Clear the board
    env.board.empty_board()
    
    # Place 8 black marbles (Blacks lost already)
    env.board.board[-4:-2, -4:-2] = 1
    env.board.board[-2:-1, -2:-1] = 1
    
    # Place 10 white marbles (player 2) - more than win condition threshold
    env.board.board[2:4, 2:4] = 2  # 4 marbles
    env.board.board[1:3, 1:3] = 2  # 4 more marbles
    env.board.board[0:2, 0:1] = 2  # 2 more marbles, total of 10


    # Now check win condition
    done = env._check_win()
    assert done == (True, 2)

def test_player_switching(env):
    env.reset()
    initial_player = env.current_player

    # Store initial board state - just use the board's copy method
    initial_board = env.board.board.copy()

    # Find a valid move from initial position
    valid_action = None
    for action in range(env.action_space.n):
        move = env._action_to_move(action)
        if env.board.make_move(move, initial_player):
            valid_action = action
            env.board.board = initial_board  # Restore initial board state
            break

    assert valid_action is not None
    obs, reward, done, truncated, info = env.step(valid_action)
    assert env.current_player == 3 - initial_player  # Player should have switched (1->2 or 2->1) 

def test_move_encoding_decoding():
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    
    # Test cases for different move types
    test_cases = [
        # Inline moves (front marble must be listed first)
        # Single marble moves
        (((0, 0), (1, 0)),),  # Right
        (((0, 0), (-1, 0)),),  # Left
        (((0, 0), (0, 1)),),  # Up-left
        
        # Two marble inline moves
        (((1, 0), (2, 0)), ((0, 0), (1, 0))),  # Right
        (((-1, 0), (-2, 0)), ((0, 0), (-1, 0))),  # Left
        
        # Three marble inline moves
        (((2, 0), (3, 0)), ((1, 0), (2, 0)), ((0, 0), (1, 0))),  # Right
                                
        # Broadside moves - vertical groups moving right (move_type=1)
        # Moving right - marbles ordered bottom-to-top
        (((0, 0), (1, 0)), ((0, 1), (1, 1))),  # Two marbles
        (((0, 0), (1, 0)), ((0, 1), (1, 1)), ((0, 2), (1, 2))),  # Three marbles
        
        # Broadside moves - diagonal groups (move_type=2)
        (((0, 0), (1, 1)), ((0, 1), (1, 2))),  # Two marbles moving right
        (((0, 0), (1, 1)), ((0, 1), (1, 2)), ((0, 2), (1, 3))),  # Three marbles moving right
    
        # Moving up-left - marbles ordered left-right
        (((0, 0), (0, 1)), ((1, 0), (1, 1))),  # Two marbles
        (((0, 0), (0, 1)), ((1, 0), (1, 1)), ((2, 0), (2, 1))),  # Three marbles
    ]
    
    for move in test_cases:
        try:
            # Encode move to action
            action = env._move_to_action(move)
            
            # Decode action back to move
            decoded_move = env._action_to_move(action)
            
            # For broadside moves, order might vary but coordinates should match
            if len(move) > 1:  # Multi-marble moves
                # Convert moves to sets of coordinate pairs for comparison
                original_coords = {(src, dst) for src, dst in move}
                decoded_coords = {(src, dst) for src, dst in decoded_move}
                assert original_coords == decoded_coords, \
                    f"Move encoding/decoding failed.\nOriginal: {move}\nDecoded: {decoded_move}"
            else:
                # For single marble moves, order matters
                assert decoded_move == move, \
                    f"Move encoding/decoding failed.\nOriginal: {move}\nDecoded: {decoded_move}"
        except ValueError as e:
            pytest.fail(f"Valid move failed encoding/decoding: {move}\nError: {str(e)}")

def test_invalid_moves():
    """Test that invalid moves raise ValueError."""
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    
    invalid_moves = {
        "four_marbles": (
            ((3, 0), (4, 0)),
            ((2, 0), (3, 0)),
            ((1, 0), (2, 0)),
            ((0, 0), (1, 0))
        ),
        "non_adjacent_move": (
            ((0, 0), (2, 0)),
        ),
        "out_of_bounds": (
            ((9, 9), (10, 9)),
        ),
        "non_adjacent_broadside": (
            ((0, 0), (1, 0)),
            ((0, 2), (1, 2))  # Gap between marbles
        ),
        "incorrect_inline_order": (
            ((0, 0), (1, 0)), # Back marble listed first
            ((1, 0), (2, 0))        
        )
    }
    
    for case_name, move in invalid_moves.items():
        try:
            env._move_to_action(move)
            pytest.fail(f"Expected ValueError for {case_name}, but no error was raised")
        except ValueError as e:
            print(f"Successfully caught {case_name}: {str(e)}")
            continue  # Test passed for this case

def test_single_broadside_move():
    """Test a single broadside move to debug the encoding/decoding process."""
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    
    # Test a simple broadside move: two marbles moving right
    original_move = (((0, 0), (1, 0)), ((0, 1), (1, 1)))  # vertical arrangement
    
    # Debug encoding
    print("\nEncoding process:")
    action = env._move_to_action(original_move)
    print(f"Original move: {original_move}")
    print(f"Encoded action: {action}")
    
    # Debug decoding
    print("\nDecoding process:")
    decoded_move = env._action_to_move(action)
    print(f"Decoded move: {decoded_move}")
    
    # Assert
    assert decoded_move == original_move, \
        f"Move encoding/decoding failed.\nOriginal: {original_move}\nDecoded: {decoded_move}"