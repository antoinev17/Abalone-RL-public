from environment.board import AbaloneBoard
import numpy as np
import pytest
from environment.abalone_env import AbaloneEnv
from types import SimpleNamespace

def test_flip_state_for_player_2():
    # Setup
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    
    # Create an asymmetric test state with known positions
    env.board.empty_board()
    # Place Black marbles in an L shape (closer to center to ensure valid positions)
    env.board.board[-1, -1] = 1  # Black
    env.board.board[-1, 0] = 1   # Black
    env.board.board[-1, 1] = 1   # Black
    env.board.board[0, -1] = 1   # Black
    
    # Place White marbles in a different pattern
    env.board.board[1, 0] = 2    # White
    env.board.board[1, 1] = 2    # White
    env.board.board[0, 1] = 2    # White
    
    # Get state and flip it
    state = env.board.get_state()
    flipped_state = env.board.flip_state_for_player_2(state)
    
    # Check Black marbles (L shape) are now White marbles in mirrored positions
    assert flipped_state[2][env.AbaloneBoard.hex_to_idx((1, 1))] == 1  # Original Black -> White
    assert flipped_state[2][env.AbaloneBoard.hex_to_idx((1, 0))] == 1
    assert flipped_state[2][env.AbaloneBoard.hex_to_idx((1, -1))] == 1
    assert flipped_state[2][env.AbaloneBoard.hex_to_idx((0, 1))] == 1
    
    # Check White marbles are now Black marbles in mirrored positions
    assert flipped_state[1][env.AbaloneBoard.hex_to_idx((-1, 0))] == 1  # Original White -> Black
    assert flipped_state[1][env.AbaloneBoard.hex_to_idx((-1, -1))] == 1
    assert flipped_state[1][env.AbaloneBoard.hex_to_idx((0, -1))] == 1
    
    # Check empty spaces are also mirrored correctly
    # If a position was empty, its mirror position should be empty
    empty_pos = (-1, 2)  # Choose a position we know is empty
    mirror_pos = (1, -2)  # Its mirror position
    empty_idx = env.AbaloneBoard.hex_to_idx(empty_pos)
    mirror_idx = env.AbaloneBoard.hex_to_idx(mirror_pos)
    assert state[0][empty_idx] == 1  # Original position is empty
    assert flipped_state[0][mirror_idx] == 1  # Mirrored position should be empty
    
    # Test double flip returns to original
    double_flipped = env.board.flip_state_for_player_2(flipped_state)
    np.testing.assert_array_equal(double_flipped, state)

def test_flip_action_for_player_2():
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    
    # Test case 1: Single marble move
    env.board.empty_board()
    # Place a black marble and verify its move
    env.board.board[-1, 0] = 1  # Black marble
    # Move right: (-1,0) -> (0,0)
    action = env._move_to_action((((-1, 0), (0, 0)),))
    
    # When flipped:
    # 1. The black marble position should be flipped to (1,0)
    # 2. The move should be flipped to: (1,0) -> (0,0)
    flipped_action = env.flip_action_for_player_2(action)
    flipped_move = env._action_to_move(flipped_action)
    assert flipped_move == (((1, 0), (0, 0)),), f"Flipped single move incorrect. Got {flipped_move}"
    
    # Test case 2: Inline move with pushing
    env.board.empty_board()
    # Set up a pushing scenario for Black
    env.board.board[-2, 0] = 1  # Black (back)
    env.board.board[-1, 0] = 1  # Black (front)
    env.board.board[0, 0] = 2   # White (being pushed)
    
    # Move right: (-1,0) leads, (-2,0) follows
    action = env._move_to_action((((-1, 0), (0, 0)), ((-2, 0), (-1, 0))))
    
    # When flipped:
    # 1. The black marbles at (-2,0),(-1,0) should be flipped to (2,0),(1,0)
    # 2. The move should be flipped to: (1,0) leads, (2,0) follows
    flipped_action = env.flip_action_for_player_2(action)
    flipped_move = env._action_to_move(flipped_action)
    assert flipped_move == (((1, 0), (0, 0)), ((2, 0), (1, 0))), \
        f"Flipped inline move incorrect. Got {flipped_move}"
    
    # Test case 3: Broadside move
    env.board.empty_board()
    # Set up a broadside formation for Black
    env.board.board[-1, 0] = 1  # Black (bottom)
    env.board.board[-1, 1] = 1  # Black (top)
    
    # Move right, arranged up-left: (-1,0) leads, (-1,1) follows
    action = env._move_to_action((((-1, 0), (0, 0)), ((-1, 1), (0, 1))))
    
    # When flipped:
    # 1. The black marbles at (-1,0),(-1,1) should be flipped to (1,0),(1,-1)
    # 2. The move should be flipped to: (1,-1) leads, (1,0) follows (maintaining up-left arrangement)
    flipped_action = env.flip_action_for_player_2(action)
    flipped_move = env._action_to_move(flipped_action)
    assert flipped_move == (((1, -1), (0, -1)), ((1, 0), (0, 0))), \
        f"Flipped broadside move incorrect. Got {flipped_move}"
    
    # Verify all moves are valid for both players
    for original_move in [(((-1, 0), (0, 0)),),
                         (((-1, 0), (0, 0)), ((-2, 0), (-1, 0))),
                         (((-1, 0), (0, 0)), ((-1, 1), (0, 1)))]:
        # Check original move is valid for Black
        action = env._move_to_action(original_move)
        assert action != -1, f"Original move {original_move} invalid for Black"
        
        # Check flipped move is valid for White
        flipped = env.flip_action_for_player_2(action)
        assert flipped != -1, f"Flipped move for {original_move} invalid for White"

def test_flip_state_and_action_consistency():
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    env.reset()
    
    # Make a move as Black
    state = env.board.get_state()
    action = env._move_to_action((((-3, -1), (-2, -1)),))
    
    # Flip state and action
    flipped_state = env.board.flip_state_for_player_2(state)
    flipped_action = env.flip_action_for_player_2(action)
    
    # Verify moves are consistent in both perspectives
    move = env._action_to_move(action)
    flipped_move = env._action_to_move(flipped_action)
    
    # Check that the moves are symmetric
    for (from_pos, to_pos), (flipped_from, flipped_to) in zip(move, flipped_move):
        assert from_pos == (-flipped_from[0], -flipped_from[1]), "Move symmetry failed"
        assert to_pos == (-flipped_to[0], -flipped_to[1]), "Move symmetry failed"

def test_flip_action_with_pushing_moves():
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    
    # Test case 1: Pushing right
    env.board.empty_board()
    # Place marbles for a pushing scenario (Black pushing White right)
    env.board.board[-3, -1] = 1  # Black (back)
    env.board.board[-2, -1] = 1  # Black (front)
    env.board.board[-1, -1] = 2  # White (being pushed)
    
    # Create a pushing move (right direction, starting from front marble)
    push_move = (((-2, -1), (-1, -1)), ((-3, -1), (-2, -1)))
    action = env._move_to_action(push_move)
    
    # Test flipping
    flipped_action = env.flip_action_for_player_2(action)
    assert flipped_action != -1, "Failed to flip pushing move"
    
    # Test reversibility
    double_flipped = env.flip_action_for_player_2(flipped_action)
    assert double_flipped == action, "Double flip failed for pushing move"
    
    # Verify the order of marbles in the pushing move is preserved
    flipped_move = env._action_to_move(flipped_action)
    assert len(flipped_move) == len(push_move), "Move length changed after flipping"
    
    # Additional check: verify the flipped move is correct
    expected_flipped = (((2, 1), (1, 1)), ((3, 1), (2, 1)))
    assert flipped_move == expected_flipped, "Flipped move coordinates are incorrect"
    
    # Test case 2: Pushing up-right
    env.board.empty_board()
    # Place marbles for a pushing scenario (Black pushing White up-right)
    env.board.board[-2, -2] = 1  # Black (back)
    env.board.board[-1, -1] = 1  # Black (front)
    env.board.board[0, 0] = 2    # White (being pushed)
    
    # Create a pushing move (up-right direction, starting from front marble)
    push_move = (((-1, -1), (0, 0)), ((-2, -2), (-1, -1)))
    action = env._move_to_action(push_move)
    
    # Test flipping
    flipped_action = env.flip_action_for_player_2(action)
    flipped_move = env._action_to_move(flipped_action)
    print(f"\nOriginal move: {push_move}")
    print(f"Flipped action: {flipped_action}")
    print(f"Flipped move: {flipped_move}")
    expected_flipped = (((1, 1), (0, 0)), ((2, 2), (1, 1)))
    assert flipped_move == expected_flipped, f"Flipped move coordinates are incorrect for second push. Got {flipped_move}, expected {expected_flipped}" 

def test_flip_action_with_broadside_moves():
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    
    # Test case: Broadside move right using top-left group_offset (0, 1, 0, 2)
    env.board.empty_board()
    # Place marbles in a formation that matches group_offsets[2] = (0, 1, 0, 2)
    env.board.board[-2, 0] = 1   # Base marble
    env.board.board[-2, 1] = 1   # +1 in y direction
    env.board.board[-2, 2] = 1   # +2 in y direction
    
    # Create a broadside move (right direction)
    # The order must match how _find_marble_groups finds them
    push_move = (((-2, 0), (-1, 0)), ((-2, 1), (-1, 1)), ((-2, 2), (-1, 2)))
    action = env._move_to_action(push_move)
    
    # When flipped:
    # 1. The group will be found using (0, -1, 0, -2) offset
    # 2. So marbles will be found in reverse order: from top to bottom becomes from bottom to top
    flipped_action = env.flip_action_for_player_2(action)
    flipped_move = env._action_to_move(flipped_action)
    print(f"\nOriginal broadside move: {push_move}")
    print(f"Flipped action: {flipped_action}")
    print(f"Flipped move: {flipped_move}")
    
    # The flipped move should be in reverse order because _find_marble_groups
    # will find them in the opposite direction
    expected_flipped = (((2, -2), (1, -2)), ((2, -1), (1, -1)), ((2, 0), (1, 0)))
    assert flipped_move == expected_flipped, f"Flipped move coordinates are incorrect for broadside move. Got {flipped_move}, expected {expected_flipped}"
    
    # Test reversibility
    double_flipped = env.flip_action_for_player_2(flipped_action)
    assert double_flipped == action, "Double flip failed for broadside move"
    
    # Verify the order of marbles in the broadside move is preserved correctly
    double_flipped_move = env._action_to_move(double_flipped)
    assert double_flipped_move == push_move, f"Double flip didn't restore original move order. Got {double_flipped_move}, expected {push_move}" 

def test_flip_state_and_action_symmetry():
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    
    # Create a test board state with an interesting diagonal position
    env.board.empty_board()
    # Place Black marbles in a formation that allows multiple move types
    env.board.board[-2, -1] = 1   # Black back
    env.board.board[-1, 0] = 1    # Black middle
    env.board.board[0, 1] = 1     # Black front
    # Place White marbles in opposition
    env.board.board[1, 2] = 2     # White to be pushed
    env.board.board[1, 1] = 2    # White side
    
    # Store original board state (A)
    original_board = env.board._board.copy()
    
    # Black makes a move and we record the action
    black_move = (((0, 1), (1, 2)), ((-1, 0), (0, 1)), ((-2, -1), (-1, 0)))  # Push up-right
    black_action = env._move_to_action(black_move)
    
    # Reset to state A and flip the board
    env.board._board = original_board.copy()
    flipped_state = env.board.flip_state_for_player_2(env.board.get_state())
    
    # Convert flipped state back to board
    env.board.empty_board()
    for idx in range(61):
        x, y = env.AbaloneBoard.idx_to_hex(idx)
        if flipped_state[1][idx] == 1:  # Black
            env.board.board[x, y] = 1
        elif flipped_state[2][idx] == 1:  # White
            env.board.board[x, y] = 2
    
    # White makes the symmetrical move on the flipped board
    white_move = (((0, -1), (-1, -2)), ((1, 0), (0, -1)), ((2, 1), (1, 0)))  # Symmetrical push down-left
    white_action = env._move_to_action(white_move)
    
    # Apply flip_action_for_player_2 to White's action
    flipped_white_action = env.flip_action_for_player_2(white_action)
    
    # This should equal Black's original action
    assert flipped_white_action == black_action, \
        f"Flipping White's symmetrical action should give Black's action.\n" \
        f"Black action: {black_action}\n" \
        f"White action: {white_action}\n" \
        f"Flipped White action: {flipped_white_action}"