"""
Test the AbaloneGame interface for MCTS.

Verifies that all required methods work correctly.
"""

import sys
import numpy as np

sys.path.append('.')

from src.mcts.abalone_game import AbaloneGame


def test_initialization():
    """Test game initialization."""
    print("\n=== Test: Initialization ===")
    game = AbaloneGame()

    assert game.getBoardSize() == (61,), "Board size should be (61,)"
    assert game.getActionSize() == 2562, "Action size should be 2562"
    print("✓ Game initialized correctly")


def test_initial_board():
    """Test getting initial board state."""
    print("\n=== Test: Initial Board ===")
    game = AbaloneGame()
    board = game.getInitBoard()

    # Check that we have the correct number of marbles
    state = board.get_state(fast_mode=True)
    black_count = np.sum(state[1])
    white_count = np.sum(state[2])

    assert black_count == 14, f"Should have 14 black marbles, got {black_count}"
    assert white_count == 14, f"Should have 14 white marbles, got {white_count}"
    print(f"✓ Initial board: {black_count} black, {white_count} white marbles")


def test_valid_moves():
    """Test getting valid moves."""
    print("\n=== Test: Valid Moves ===")
    game = AbaloneGame()
    board = game.getInitBoard()

    # Get valid moves for black
    valid_moves = game.getValidMoves(board, player=1)

    assert valid_moves.shape == (2562,), "Valid moves should be shape (2562,)"
    assert valid_moves.dtype == np.uint8, "Valid moves should be uint8"
    num_valid = np.sum(valid_moves)
    print(f"✓ Black has {num_valid} valid moves at start")

    # Get valid moves for white
    valid_moves_white = game.getValidMoves(board, player=2)
    num_valid_white = np.sum(valid_moves_white)
    print(f"✓ White has {num_valid_white} valid moves at start")


def test_next_state():
    """Test making a move."""
    print("\n=== Test: Next State ===")
    game = AbaloneGame()
    board = game.getInitBoard()

    # Get a valid move for black
    valid_moves = game.getValidMoves(board, player=1)
    valid_actions = np.where(valid_moves)[0]
    action = valid_actions[0]

    # Execute the move
    next_board, next_player = game.getNextState(board, player=1, action=action)

    assert next_player == 2, "Next player should be White (2)"

    # Verify board was copied (not modified in place)
    assert board is not next_board, "Should return a new board instance"

    print(f"✓ Executed action {action}, next player is {next_player}")


def test_game_ended():
    """Test game ending detection."""
    print("\n=== Test: Game Ended ===")
    game = AbaloneGame()
    board = game.getInitBoard()

    # Initial state - game should not be ended
    result = game.getGameEnded(board, player=1)
    assert result == 0, "Game should not be ended at start"
    print("✓ Game continues at initial state")

    # Test recognizes game is not over with valid moves
    valid_moves = game.getValidMoves(board, 1)
    assert np.any(valid_moves), "Should have valid moves at start"
    print("✓ Has valid moves at start")


def test_canonical_form():
    """Test canonical form transformation."""
    print("\n=== Test: Canonical Form ===")
    game = AbaloneGame()
    board = game.getInitBoard()

    # Get canonical form for black (should be unchanged)
    canonical_black = game.getCanonicalForm(board, player=1)
    state_black = canonical_black.get_state(fast_mode=True)

    # Get canonical form for white (should be flipped)
    canonical_white = game.getCanonicalForm(board, player=2)
    state_white = canonical_white.get_state(fast_mode=True)

    # For player 2, black and white should be swapped
    black_marbles_p1 = np.sum(state_black[1])
    white_marbles_p1 = np.sum(state_black[2])

    black_marbles_p2 = np.sum(state_white[1])  # Should be White's marbles
    white_marbles_p2 = np.sum(state_white[2])  # Should be Black's marbles

    print(f"  Player 1 view: Black={black_marbles_p1}, White={white_marbles_p1}")
    print(f"  Player 2 view: Black={black_marbles_p2}, White={white_marbles_p2}")

    # After flipping, player 2 sees their marbles (originally white) as black
    assert black_marbles_p2 == white_marbles_p1, "Player 2 should see their marbles as 'black'"
    print("✓ Canonical form flips perspective correctly")


def test_string_representation():
    """Test string representation for state hashing."""
    print("\n=== Test: String Representation ===")
    game = AbaloneGame()
    board1 = game.getInitBoard()
    board2 = game.getInitBoard()

    # Same boards should have same representation
    repr1 = game.stringRepresentation(board1)
    repr2 = game.stringRepresentation(board2)

    assert repr1 == repr2, "Identical boards should have identical representations"
    print("✓ String representation is consistent")

    # After a move, representation should differ
    valid_moves = game.getValidMoves(board1, player=1)
    action = np.where(valid_moves)[0][0]
    board3, _ = game.getNextState(board1, player=1, action=action)
    repr3 = game.stringRepresentation(board3)

    assert repr1 != repr3, "Different boards should have different representations"
    print("✓ String representation distinguishes different states")


def test_symmetries():
    """Test symmetry generation."""
    print("\n=== Test: Symmetries ===")
    game = AbaloneGame()
    board = game.getInitBoard()

    # Create a simple policy vector
    pi = np.zeros(2562)
    valid_moves = game.getValidMoves(board, player=1)
    valid_actions = np.where(valid_moves)[0]
    if len(valid_actions) > 0:
        pi[valid_actions[0]] = 1.0  # Set first valid action to 1

    # Get symmetries
    symmetries = game.getSymmetries(board, pi)

    assert len(symmetries) == 12, "Should have 12 symmetries (6 rotations + 6 reflections)"
    print(f"✓ Generated {len(symmetries)} symmetries")

    # Verify each symmetry returns (board, pi) tuple
    for i, (sym_board, sym_pi) in enumerate(symmetries):
        assert sym_pi.shape == (2562,), f"Symmetry {i} policy has wrong shape"
        assert np.isclose(np.sum(sym_pi), 1.0, atol=1e-5), f"Symmetry {i} policy should sum to 1"

    print("✓ All symmetries have correct format")


def test_invalid_move_validation():
    """Test that getNextState raises errors for invalid moves."""
    print("\n5. Testing Invalid Move Validation...")

    # Test with standard board
    game = AbaloneGame(board_size=9)
    board = game.getInitBoard()

    # Test 1: Action out of range (too high)
    try:
        game.getNextState(board, 1, 10000)
        assert False, "Should raise ValueError for out-of-range action"
    except ValueError as e:
        print(f"  ✓ Out-of-range action raises ValueError: {str(e)[:60]}...")

    # Test 2: Negative action
    try:
        game.getNextState(board, 1, -1)
        assert False, "Should raise ValueError for negative action"
    except ValueError as e:
        print(f"  ✓ Negative action raises ValueError: {str(e)[:60]}...")

    # Test 3: Invalid action (not in valid moves)
    valid_moves = game.getValidMoves(board, 1)
    invalid_actions = np.where(valid_moves == 0)[0]

    if len(invalid_actions) > 0:
        try:
            game.getNextState(board, 1, invalid_actions[0])
            assert False, "Should raise ValueError for invalid action"
        except ValueError as e:
            assert "Invalid move attempted" in str(e)
            print(f"  ✓ Invalid action raises ValueError with context")

    # Test 4: Valid action should succeed
    valid_actions = np.where(valid_moves == 1)[0]
    if len(valid_actions) > 0:
        new_board, new_player = game.getNextState(board, 1, valid_actions[0])
        assert new_player == 2, "Player should switch after valid move"
        print(f"  ✓ Valid action executes successfully")

    print("✓ Invalid move validation tests passed")


def test_invalid_move_validation_small_board():
    """Test validation on small board (size 5)."""
    print("\n6. Testing Invalid Move Validation on Small Board...")

    game = AbaloneGame(board_size=5)
    board = game.getInitBoard()

    # Test action out of range for small board (798 actions)
    try:
        game.getNextState(board, 1, 798)
        assert False, "Should raise ValueError for action >= action_size"
    except ValueError as e:
        assert "out of range" in str(e)
        assert "798" in str(e) or "797" in str(e)
        print(f"  ✓ Small board respects action_size limit")

    # Test valid action
    valid_moves = game.getValidMoves(board, 1)
    valid_actions = np.where(valid_moves == 1)[0]
    assert len(valid_actions) > 0, "Should have valid moves on initial board"

    new_board, new_player = game.getNextState(board, 1, valid_actions[0])
    assert new_player == 2, "Player should switch"
    print(f"  ✓ Valid moves work correctly on small board")

    print("✓ Small board validation tests passed")


def run_all_tests():
    """Run all tests."""
    print("="*60)
    print("Testing AbaloneGame Interface for MCTS")
    print("="*60)

    try:
        test_initialization()
        test_initial_board()
        test_valid_moves()
        test_next_state()
        test_game_ended()
        test_canonical_form()
        test_string_representation()
        test_symmetries()
        test_invalid_move_validation()
        test_invalid_move_validation_small_board()

        print("\n" + "="*60)
        print("✓ ALL TESTS PASSED")
        print("="*60)
        return True
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        return False
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
