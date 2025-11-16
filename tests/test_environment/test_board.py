import pytest
from environment.board import AbaloneBoard
import numpy as np


class TestAbaloneBoard:
    @pytest.fixture
    def board(self):
        board = AbaloneBoard()
        board.initialize_board()
        return board

    @pytest.fixture
    def empty_board(self):
        board = AbaloneBoard()
        board.empty_board()
        return board

    def test_initial_board_state(self, board):
        """Test that the board initializes with correct marble positions."""
        # Test black positions
        for pos in [(-4, -4), (-3, -4), (-2, -4), (-1, -4), (0, -4)]:  # Bottom row
            idx = board._hex_to_idx[pos]
            assert board._board[idx] == 1, f"Position {pos} should be black"

        # Test white positions
        for pos in [(4, 4), (3, 4), (2, 4), (1, 4), (0, 4)]:  # Top row
            idx = board._hex_to_idx[pos]
            assert board._board[idx] == 2, f"Position {pos} should be white"

        # Test empty center positions
        for pos in [(0, 0), (1, 0), (-1, 0)]:
            idx = board._hex_to_idx[pos]
            assert board._board[idx] == 0, f"Position {pos} should be empty"

        # Count marbles
        black_count = np.sum(board._board == 1)
        white_count = np.sum(board._board == 2)
        assert black_count == 14, f"Should have 14 black marbles, got {black_count}"
        assert white_count == 14, f"Should have 14 white marbles, got {white_count}"

    def test_get_valid_moves_single_marble(self, empty_board):
        """Test valid moves generation for a single marble."""
        # Place a single black marble at center
        center_idx = empty_board._hex_to_idx[(0, 0)]
        empty_board._board[center_idx] = 1

        # Get valid moves
        moves = empty_board.get_valid_moves(1)

        # Should have geometric encoding shape
        assert moves.shape == (61, 6, 7)

        # Count single marble moves for the center cell
        single_moves = moves[center_idx, :, 0]  # All directions, move_type=0 (SINGLE_MARBLE)
        assert np.sum(single_moves) == 6, f"Center marble should have 6 moves, got {np.sum(single_moves)}"

    def test_get_valid_moves_two_marbles(self, empty_board):
        """Test valid moves generation for two adjacent marbles."""
        # Place two black marbles horizontally
        idx1 = empty_board._hex_to_idx[(0, 0)]
        idx2 = empty_board._hex_to_idx[(1, 0)]
        empty_board._board[idx1] = 1
        empty_board._board[idx2] = 1

        # Get valid moves
        moves = empty_board.get_valid_moves(1)

        # Total moves should include:
        # - Single marble moves (each marble can move to free spaces)
        # - Group moves (inline and broadside)
        total_moves = np.sum(moves)
        assert total_moves > 0, "Should have some valid moves"
        assert total_moves == 16, f"Two adjacent marbles should have 16 moves, got {total_moves}"

    def test_get_valid_moves_initial_board(self, board):
        """Test valid moves count at initial board position."""
        moves = board.get_valid_moves(1)

        # Count total moves
        total_moves = np.sum(moves)
        assert total_moves == 44, f"Initial position should have 44 moves for black, got {total_moves}"

        # Test symmetry - white should also have 44 moves
        white_moves = board.get_valid_moves(2)
        total_white_moves = np.sum(white_moves)
        assert total_white_moves == 44, f"Initial position should have 44 moves for white, got {total_white_moves}"

    def test_make_move_single_marble(self, empty_board):
        """Test making a single marble move."""
        # Place a black marble at center
        center_idx = empty_board._hex_to_idx[(0, 0)]
        empty_board._board[center_idx] = 1

        # Move right (direction 0) - geometric encoding: (front_marble, move_direction, move_type)
        # front_marble is the source marble position
        result = empty_board.make_move(center_idx, 0, 0, validate=False)

        # Check the move was successful
        target_idx = empty_board._hex_to_idx[(1, 0)]
        assert empty_board._board[center_idx] == 0, "Source should be empty"
        assert empty_board._board[target_idx] == 1, "Target should have the marble"

    def test_make_move_with_validation(self, empty_board):
        """Test that validation correctly accepts/rejects moves."""
        # Place a black marble at center
        center_idx = empty_board._hex_to_idx[(0, 0)]
        empty_board._board[center_idx] = 1

        # Valid move: move to empty space (geometric: front_marble, move_direction, move_type)
        result = empty_board.make_move(center_idx, 0, 0, validate=True)
        assert result == True, "Valid move should succeed"

        # Reset
        empty_board.empty_board()
        empty_board._board[center_idx] = 1

        # Place another marble where we want to move
        target_idx = empty_board._hex_to_idx[(1, 0)]
        empty_board._board[target_idx] = 1

        # Invalid move: try to move to occupied space
        result = empty_board.make_move(center_idx, 0, 0, validate=True)
        assert result == False, "Invalid move should be rejected"
        assert empty_board._board[center_idx] == 1, "Source marble should still be there"

    def test_make_move_group_inline(self, empty_board):
        """Test inline group move."""
        # Place two black marbles horizontally at center
        idx1 = empty_board._hex_to_idx[(0, 0)]
        idx2 = empty_board._hex_to_idx[(1, 0)]
        empty_board._board[idx1] = 1
        empty_board._board[idx2] = 1

        # Move the group right (inline)
        # Geometric encoding: (front_marble, move_direction, move_type)
        # front_marble = the front marble of the group = idx2 at (1, 0)
        # move_direction = 0 (right)
        # move_type = 1 (INLINE_2)
        result = empty_board.make_move(idx2, 0, 1, validate=True)

        assert result == True, "Valid inline move should succeed"
        assert empty_board._board[idx1] == 0, "First position should be empty"
        idx3 = empty_board._hex_to_idx[(2, 0)]
        assert empty_board._board[idx2] == 1, "Second position should have marble"
        assert empty_board._board[idx3] == 1, "Third position should have marble"

    def test_make_move_pushing(self, empty_board):
        """Test pushing opponent's marble."""
        # Place two black marbles and one white marble in a line
        idx1 = empty_board._hex_to_idx[(0, 0)]
        idx2 = empty_board._hex_to_idx[(1, 0)]
        idx3 = empty_board._hex_to_idx[(2, 0)]

        empty_board._board[idx1] = 1  # Black
        empty_board._board[idx2] = 1  # Black
        empty_board._board[idx3] = 2  # White

        # Push: 2 black marbles push 1 white marble
        # Geometric encoding: (front_marble, move_direction, move_type)
        # front_marble = the front marble of the black group = idx2 at (1, 0)
        # move_direction = 0 (right)
        # move_type = 1 (INLINE_2)
        result = empty_board.make_move(idx2, 0, 1, validate=True)

        assert result == True, "Pushing move should succeed"

        # Check final positions
        assert empty_board._board[idx1] == 0, "Position 0 should be empty"
        assert empty_board._board[idx2] == 1, "Position 1 should have black"
        assert empty_board._board[idx3] == 1, "Position 2 should have black"

        idx4 = empty_board._hex_to_idx[(3, 0)]
        assert empty_board._board[idx4] == 2, "Position 3 should have white (pushed)"

    def test_coordinate_conversion(self, empty_board):
        """Test conversion between hex coordinates and flat indices."""
        # Test center
        assert empty_board._hex_to_idx[(0, 0)] == 30
        assert AbaloneBoard.idx_to_hex(30) == (0, 0)

        # Test corners
        top_right = (4, 4)
        idx = empty_board._hex_to_idx[top_right]
        assert AbaloneBoard.idx_to_hex(idx) == top_right

        bottom_left = (-4, -4)
        idx = empty_board._hex_to_idx[bottom_left]
        assert AbaloneBoard.idx_to_hex(idx) == bottom_left

    def test_state_representation(self, board):
        """Test the get_state() method returns proper state representation."""
        state = board.get_state()

        # Should return a numpy array with features
        assert isinstance(state, np.ndarray)
        assert state.shape[0] == 9, "Should have 9 feature channels"
        assert state.shape[1] == 61, "Should have 61 positions"

        # Check that empty spaces are marked correctly
        empty_positions = (state[0] == 1.0)
        assert np.sum(empty_positions) == 33, f"Should have 33 empty positions, got {np.sum(empty_positions)}"

    def test_move_caching(self, board):
        """Test that move caching works correctly."""
        # First call should compute
        moves1 = board.get_valid_moves(1)

        # Second call should use cache
        moves2 = board.get_valid_moves(1)

        # Should be the same
        assert np.array_equal(moves1, moves2)

        # Make a move to invalidate cache
        # Find a valid move (geometric encoding)
        valid_indices = np.argwhere(moves1)
        front_marble, move_direction, move_type = valid_indices[0]

        board.make_move(front_marble, move_direction, move_type, validate=False)

        # Now get_valid_moves should recompute
        moves3 = board.get_valid_moves(2)  # Player 2's turn after making player 1's move

        # Should be different
        assert not np.array_equal(moves1, moves3)

    def test_board_copy(self, board):
        """Test that board copying works correctly."""
        # Make a copy
        board_copy = board.copy()

        # Should have the same state
        assert np.array_equal(board._board, board_copy._board)

        # Modify the copy
        board_copy._board[0] = 5

        # Original should be unchanged
        assert board._board[0] != 5

    def test_edge_positions_moves(self, empty_board):
        """Test that edge positions have correct number of moves."""
        # Corner position should have fewer neighbors
        corner_idx = empty_board._hex_to_idx[(4, 0)]
        empty_board._board[corner_idx] = 1

        moves = empty_board.get_valid_moves(1)
        # Geometric encoding: check single marble moves (move_type=0)
        corner_moves = moves[corner_idx, :, 0]

        # Corner has fewer than 6 neighbors
        assert np.sum(corner_moves) < 6, "Corner should have fewer than 6 moves"

    def test_no_valid_moves(self, empty_board):
        """Test that a marble surrounded by friendly marbles has no valid moves."""
        # Create a situation with no valid moves - marble surrounded by friendly marbles
        center_idx = empty_board._hex_to_idx[(0, 0)]
        empty_board._board[center_idx] = 1

        # Surround with friendly marbles (can't push own marbles)
        for direction in range(6):
            neighbor_idx = empty_board._neighbors[center_idx, direction]
            if neighbor_idx != -1:
                empty_board._board[neighbor_idx] = 1

        moves = empty_board.get_valid_moves(1)

        # Check that the center marble has no moves (geometric encoding: all move types)
        center_moves = moves[center_idx, :, :]
        center_total = np.sum(center_moves)

        assert center_total == 0, f"Marble at center surrounded by own pieces should have no moves, got {center_total}"

    def test_empty_board_method(self, board):
        """Test empty_board() method."""
        # Board should have marbles
        assert np.sum(board._board != 0) > 0

        # Empty it
        board.empty_board()

        # Should be all zeros
        assert np.sum(board._board) == 0

    def test_diagonal_group_moves(self, empty_board):
        """Test that diagonal groups (non-horizontal) work correctly."""
        # Create a diagonal group (top-left direction)
        idx1 = empty_board._hex_to_idx[(0, 0)]
        idx2 = empty_board._hex_to_idx[(0, 1)]
        empty_board._board[idx1] = 1
        empty_board._board[idx2] = 1

        moves = empty_board.get_valid_moves(1)
        total_moves = np.sum(moves)

        # Should have moves for both single marbles and the group
        assert total_moves == 16, f"Two diagonal marbles should have 16 moves, got {total_moves}"


class TestBoardSizes:
    """Test different board sizes (radius 2, 3, 4)."""

    def test_board_size_5_initialization(self):
        """Test radius 2 board (5×5, 19 positions)."""
        board = AbaloneBoard(size=5)
        board.initialize_board()

        # Check basic properties
        assert board.size == 5
        assert board.radius == 2
        assert board.num_positions == 19

        # Check marble counts (symmetric starting position)
        black_count = np.sum(board._board == 1)
        white_count = np.sum(board._board == 2)
        assert black_count == 7, f"Radius 2 should have 7 black marbles, got {black_count}"
        assert white_count == 7, f"Radius 2 should have 7 white marbles, got {white_count}"

        # Check coordinate mappings
        assert len(board._idx_to_hex) == 19
        assert len(board._hex_to_idx) == 19

        # Check neighbors array shape
        assert board._neighbors.shape == (19, 6)

    def test_board_size_7_initialization(self):
        """Test radius 3 board (7×7, 37 positions)."""
        board = AbaloneBoard(size=7)
        board.initialize_board()

        # Check basic properties
        assert board.size == 7
        assert board.radius == 3
        assert board.num_positions == 37

        # Check marble counts (symmetric starting position)
        black_count = np.sum(board._board == 1)
        white_count = np.sum(board._board == 2)
        assert black_count == 11, f"Radius 3 should have 11 black marbles, got {black_count}"
        assert white_count == 11, f"Radius 3 should have 11 white marbles, got {white_count}"

        # Check coordinate mappings
        assert len(board._idx_to_hex) == 37
        assert len(board._hex_to_idx) == 37

        # Check neighbors array shape
        assert board._neighbors.shape == (37, 6)

    def test_board_size_9_initialization(self):
        """Test radius 4 board (9×9, 61 positions) - standard Abalone."""
        board = AbaloneBoard(size=9)
        board.initialize_board()

        # Check basic properties
        assert board.size == 9
        assert board.radius == 4
        assert board.num_positions == 61

        # Check marble counts
        black_count = np.sum(board._board == 1)
        white_count = np.sum(board._board == 2)
        assert black_count == 14, f"Radius 4 should have 14 black marbles, got {black_count}"
        assert white_count == 14, f"Radius 4 should have 14 white marbles, got {white_count}"

        # Check coordinate mappings
        assert len(board._idx_to_hex) == 61
        assert len(board._hex_to_idx) == 61

        # Check neighbors array shape
        assert board._neighbors.shape == (61, 6)

    def test_invalid_board_size(self):
        """Test that invalid board sizes raise ValueError."""
        with pytest.raises(ValueError):
            AbaloneBoard(size=6)

        with pytest.raises(ValueError):
            AbaloneBoard(size=11)

    def test_static_cache_shared(self):
        """Test that static data is cached and shared across instances."""
        # Create first board
        board1 = AbaloneBoard(size=5)

        # Cache should now have radius 2 data
        assert 2 in AbaloneBoard._static_cache

        # Create second board of same size
        board2 = AbaloneBoard(size=5)

        # Both should reference same cached data
        assert board1._neighbors is board2._neighbors
        assert board1._group_composition is board2._group_composition

    def test_different_sizes_independent(self):
        """Test that different board sizes have independent data."""
        board5 = AbaloneBoard(size=5)
        board7 = AbaloneBoard(size=7)
        board9 = AbaloneBoard(size=9)

        # Should have different numbers of positions
        assert board5.num_positions == 19
        assert board7.num_positions == 37
        assert board9.num_positions == 61

        # Should have different neighbor arrays
        assert board5._neighbors.shape[0] == 19
        assert board7._neighbors.shape[0] == 37
        assert board9._neighbors.shape[0] == 61

    def test_small_board_valid_moves(self):
        """Test that valid moves work correctly on small board."""
        board = AbaloneBoard(size=5)
        board.initialize_board()

        # Get valid moves for black (player 1)
        moves = board.get_valid_moves(1)

        # Should have shape [19, 6, 7] for radius 2 board
        assert moves.shape == (19, 6, 7)

        # Should have some valid moves
        total_moves = np.sum(moves)
        assert total_moves > 0, "Should have valid moves on initialized small board"

    def test_medium_board_valid_moves(self):
        """Test that valid moves work correctly on medium board."""
        board = AbaloneBoard(size=7)
        board.initialize_board()

        # Get valid moves for black (player 1)
        moves = board.get_valid_moves(1)

        # Should have shape [37, 6, 7] for radius 3 board
        assert moves.shape == (37, 6, 7)

        # Should have some valid moves
        total_moves = np.sum(moves)
        assert total_moves > 0, "Should have valid moves on initialized medium board"

    def test_small_board_state_representation(self):
        """Test state representation for small board."""
        board = AbaloneBoard(size=5)
        board.initialize_board()

        state = board.get_state(fast_mode=True)

        # Should have correct shape for radius 2 board
        assert state.shape[0] == 9, "Should have 9 feature channels"
        assert state.shape[1] == 19, f"Should have 19 positions, got {state.shape[1]}"

        # Check marble counts in state
        black_positions = (state[1] == 1.0)
        white_positions = (state[2] == 1.0)
        assert np.sum(black_positions) == 7, "Should have 7 black marbles in state"
        assert np.sum(white_positions) == 7, "Should have 7 white marbles in state"

    def test_backward_compatibility_default_size(self):
        """Test that default board creation still works (backward compatibility)."""
        board = AbaloneBoard()  # No size specified
        board.initialize_board()

        # Should default to size 9 (standard Abalone)
        assert board.size == 9
        assert board.num_positions == 61
        assert np.sum(board._board == 1) == 14
        assert np.sum(board._board == 2) == 14

    def test_flip_state_small_board(self):
        """Test that flip_state_for_player_2 works correctly on small board."""
        board = AbaloneBoard(size=5)
        board.initialize_board()

        # Get state
        state = board.get_state(fast_mode=True)

        # Flip state
        flipped_state = board.flip_state_for_player_2(state)

        # Should have same shape
        assert flipped_state.shape == state.shape
        assert flipped_state.shape == (9, 19)

        # Black and white should be swapped
        # Original black count should equal flipped white count
        original_black = np.sum(state[1])
        original_white = np.sum(state[2])
        flipped_black = np.sum(flipped_state[1])
        flipped_white = np.sum(flipped_state[2])

        assert original_black == flipped_white, "Black should become white"
        assert original_white == flipped_black, "White should become black"

    def test_flip_board_small_board(self):
        """Test that flip_board_for_player_2 works correctly on small board."""
        board = AbaloneBoard(size=5)
        board.initialize_board()

        # Flip board
        flipped_board = board.flip_board_for_player_2()

        # Should have correct size
        assert flipped_board.shape == (19,)

        # Marble counts should be same but swapped
        original_black = np.sum(board._board == 1)
        original_white = np.sum(board._board == 2)
        flipped_black = np.sum(flipped_board == 1)
        flipped_white = np.sum(flipped_board == 2)

        assert original_black == flipped_white
        assert original_white == flipped_black

    def test_flip_state_medium_board(self):
        """Test that flip_state_for_player_2 works correctly on medium board."""
        board = AbaloneBoard(size=7)
        board.initialize_board()

        state = board.get_state(fast_mode=True)
        flipped_state = board.flip_state_for_player_2(state)

        assert flipped_state.shape == (9, 37)
        assert np.sum(state[1]) == np.sum(flipped_state[2])
        assert np.sum(state[2]) == np.sum(flipped_state[1])

    def test_make_move_small_board(self):
        """Test that make_move works correctly on small board."""
        board = AbaloneBoard(size=5)
        board.initialize_board()

        # Get valid moves for player 1
        valid_moves = board.get_valid_moves(1)
        assert valid_moves.shape == (19, 6, 7)

        # Find a valid move
        valid_indices = np.argwhere(valid_moves)
        assert len(valid_indices) > 0, "Should have valid moves"

        front_marble, move_direction, move_type = valid_indices[0]

        # Make the move
        success = board.make_move(front_marble, move_direction, move_type, validate=True)
        assert success, "Valid move should succeed"

        # Test bounds checking with out-of-range marble
        invalid_success = board.make_move(100, 0, 0)
        assert not invalid_success, "Out of bounds marble should be rejected"

    def test_make_move_medium_board(self):
        """Test that make_move works correctly on medium board."""
        board = AbaloneBoard(size=7)
        board.initialize_board()

        # Get valid moves
        valid_moves = board.get_valid_moves(1)
        assert valid_moves.shape == (37, 6, 7)

        # Find and execute a valid move
        valid_indices = np.argwhere(valid_moves)
        assert len(valid_indices) > 0

        front_marble, move_direction, move_type = valid_indices[0]
        success = board.make_move(front_marble, move_direction, move_type, validate=True)
        assert success

        # Test bounds - marble index 61 should be invalid on size 7 board
        invalid_success = board.make_move(61, 0, 0)
        assert not invalid_success, "Marble index 61 should be invalid on 37-position board"

    def test_make_move_validation_raises_errors(self):
        """Test that make_move raises errors when validate=True and move is invalid."""
        board = AbaloneBoard(size=5)
        board.initialize_board()

        # Test 1: Out of bounds marble index
        with pytest.raises(ValueError, match="out of range"):
            board.make_move(100, 0, 0, validate=True)

        # Test 2: Invalid direction
        with pytest.raises(ValueError, match="move_direction"):
            board.make_move(0, 10, 0, validate=True)

        # Test 3: Invalid move type
        with pytest.raises(ValueError, match="move_type"):
            board.make_move(0, 0, 10, validate=True)

        # Test 4: Empty position
        with pytest.raises(ValueError, match="No marble"):
            board.make_move(9, 0, 0, validate=True)  # Position 9 should be empty

        # Test 5: Invalid move (not in valid moves set)
        valid_moves = board.get_valid_moves(1)
        invalid_indices = np.argwhere(valid_moves == 0)
        if len(invalid_indices) > 0:
            front_marble, move_direction, move_type = invalid_indices[0]
            # Make sure there's a marble at this position
            if board._board[front_marble] == 1:
                with pytest.raises(ValueError, match="Invalid move"):
                    board.make_move(front_marble, move_direction, move_type, validate=True)

    def test_make_move_validation_backward_compatible(self):
        """Test that validate=False returns False instead of raising errors."""
        board = AbaloneBoard(size=5)
        board.initialize_board()

        # With validate=False (default), should return False, not raise
        result = board.make_move(100, 0, 0, validate=False)
        assert result is False, "Should return False for invalid move when validate=False"

        # Default behavior (no validate parameter) should also return False
        result = board.make_move(100, 0, 0)
        assert result is False, "Should return False by default"

        # Invalid direction
        result = board.make_move(0, 10, 0)
        assert result is False

        # Invalid move type
        result = board.make_move(0, 0, 10)
        assert result is False

    def test_make_move_execution_failure_raises_error(self):
        """Test that RuntimeError is raised if move execution fails after validation."""
        # This test verifies that if validation passes but execution fails,
        # we get a RuntimeError (which would indicate a bug in the move logic)
        # This is hard to trigger without mocking, so we'll just document the behavior
        board = AbaloneBoard(size=5)
        board.initialize_board()

        # Valid moves should execute successfully
        valid_moves = board.get_valid_moves(1)
        valid_indices = np.argwhere(valid_moves)
        if len(valid_indices) > 0:
            front_marble, move_direction, move_type = valid_indices[0]
            result = board.make_move(front_marble, move_direction, move_type, validate=True)
            assert result is True, "Valid move should execute successfully"
