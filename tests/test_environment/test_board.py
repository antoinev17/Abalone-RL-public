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
