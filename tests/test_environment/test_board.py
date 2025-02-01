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
        return AbaloneBoard()
    
    def test_is_valid_position(self, board):
        # Test each quadrant
        assert board.is_valid_position((4, 1))     # Top-right
        assert board.is_valid_position((3, -1))    # Bottom-right
        assert board.is_valid_position((-3, 1))    # Top-left
        assert board.is_valid_position((-4, -1))   # Bottom-left
        
        # Test invalid positions
        assert not board.is_valid_position((5, 0))
        assert not board.is_valid_position((0, 5))
        
        # Test edge cases
        assert board.is_valid_position((0, 0))     # Center
        assert board.is_valid_position((4, 0))     # Right edge
        assert board.is_valid_position((-4, 0))    # Left edge
        assert board.is_valid_position((0, 4))     # Top edge
        assert board.is_valid_position((0, -4))    # Bottom edge

    def test_initial_board_state(self, board):
        # Test black positions
        for pos in [(-4, -4), (-3, -4), (-2, -4), (-1, -4), (0, -4)]:  # Bottom row
            assert board.board[pos] == 1
            
        # Test white positions
        for pos in [(4, 4), (3, 4), (2, 4), (1, 4), (0, 4)]:  # Bottom row
            assert board.board[pos] == 2
            
        # Test empty center positions
        for pos in [(0, 0), (1, 0), (-1, 0)]:
            assert board.board[pos] == 0

    def test_inline_group_detection(self, empty_board):
        # Horizontal lines
        assert empty_board._is_inline_group([(0, 0), (1, 0)])
        assert empty_board._is_inline_group([(0, 0), (1, 0), (2, 0)])
        assert empty_board._is_inline_group([(-1, 0), (0, 0), (1, 0)])
        
        # Top-left diagonal lines
        assert empty_board._is_inline_group([(0, 0), (0, 1)])
        assert empty_board._is_inline_group([(0, 0), (0, 1), (0, 2)])
        
        # Top-right diagonal lines
        assert empty_board._is_inline_group([(0, 0), (1, 1)])
        assert empty_board._is_inline_group([(0, 0), (1, 1), (2, 2)])
        
        # Not inline groups
        assert not empty_board._is_inline_group([(0, 0), (1, 0), (1, 1)])  # Different directions
        assert not empty_board._is_inline_group([(0, 0), (1, 1), (1, 0)])  # Different directions
        assert not empty_board._is_inline_group([(0, 0), (2, 0)])          # Gap
        assert not empty_board._is_inline_group([(0, 0), (0, 2)])          # Gap
        assert not empty_board._is_inline_group([(0, 0), (2, 2)])          # Gap
        assert not empty_board._is_inline_group([])                         # Empty group
        assert not empty_board._is_inline_group([(0, 0)])                  # Single marble
        
    def test_group_finding(self, empty_board):
        # Simple 2x2 square
        positions = [(0, 0), (1, 0), (0, 1), (1, 1)]
        groups = empty_board._find_marble_groups(positions)
        expected_groups = [
            [(0, 0), (1, 0)],  # Horizontal
            [(0, 0), (0, 1)],  # Top-left diagonal
            [(0, 0), (1, 1)],  # Top-right diagonal
            [(0, 1), (1, 1)],  # Horizontal
            [(1, 0), (1, 1)]   # Top-left diagonal
        ]
        assert sorted(groups) == sorted(expected_groups)
        
        # Line of 3 horizontal
        positions = [(0, 0), (1, 0), (2, 0)]
        groups = empty_board._find_marble_groups(positions)
        expected_groups = [
            [(0, 0), (1, 0)],
            [(1, 0), (2, 0)],
            [(0, 0), (1, 0), (2, 0)]
        ]
        assert sorted(groups) == sorted(expected_groups)
        
        # Line of 3 top-left diagonal
        positions = [(0, 0), (0, 1), (0, 2)]
        groups = empty_board._find_marble_groups(positions)
        expected_groups = [
            [(0, 0), (0, 1)],
            [(0, 1), (0, 2)],
            [(0, 0), (0, 1), (0, 2)]
        ]
        assert sorted(groups) == sorted(expected_groups)
        
        # Line of 3 top-right diagonal
        positions = [(0, 0), (1, 1), (2, 2)]
        groups = empty_board._find_marble_groups(positions)
        expected_groups = [
            [(0, 0), (1, 1)],
            [(1, 1), (2, 2)],
            [(0, 0), (1, 1), (2, 2)]
        ]
        assert sorted(groups) == sorted(expected_groups)
        
        # Empty positions
        assert empty_board._find_marble_groups([]) == []
        # Single marble
        assert empty_board._find_marble_groups([(0, 0)]) == []

    def test_inline_moves(self, empty_board):
        """Test basic inline moves without pushing."""
        # Setup a horizontal line of 2
        empty_board.board[0, 0] = 1
        empty_board.board[1, 0] = 1
        
        moves = empty_board._get_inline_moves([(0, 0), (1, 0)])
        expected_moves = [
            [((1, 0), (2, 0)), ((0, 0), (1, 0))],   # Forward (front to back)
            [((0, 0), (-1, 0)), ((1, 0), (0, 0))]   # Backward (back to front)
        ]
        assert moves == expected_moves
        
        # Test line of 3
        empty_board.board = np.zeros((9, 9))
        empty_board.board[0, 0] = empty_board.board[1, 0] = empty_board.board[2, 0] = 1
        moves = empty_board._get_inline_moves([(0, 0), (1, 0), (2, 0)])
        expected_moves = [
            [((2, 0), (3, 0)), ((1, 0), (2, 0)), ((0, 0), (1, 0))],   # Forward (front to back)
            [((0, 0), (-1, 0)), ((1, 0), (0, 0)), ((2, 0), (1, 0))]   # Backward (back to front)
        ]
        assert moves == expected_moves

    def test_broadside_moves(self, empty_board):
        # Setup a horizontal line of 2
        empty_board.board[0, 0] = 1
        empty_board.board[1, 0] = 1
        
        moves = empty_board._get_broadside_moves([(0, 0), (1, 0)])
        expected_moves = [
            [((0, 0), (0, 1)), ((1, 0), (1, 1))],      # Top-left
            [((0, 0), (0, -1)), ((1, 0), (1, -1))],    # Bottom-right
            [((0, 0), (1, 1)), ((1, 0), (2, 1))],      # Top-right
            [((0, 0), (-1, -1)), ((1, 0), (0, -1))]    # Bottom-left
        ]
        assert sorted(moves) == sorted(expected_moves)
        
        # Test with blocked position
        empty_board.board[0, 1] = 2  # Block one move
        moves = empty_board._get_broadside_moves([(0, 0), (1, 0)])
        expected_moves = [
            [((0, 0), (0, -1)), ((1, 0), (1, -1))],    # Bottom-right
            [((0, 0), (1, 1)), ((1, 0), (2, 1))],      # Top-right
            [((0, 0), (-1, -1)), ((1, 0), (0, -1))]    # Bottom-left
        ]
        assert sorted(moves) == sorted(expected_moves)
        
        # Test line of 3
        empty_board.board = np.zeros((9, 9))
        empty_board.board[0, 0] = empty_board.board[1, 0] = empty_board.board[2, 0] = 1
        moves = empty_board._get_broadside_moves([(0, 0), (1, 0), (2, 0)])
        expected_moves = [
            [((0, 0), (0, 1)), ((1, 0), (1, 1)), ((2, 0), (2, 1))],       # Top-left
            [((0, 0), (0, -1)), ((1, 0), (1, -1)), ((2, 0), (2, -1))],    # Bottom-right
            [((0, 0), (1, 1)), ((1, 0), (2, 1)), ((2, 0), (3, 1))],       # Top-right
            [((0, 0), (-1, -1)), ((1, 0), (0, -1)), ((2, 0), (1, -1))]    # Bottom-left
        ]
        assert sorted(moves) == sorted(expected_moves)

    def test_pushing_moves(self, empty_board):
        """Test all pushing scenarios including expelling marbles."""
        
        def setup_board():
            empty_board.board = np.zeros((9, 9))
            return empty_board
        
        # Test pushing one marble (horizontal)
        board = setup_board()
        board.board[0, 0] = board.board[1, 0] = 1  # Two black marbles
        board.board[2, 0] = 2  # One white marble
        
        moves = board._get_inline_moves([(0, 0), (1, 0)])
        expected_moves = [
            [((2, 0), (3, 0)), ((1, 0), (2, 0)), ((0, 0), (1, 0))],  # Push forward (front to back)
            [((0, 0), (-1, 0)), ((1, 0), (0, 0))]  # Normal backward (back to front)
        ]
        assert moves == expected_moves
        
        # Test pushing marble off the board (horizontal)
        board = setup_board()
        board.board[2, 0] = board.board[3, 0] = 1  # Two black marbles near edge
        board.board[4, 0] = 2  # One white marble at edge
        
        moves = board._get_inline_moves([(2, 0), (3, 0)])
        expected_moves = [
            [((4, 0), None), ((3, 0), (4, 0)), ((2, 0), (3, 0))],  # Push and expel (front to back)
            [((2, 0), (1, 0)), ((3, 0), (2, 0))]  # Normal backward (back to front)
        ]
        assert moves == expected_moves
        
        # Test pushing marble off the board (diagonal top-right)
        board = setup_board()
        board.board[2, 2] = board.board[3, 3] = 1  # Two black marbles near edge
        board.board[4, 4] = 2  # One white marble at edge
        
        moves = board._get_inline_moves([(2, 2), (3, 3)])
        expected_moves = [
            [((4, 4), None), ((3, 3), (4, 4)), ((2, 2), (3, 3))],  # Push and expel (front to back)
            [((2, 2), (1, 1)), ((3, 3), (2, 2))]  # Normal backward (back to front)
        ]
        assert moves == expected_moves
        
        # Test pushing marble off the board (diagonal top-left)
        board = setup_board()
        board.board[0, 2] = board.board[0, 3] = 1  # Two black marbles near edge
        board.board[0, 4] = 2  # One white marble at edge
        
        moves = board._get_inline_moves([(0, 2), (0, 3)])
        expected_moves = [
            [((0, 4), None), ((0, 3), (0, 4)), ((0, 2), (0, 3)) ],  # Push and expel
            [((0, 2), (0, 1)), ((0, 3), (0, 2))]  # Normal backward
        ]
        assert moves == expected_moves
        
        # Test pushing two marbles with one expelled
        board = setup_board()
        board.board[0, 0] = board.board[1, 0] = board.board[2, 0] = 1  # Three black marbles
        board.board[3, 0] = board.board[4, 0] = 2  # Two white marbles
        
        moves = board._get_inline_moves([(0, 0), (1, 0), (2, 0)])
        expected_moves = [
            [((4, 0), None), ((3, 0), (4, 0)), ((2, 0), (3, 0)), 
             ((1, 0), (2, 0)), ((0, 0), (1, 0))],  # Push and expel (front to back)
            [((0, 0), (-1, 0)), ((1, 0), (0, 0)), ((2, 0), (1, 0))]  # Normal backward (back to front)
        ]
        assert moves == expected_moves
        
        # Test invalid pushes
        board = setup_board()
        board.board[0, 0] = board.board[1, 0] = 1  # Two black marbles
        board.board[2, 0] = board.board[3, 0] = 2  # Two white marbles
        
        moves = board._get_inline_moves([(0, 0), (1, 0)])
        expected_moves = [
            [((0, 0), (-1, 0)), ((1, 0), (0, 0))]  # Only backward move possible
        ]
        assert moves == expected_moves
        
        # Test backward pushing
        board = setup_board()
        board.board[2, 0] = board.board[3, 0] = 1  # Two black marbles
        board.board[1, 0] = 2  # One white marble
        
        moves = board._get_inline_moves([(2, 0), (3, 0)])
        expected_moves = [
            [((3, 0), (4, 0)), ((2, 0), (3, 0))],  # Forward move (front to back)
            [((1, 0), (0, 0)), ((2, 0), (1, 0)), ((3, 0), (2, 0))]  # Backward push (front to back)
        ]   
        assert (moves) == expected_moves
        
        # Test backward pushing with expelling
        board = setup_board()
        board.board[-3, 0] = board.board[-2, 0] = 1  # Two black marbles
        board.board[-4, 0] = 2  # One white marble at edge
        
        moves = board._get_inline_moves([(-3, 0), (-2, 0)])
        expected_moves = [
            [((-2, 0), (-1, 0)), ((-3, 0), (-2, 0))],  # Normal forward move
            [((-4, 0), None), ((-3, 0), (-4, 0)), ((-2, 0), (-3, 0))]  # Push and expel backward
        ]
        assert moves == expected_moves

    def test_get_valid_moves(self, empty_board):
        """Test get_valid_moves returns correct dictionary of moves."""
        # Setup a simple board with two black marbles and one white marble
        board = empty_board
        board.board[0, 0] = board.board[1, 0] = 1  # Two black marbles
        board.board[2, 0] = 2  # One white marble
        
        # Get valid moves for black (player 1)
        valid_moves = board.get_valid_moves(1)
        
        # Test pushing move
        pushing_move = (((1, 0), (2, 0)), ((0, 0), (1, 0)))
        assert pushing_move in valid_moves
        complete_pushing = [((2, 0), (3, 0)), ((1, 0), (2, 0)), ((0, 0), (1, 0))]
        assert valid_moves[pushing_move] == complete_pushing
        
        # Test single marble moves
        single_move = (((0, 0), (-1, 0)),)
        assert single_move in valid_moves
        assert valid_moves[single_move] == [((0, 0), (-1, 0))]

    def test_make_move(self, empty_board):
        """Test make_move executes moves correctly."""
        # Setup board with pushing scenario
        board = empty_board
        board.board[0, 0] = board.board[1, 0] = 1  # Two black marbles
        board.board[2, 0] = 2  # One white marble
        
        # Test valid pushing move
        player_move = [((1, 0), (2, 0)), ((0, 0), (1, 0))]
        assert board.make_move(player_move, 1) == True
        
        # Verify board state after move
        assert board.board[3, 0] == 2  # White marble pushed
        assert board.board[2, 0] == 1  # Black marble moved
        assert board.board[1, 0] == 1  # Black marble moved
        assert board.board[0, 0] == 0  # Original position empty
        
        # Test expulsion scenario
        board.board = np.zeros((9, 9))
        board.board[2, 0] = board.board[3, 0] = 1  # Two black marbles
        board.board[4, 0] = 2  # White marble at edge
        
        player_move = [((3, 0), (4, 0)), ((2, 0), (3, 0))]
        assert board.make_move(player_move, 1) == True
        
        # Verify expulsion
        assert board.board[4, 0] == 1  # Black marble at edge
        assert board.board[3, 0] == 1  # Black marble moved
        assert board.board[2, 0] == 0  # Original position empty
        
        # Test invalid move
        invalid_move = [((0, 0), (1, 0))]  # Move from empty space
        assert board.make_move(invalid_move, 1) == False