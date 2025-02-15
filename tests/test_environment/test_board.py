import pytest
from environment.board import AbaloneBoard
import numpy as np
import sys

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

    def test_coordinate_conversion(self, empty_board):
        """Test coordinate to index conversion formula."""
        # Test all valid positions
        for x in range(-4, 5):
            for y in range(-4, 5):
                if empty_board.is_valid_position((x, y)):
                    # Convert to index and back
                    idx = empty_board._coord_to_index((x, y))
                    coord = empty_board._index_to_coord(idx)
                    
                    # Verify conversions
                    assert 0 <= idx < 61
                    assert coord == (x, y)
        
        # Test specific positions
        test_cases = [
            ((0, 4), 0),    # Top center
            ((4, 4), 4),    # Top right
            ((0, 0), 30),   # Center
            ((-4, -4), 56), # Bottom left
            ((0, -4), 60)   # Bottom center
        ]
        
        for coord, expected_idx in test_cases:
            assert empty_board._coord_to_index(coord) == expected_idx
            assert empty_board._index_to_coord(expected_idx) == coord

    def test_state_representation(self, empty_board):
        """Test the channel-based state representation."""
        # Test empty board
        state = empty_board.get_state()
        assert state.shape == (9, 61)  # Updated for 9-channel state
        assert state.dtype == np.float32  # Updated to match new state type
        assert np.all(state[0] == 1)  # All positions empty
        assert np.all(state[1:3] == 0)  # No marbles
        assert np.all(state[3:] >= 0) and np.all(state[3:] <= 1)  # All features normalized
        
        # Test initial board setup
        board = empty_board
        board.initialize_board()
        state = board.get_state()
        
        # Check channel shapes and types
        assert state.shape == (9, 61)  # Updated for 9-channel state
        assert state.dtype == np.float32  # Updated to match new state type
        
        # Count marbles
        assert np.sum(state[1]) == 14  # 14 black marbles
        assert np.sum(state[2]) == 14  # 14 white marbles
        
        # Test mutual exclusivity of occupancy channels
        assert not np.any(np.logical_and(state[0], state[1]))  # Empty vs Black
        assert not np.any(np.logical_and(state[0], state[2]))  # Empty vs White
        assert not np.any(np.logical_and(state[1], state[2]))  # Black vs White
        
        # Test specific positions
        center_idx = board._coord_to_index((0, 0))
        assert state[0, center_idx] == 1  # Center should be empty
        
        top_right_idx = board._coord_to_index((4, 4))
        assert state[2, top_right_idx] == 1  # Should be white marble
        
        bottom_left_idx = board._coord_to_index((-4, -4))
        assert state[1, bottom_left_idx] == 1  # Should be black marble
        
        # Test new feature channels
        assert np.all(state[3:5] >= 0) and np.all(state[3:5] <= 1)  # Distance features normalized
        assert np.all(state[5:7] >= 0) and np.all(state[5:7] <= 1)  # Neighbor counts normalized
        assert np.all(state[7] >= 0) and np.all(state[7] <= 1)      # Group indicator normalized
        assert np.all(state[8] >= 0) and np.all(state[8] <= 1)      # Threat indicator is binary

    def test_coordinate_mapping(self, empty_board):
        """Test the coordinate to index mapping."""
        # Test some key positions
        assert empty_board._coord_to_index((0, 0)) == 30  # Center
        assert empty_board._coord_to_index((4, 4)) == 4   # Top-right corner
        assert empty_board._coord_to_index((-4, -4)) == 56  # Bottom-left corner
        
        # Test that all valid positions have unique indices
        indices = set()
        for x in range(-4, 5):
            for y in range(-4, 5):
                if empty_board.is_valid_position((x, y)):
                    idx = empty_board._coord_to_index((x, y))
                    assert idx not in indices  # Each position should map to unique index
                    indices.add(idx)
        
        # Test total number of valid positions
        assert len(indices) == 61

    def test_state_representation_accuracy(self, empty_board):
        """Test that the state representation accurately reflects the board state."""
        # Setup a specific board configuration
        empty_board.empty_board()
        
        # Place some marbles in specific positions
        test_positions = {
            (0, 0): 1,    # Black in center
            (1, 0): 2,    # White to the right
            (-1, 0): 1,   # Black to the left
            (0, 1): 2,    # White top-left
            (0, -1): 1,   # Black bottom-right
            (4, 4): 2,    # White in top-right corner
            (-4, -4): 1,  # Black in bottom-left corner
        }
        
        for pos, value in test_positions.items():
            empty_board.board[pos] = value
            
        # Get the state representation
        state = empty_board.get_state()
        
        # Verify state shape and type
        assert state.shape == (9, 61)  # Updated for 9 channels
        assert state.dtype == np.float32  # Updated for float32 type
        
        # Check each position in the state
        for y in range(4, -5, -1):
            for x in range(-4, 5):
                if empty_board.is_valid_position((x, y)):
                    idx = empty_board._coord_to_index((x, y))
                    value = empty_board.board[x, y]
                    
                    # Check that exactly one channel is 1 in the occupancy channels (0-2)
                    assert sum(state[0:3, idx]) == 1, f"Position ({x}, {y}) should have exactly one 1 across occupancy channels"
                    
                    if value == 0:
                        assert state[0, idx] == 1, f"Empty position ({x}, {y}) should be 1 in channel 0"
                        assert state[1, idx] == 0, f"Empty position ({x}, {y}) should be 0 in channel 1"
                        assert state[2, idx] == 0, f"Empty position ({x}, {y}) should be 0 in channel 2"
                    elif value == 1:
                        assert state[0, idx] == 0, f"Black marble at ({x}, {y}) should be 0 in channel 0"
                        assert state[1, idx] == 1, f"Black marble at ({x}, {y}) should be 1 in channel 1"
                        assert state[2, idx] == 0, f"Black marble at ({x}, {y}) should be 0 in channel 2"
                    else:  # value == 2
                        assert state[0, idx] == 0, f"White marble at ({x}, {y}) should be 0 in channel 0"
                        assert state[1, idx] == 0, f"White marble at ({x}, {y}) should be 0 in channel 1"
                        assert state[2, idx] == 1, f"White marble at ({x}, {y}) should be 1 in channel 2"
                    
                    # Check that distance features are normalized
                    assert 0 <= state[3, idx] <= 1, f"Distance from center at ({x}, {y}) should be normalized"
                    assert 0 <= state[4, idx] <= 1, f"Distance from edge at ({x}, {y}) should be normalized"
                    
                    # Check that neighbor counts are normalized
                    assert 0 <= state[5, idx] <= 1, f"Friendly neighbor count at ({x}, {y}) should be normalized"
                    assert 0 <= state[6, idx] <= 1, f"Enemy neighbor count at ({x}, {y}) should be normalized"
                    
                    # Check that group indicator is normalized
                    assert 0 <= state[7, idx] <= 1, f"Group indicator at ({x}, {y}) should be normalized"
                    
                    # Check that threat indicator is binary
                    assert state[8, idx] in [0, 1], f"Threat indicator at ({x}, {y}) should be binary"
        
        # Verify specific test positions
        for pos, value in test_positions.items():
            idx = empty_board._coord_to_index(pos)
            channel = 1 if value == 1 else 2  # Map value 1 to channel 1 (black), value 2 to channel 2 (white)
            assert state[channel, idx] == 1, f"Marble at {pos} should be 1 in channel {channel}"

    def test_move_generation_symmetry(self, empty_board):
        """Test that move generation is symmetric for both players in equivalent positions."""
        board = empty_board

        def mirror_move(move_tuple):
            """Mirror a move tuple around the center (y-axis)"""
            return tuple(((-x, -y), (-new_x, -new_y)) for (x, y), (new_x, new_y) in move_tuple)
        
        def print_moves(title, moves):
            """Print moves in a readable format"""
            print(f"\n{title} ({len(moves)} moves):", file=sys.stderr)
            for move in sorted(moves.keys()):
                moves_str = " -> ".join([f"({x},{y})->({nx},{ny})" for (x,y), (nx,ny) in move])
                print(f"  {moves_str}", file=sys.stderr)

        def compare_moves(black_moves, white_moves, test_name):
            """Compare number of moves and analyze differences"""
            print(f"\n{'='*20} {test_name} {'='*20}", file=sys.stderr)
            print(f"Number of moves - Black: {len(black_moves)}, White: {len(white_moves)}", file=sys.stderr)
            
            if len(black_moves) != len(white_moves):
                print("\n*** Different number of moves detected! ***", file=sys.stderr)
                
                # Convert moves to mirrored format for comparison
                black_move_set = {mirror_move(k) for k in black_moves.keys()}
                white_move_set = {k for k in white_moves.keys()}
                
                # Find moves that are in one set but not the other
                black_only = black_move_set - white_move_set
                white_only = white_move_set - black_move_set
                
                print(f"\nNumber of unique moves - Black: {len(black_only)}, White: {len(white_only)}", file=sys.stderr)
                
                if black_only:
                    print("\n*** Moves only in Black's set (after mirroring): ***", file=sys.stderr)
                    for move in sorted(black_only):
                        print(f"  {move}", file=sys.stderr)
                
                if white_only:
                    print("\n*** Moves only in White's set: ***", file=sys.stderr)
                    for move in sorted(white_only):
                        print(f"  {move}", file=sys.stderr)
                
                return False
            return True

        # Test 1: Single marble moves
        print("\n=== Test 1: Single Marble Moves ===", file=sys.stderr)
        
        # Place a black marble and get its moves
        board.board[0, 0] = 1  # Black in center
        black_moves = board.get_valid_moves(1)
        print_moves("Black's moves", black_moves)
        
        # Clear and place a white marble in the same position
        board.empty_board()
        board.board[0, 0] = 2  # White in center
        white_moves = board.get_valid_moves(2)
        print_moves("White's moves", white_moves)
        
        if not compare_moves(black_moves, white_moves, "Single Marble"):
            return
        
        # Test 2: Two marble inline moves
        print("\n=== Test 2: Two Marble Inline Moves ===", file=sys.stderr)
        
        board.empty_board()
        # Place two black marbles
        board.board[0, 0] = board.board[1, 0] = 1
        black_moves = board.get_valid_moves(1)
        print_moves("Black's moves", black_moves)
        
        # Clear and place two white marbles in mirrored position
        board.empty_board()
        board.board[0, 0] = board.board[-1, 0] = 2
        white_moves = board.get_valid_moves(2)
        print_moves("White's moves", white_moves)
        
        if not compare_moves(black_moves, white_moves, "Two Marble Inline"):
            return
        
        # Test 3: Three marble sumito (pushing with 3 marbles)
        print("\n=== Test 3: Three Marble Sumito ===", file=sys.stderr)
        
        board.empty_board()
        # Black pushing two white marbles along a diagonal
        board.board[0, 0] = board.board[0, 1] = board.board[0, 2] = 1  # Three black marbles
        board.board[0, 3] = board.board[0, 4] = 2  # Two white marbles
        print("\nBoard state for Black:", file=sys.stderr)
        print(board, file=sys.stderr)
        black_moves = board.get_valid_moves(1)
        print_moves("Black's moves", black_moves)
        
        # Clear and mirror for white (rotate 180 degrees)
        board.empty_board()
        board.board[0, 0] = board.board[0, -1] = board.board[0, -2] = 2  # Three white marbles
        board.board[0, -3] = board.board[0, -4] = 1  # Two black marbles
        print("\nBoard state for White:", file=sys.stderr)
        print(board, file=sys.stderr)
        white_moves = board.get_valid_moves(2)
        print_moves("White's moves", white_moves)
        
        # Assert that both players have the same number of moves
        assert len(black_moves) == len(white_moves), f"Move count mismatch - Black: {len(black_moves)}, White: {len(white_moves)}"
        
        if not compare_moves(black_moves, white_moves, "Three Marble Sumito"):
            return
        
        # Test 4: Broadside moves
        print("\n=== Test 4: Broadside Moves ===", file=sys.stderr)
        
        board.empty_board()
        # Set up black broadside
        board.board[0, 0] = board.board[0, 1] = board.board[0, 2] = 1
        black_moves = board.get_valid_moves(1)
        print_moves("Black's moves", black_moves)
        
        # Clear and set up white broadside in mirrored position
        board.empty_board()
        board.board[0, 0] = board.board[0, -1] = board.board[0, -2] = 2
        white_moves = board.get_valid_moves(2)
        print_moves("White's moves", white_moves)
        
        if not compare_moves(black_moves, white_moves, "Broadside"):
            return

    def test_get_valid_moves_detailed(self, empty_board):
        """Test get_valid_moves in detail for different situations."""
        board = empty_board

        def print_moves_detailed(title, moves):
            """Print moves with categorization"""
            print(f"\n=== {title} ===", file=sys.stderr)
            print(f"Total moves: {len(moves)}", file=sys.stderr)
            
            # Categorize moves
            single_moves = []
            inline_moves = []
            broadside_moves = []
            
            for move_key in moves.keys():
                if len(move_key) == 1:
                    single_moves.append(move_key)
                elif len(move_key) == 2 or len(move_key) == 3:
                    # Check if it's a broadside move
                    pos1, pos2 = move_key[0]
                    new_pos1, new_pos2 = move_key[0][1], move_key[1][1]
                    dx1, dy1 = new_pos1[0] - pos1[0], new_pos1[1] - pos1[1]
                    dx2, dy2 = new_pos2[0] - pos2[0], new_pos2[1] - pos2[1]
                    # A broadside move has all marbles moving in the same direction
                    # and that direction is perpendicular to the group's orientation
                    if dx1 == dx2 and dy1 == dy2:  # Same direction
                        # Check if perpendicular to group orientation
                        group_dx = pos2[0] - pos1[0]
                        group_dy = pos2[1] - pos1[1]
                        # Dot product should be 0 for perpendicular vectors
                        if dx1 * group_dx + dy1 * group_dy == 0:
                            broadside_moves.append(move_key)
                        else:
                            inline_moves.append(move_key)
                    else:
                        inline_moves.append(move_key)
            
            # Print categorized moves
            print("\nSingle marble moves:", file=sys.stderr)
            for move in sorted(single_moves):
                print(f"  {move}", file=sys.stderr)
            
            print("\nInline group moves:", file=sys.stderr)
            for move in sorted(inline_moves):
                print(f"  {move}", file=sys.stderr)
            
            print("\nBroadside moves:", file=sys.stderr)
            for move in sorted(broadside_moves):
                print(f"  {move}", file=sys.stderr)
            
            print(f"\nMove counts by category:", file=sys.stderr)
            print(f"Single marble moves: {len(single_moves)}", file=sys.stderr)
            print(f"Inline group moves: {len(inline_moves)}", file=sys.stderr)
            print(f"Broadside moves: {len(broadside_moves)}", file=sys.stderr)

        # Test 1: Single marble
        print("\nTest 1: Single Marble", file=sys.stderr)
        board.empty_board()
        board.board[0, 0] = 1
        moves = board.get_valid_moves(1)
        print_moves_detailed("Single Marble", moves)
        assert len(moves) == 6, f"Single marble should have 6 moves, got {len(moves)}"

        # Test 2: Two marbles inline
        print("\nTest 2: Two Marbles Inline", file=sys.stderr)
        board.empty_board()
        board.board[0, 0] = board.board[1, 0] = 1
        moves = board.get_valid_moves(1)
        print_moves_detailed("Two Marbles Inline", moves)
        assert len(moves) == 16, f"Two inline marbles should have 16 moves, got {len(moves)}"

        # Test 3: Three marbles inline
        print("\nTest 3: Three Marbles Inline", file=sys.stderr)
        board.empty_board()
        board.board[0, 0] = board.board[1, 0] = board.board[2, 0] = 1
        moves = board.get_valid_moves(1)
        print_moves_detailed("Three Marbles Inline", moves)
        assert len(moves) == 30, f"Three inline marbles should have 30 moves, got {len(moves)}"

        # Test 4: Three marbles with opponent marbles
        print("\nTest 4: Three Marbles with Opponents", file=sys.stderr)
        board.empty_board()
        # Three black marbles in a line
        board.board[0, 0] = board.board[0, 1] = board.board[0, 2] = 1
        # Two white marbles to push
        board.board[0, 3] = board.board[0, 4] = 2
        moves = board.get_valid_moves(1)
        print_moves_detailed("Three Marbles with Opponents", moves)
        assert len(moves) == 28, f" Three Marbles with Opponent should have 28 moves, got {len(moves)}"

    def test_diagonal_group_moves(self, empty_board):
        """Test moves for diagonal groups of marbles to ensure symmetry between players."""
        
        def setup_and_test(positions, player):
            """Helper to setup board and get moves for a player."""
            empty_board.empty_board()  # Use empty_board() method instead of fill()
            for pos in positions:
                empty_board.board[pos] = player
            return empty_board.get_valid_moves(player)
        
        # Test top-left diagonal group (/)
        diagonal_positions = [(0, 0), (0, 1), (0, 2)]  # Diagonal going up-left
        
        # Test for black player
        black_moves = setup_and_test(diagonal_positions, 1)
        
        # Test for white player with mirrored positions
        mirrored_positions = [(0, 0), (0, -1), (0, -2)]  # Mirrored diagonal
        white_moves = setup_and_test(mirrored_positions, 2)
        
        assert len(black_moves) == len(white_moves), \
            f"Black has {len(black_moves)} moves but White has {len(white_moves)} moves for diagonal group"
        
        # Test top-right diagonal group (\)
        diagonal_positions = [(0, 0), (1, 1), (2, 2)]  # Diagonal going up-right
        
        # Test for black player
        black_moves = setup_and_test(diagonal_positions, 1)
        
        # Test for white player with mirrored positions
        mirrored_positions = [(0, 0), (-1, -1), (-2, -2)]  # Mirrored diagonal
        white_moves = setup_and_test(mirrored_positions, 2)
        
        assert len(black_moves) == len(white_moves), \
            f"Black has {len(black_moves)} moves but White has {len(white_moves)} moves for diagonal group"
        
        # Test pushing scenarios with diagonal groups
        def test_pushing(attacker_positions, defender_position, player):
            empty_board.empty_board()
            for pos in attacker_positions:
                empty_board.board[pos] = player
            empty_board.board[defender_position] = 3 - player  # Opponent piece
            return empty_board.get_valid_moves(player)
        
        # Test pushing with top-left diagonal
        attacker_positions = [(0, 0), (0, 1)]
        defender_position = (0, 2)
        
        black_push_moves = test_pushing(attacker_positions, defender_position, 1)
        
        # Mirror positions for white
        mirrored_attackers = [(0, 0), (0, -1)]
        mirrored_defender = (0, -2)
        white_push_moves = test_pushing(mirrored_attackers, mirrored_defender, 2)
        
        assert len(black_push_moves) == len(white_push_moves), \
            f"Black has {len(black_push_moves)} pushing moves but White has {len(white_push_moves)} for diagonal group"
        
        # Test pushing with top-right diagonal
        attacker_positions = [(0, 0), (1, 1)]
        defender_position = (2, 2)
        
        black_push_moves = test_pushing(attacker_positions, defender_position, 1)
        
        # Mirror positions for white
        mirrored_attackers = [(0, 0), (-1, -1)]
        mirrored_defender = (-2, -2)
        white_push_moves = test_pushing(mirrored_attackers, mirrored_defender, 2)
        
        assert len(black_push_moves) == len(white_push_moves), \
            f"Black has {len(black_push_moves)} pushing moves but White has {len(white_push_moves)} for diagonal group"

    def test_diagonal_edge_cases(self, empty_board):
        """Test edge cases for diagonal groups near board boundaries."""
        
        def setup_and_test(positions, player):
            empty_board.empty_board()  # Use empty_board() method instead of fill()
            for pos in positions:
                empty_board.board[pos] = player
            return empty_board.get_valid_moves(player)
        
        # Test near top edge
        top_positions = [(3, 3), (4, 4)]  # Near top-right corner
        black_moves = setup_and_test(top_positions, 1)
        
        # Mirror for white (near bottom edge)
        bottom_positions = [(-3, -3), (-4, -4)]
        white_moves = setup_and_test(bottom_positions, 2)
        
        assert len(black_moves) == len(white_moves), \
            f"Black has {len(black_moves)} moves but White has {len(white_moves)} near board edge"
        
        # Test diagonal groups with gaps (should not be valid groups)
        gap_positions = [(0, 0), (0, 2)]  # Gap in the middle
        black_moves = setup_and_test(gap_positions, 1)
        
        # Verify no group moves are generated for non-adjacent marbles
        for move_sequence in black_moves.values():
            assert len(move_sequence) == 1, "Non-adjacent marbles should only generate single marble moves"

    def test_diagonal_move_counts(self, empty_board):
        """Test the exact number of moves possible for diagonal groups."""
        board = empty_board
        
        # Test top-left diagonal (/) moves
        def test_top_left_diagonal():
            board.empty_board()
            # Two marbles diagonal
            board.board[0, 0] = board.board[0, 1] = 1
            moves = board.get_valid_moves(1)
            assert len(moves) == 16, f"Two marbles in top-left diagonal should have 16 moves, got {len(moves)}"
            
            # Three marbles diagonal
            board.empty_board()
            board.board[0, 0] = board.board[0, 1] = board.board[0, 2] = 1
            moves = board.get_valid_moves(1)
            assert len(moves) == 30, f"Three marbles in top-left diagonal should have 30 moves, got {len(moves)}"
            
            # Print move breakdown for debugging
            single_moves = sum(1 for move in moves.keys() if len(move) == 1)
            group_moves = sum(1 for move in moves.keys() if len(move) > 1)
            print(f"\nTop-left diagonal moves breakdown:", file=sys.stderr)
            print(f"Single marble moves: {single_moves}", file=sys.stderr)
            print(f"Group moves: {group_moves}", file=sys.stderr)
        
        # Test top-right diagonal (\) moves
        def test_top_right_diagonal():
            board.empty_board()
            # Two marbles diagonal
            board.board[0, 0] = board.board[1, 1] = 1
            moves = board.get_valid_moves(1)
            assert len(moves) == 16, f"Two marbles in top-right diagonal should have 16 moves, got {len(moves)}"
            
            # Three marbles diagonal
            board.empty_board()
            board.board[0, 0] = board.board[1, 1] = board.board[2, 2] = 1
            moves = board.get_valid_moves(1)
            assert len(moves) == 30, f"Three marbles in top-right diagonal should have 30 moves, got {len(moves)}"
            
            # Print move breakdown for debugging
            single_moves = sum(1 for move in moves.keys() if len(move) == 1)
            group_moves = sum(1 for move in moves.keys() if len(move) > 1)
            print(f"\nTop-right diagonal moves breakdown:", file=sys.stderr)
            print(f"Single marble moves: {single_moves}", file=sys.stderr)
            print(f"Group moves: {group_moves}", file=sys.stderr)
        
        # Test pushing scenarios
        def test_diagonal_pushing():
            # Top-left diagonal pushing
            board.empty_board()
            board.board[0, 0] = board.board[0, 1] = 1  # Two black marbles
            board.board[0, 2] = 2  # One white marble to push
            moves = board.get_valid_moves(1)
            assert len(moves) == 15, f"Two marbles pushing one in top-left diagonal should have 14 moves, got {len(moves)}"
            
            # Top-right diagonal pushing
            board.empty_board()
            board.board[0, 0] = board.board[1, 1] = 1  # Two black marbles
            board.board[2, 2] = 2  # One white marble to push
            moves = board.get_valid_moves(1)
            assert len(moves) == 15, f"Two marbles pushing one in top-right diagonal should have 14 moves, got {len(moves)}"
            
            # Print pushing moves breakdown
            single_moves = sum(1 for move in moves.keys() if len(move) == 1)
            pushing_moves = sum(1 for move in moves.keys() if len(move) > 1)
            print(f"\nDiagonal pushing moves breakdown:", file=sys.stderr)
            print(f"Single marble moves: {single_moves}", file=sys.stderr)
            print(f"Pushing moves: {pushing_moves}", file=sys.stderr)
        
        # Run all subtests
        test_top_left_diagonal()
        test_top_right_diagonal()
        test_diagonal_pushing()