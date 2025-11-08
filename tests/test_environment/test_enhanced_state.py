import numpy as np
import pytest
from environment.board import AbaloneBoard
import timeit
import statistics

def test_state_shape():
    """Test that the state has the correct shape and type."""
    board = AbaloneBoard()
    state = board.get_state()
    assert state.shape == (9, 61)  # Updated for 9 channels
    assert state.dtype == np.float32

def test_occupancy_channels():
    """Test that the occupancy channels are one-hot encoded."""
    board = AbaloneBoard()
    board.initialize_board()
    state = board.get_state()
    
    # Check that each position has exactly one 1 in the occupancy channels
    for pos in range(61):
        assert sum(state[0:3, pos]) == 1
        assert all(val in [0, 1] for val in state[0:3, pos])

def test_distance_features():
    """Test distance features for various positions."""
    board = AbaloneBoard()
    board.empty_board()
    
    # Test positions and their expected distances
    test_cases = [
        ((0, 0), 0.0),    # Center
        ((4, 0), 1.0),    # Edge
        ((2, 2), 0.5),    # Intermediate
        ((-3, -1), 0.75), # Between center and edge
        ((4, 4), 1.0),    # Corner
    ]
    
    for pos, expected_dist in test_cases:
        idx = AbaloneBoard.hex_to_idx(pos)
        state = board.get_state()
        
        # Channel 3: Distance from center (normalized by 4)
        dist_from_center = max(abs(pos[0]), abs(pos[1])) if pos[0] * pos[1] >= 0 else (abs(pos[0]) + abs(pos[1]))
        expected_dist_from_center = dist_from_center / 4.0
        assert np.isclose(state[3, idx], expected_dist_from_center), f"Distance from center incorrect for position {pos}"
        
        # Channel 4: Distance from edge (normalized by 4)
        expected_dist_from_edge = (4 - dist_from_center) / 4.0
        assert np.isclose(state[4, idx], expected_dist_from_edge), f"Distance from edge incorrect for position {pos}"

def test_neighbor_counts():
    """Test neighbor counting for different configurations."""
    board = AbaloneBoard()
    board.empty_board()
    
    # Test case 1: Isolated marbles
    board.board[(0, 0)] = 1  # Black marble in center
    board.board[(2, 0)] = 2  # White marble with no neighbors
    
    state = board.get_state()
    center_idx = AbaloneBoard.hex_to_idx((0, 0))
    isolated_idx = AbaloneBoard.hex_to_idx((2, 0))
    
    assert state[5, center_idx] == 0  # No friendly neighbors
    assert state[6, center_idx] == 0  # No enemy neighbors
    assert state[5, isolated_idx] == 0  # No friendly neighbors
    assert state[6, isolated_idx] == 0  # No enemy neighbors
    
    # Test case 2: Mixed neighbors
    board.empty_board()
    # Create a pattern with mixed neighbors
    positions = {
        (0, 0): 1,    # Center black
        (1, 0): 1,    # Black neighbor
        (-1, 0): 2,   # White neighbor
        (0, 1): 1,    # Black neighbor
        (0, -1): 2,   # White neighbor
    }
    for pos, value in positions.items():
        board.board[pos] = value
    
    state = board.get_state()
    center_idx = AbaloneBoard.hex_to_idx((0, 0))
    
    assert np.isclose(state[5, center_idx], 2/6)  # 2 friendly neighbors
    assert np.isclose(state[6, center_idx], 2/6)  # 2 enemy neighbors

def test_group_membership():
    """Test group membership detection for various configurations."""
    board = AbaloneBoard()
    board.empty_board()
    
    # Test case 1: Single marbles
    board.board[(0, 0)] = 1
    state = board.get_state()
    idx = AbaloneBoard.hex_to_idx((0, 0))
    assert state[7, idx] == 0  # Single marble has no group membership
    
    # Test case 2: Pair of marbles
    board.empty_board()
    board.board[(0, 0)] = 1
    board.board[(1, 0)] = 1
    state = board.get_state()
    idx1 = AbaloneBoard.hex_to_idx((0, 0))
    idx2 = AbaloneBoard.hex_to_idx((1, 0))
    assert state[7, idx1] == 0.5  # Part of a pair
    assert state[7, idx2] == 0.5  # Part of a pair
    
    # Test case 3: Triple of marbles
    board.empty_board()
    board.board[(0, 0)] = 1
    board.board[(1, 0)] = 1
    board.board[(2, 0)] = 1
    state = board.get_state()
    idx1 = AbaloneBoard.hex_to_idx((0, 0))
    idx2 = AbaloneBoard.hex_to_idx((1, 0))
    idx3 = AbaloneBoard.hex_to_idx((2, 0))
    assert state[7, idx1] == 1.0  # Part of a triple
    assert state[7, idx2] == 1.0  # Part of a triple
    assert state[7, idx3] == 1.0  # Part of a triple
    
    # Test case 4: Multiple groups
    board.empty_board()
    # Create two separate groups with clear separation
    # Pair at bottom (using positions from initial black setup)
    board.board[(-4, -4)] = 1
    board.board[(-3, -4)] = 1  # Pair at bottom row
    
    # Triple at top (using positions from initial white setup)
    board.board[(2, 4)] = 1
    board.board[(3, 4)] = 1
    board.board[(4, 4)] = 1  # Triple at top row
    
    state = board.get_state()
    pair_idx1 = AbaloneBoard.hex_to_idx((-4, -4))
    pair_idx2 = AbaloneBoard.hex_to_idx((-3, -4))
    triple_idx1 = AbaloneBoard.hex_to_idx((2, 4))
    triple_idx2 = AbaloneBoard.hex_to_idx((3, 4))
    triple_idx3 = AbaloneBoard.hex_to_idx((4, 4))
    
    assert state[7, pair_idx1] == 0.5  # Part of a pair
    assert state[7, pair_idx2] == 0.5  # Part of a pair
    assert state[7, triple_idx1] == 1.0  # Part of a triple
    assert state[7, triple_idx2] == 1.0  # Part of a triple
    assert state[7, triple_idx3] == 1.0  # Part of a triple

def test_complex_threats():
    """Test threat detection in complex scenarios."""
    board = AbaloneBoard()
    
    # Test case 1: Complex rim threat with multiple groups
    board.empty_board()
    # Set up a complex threat scenario with multiple groups
    board.board[(-4, 0)] = 1  # Black marble on rim
    board.board[(-3, 0)] = 1  # Supporting black marble
    board.board[(-2, 0)] = 2  # White marble
    board.board[(-1, 0)] = 2  # White marble
    board.board[(0, 0)] = 2   # White marble
    
    state = board.get_state()
    rim_idx = AbaloneBoard.hex_to_idx((-4, 0))
    assert state[8, rim_idx] == 1  # Should detect threat from three white marbles
    
    # Test case 2: Multiple threat directions
    board.empty_board()
    # Set up threats from multiple directions
    board.board[(4, 4)] = 1   # Black marble in corner
    board.board[(3, 4)] = 2   # White marble
    board.board[(2, 4)] = 2   # White marble
    board.board[(4, 3)] = 2   # White marble in different direction
    board.board[(4, 2)] = 2   # White marble
    
    state = board.get_state()
    corner_idx = AbaloneBoard.hex_to_idx((4, 4))
    assert state[8, corner_idx] == 1  # Should detect threat from either direction
    
    # Test case 3: Blocked threats
    board.empty_board()
    # Set up a scenario where threats are blocked
    board.board[(-4, 0)] = 1  # Black marble on rim
    board.board[(-3, 0)] = 1  # Friendly blocking marble
    board.board[(-2, 0)] = 2  # White marble
    board.board[(-1, 0)] = 2  # White marble
    
    state = board.get_state()
    rim_idx = AbaloneBoard.hex_to_idx((-4, 0))
    assert state[8, rim_idx] == 0  # Should not detect threat due to friendly blocker
    
    # Test case 4: Diagonal threats
    board.empty_board()
    # Set up diagonal threat pattern
    board.board[(4, 4)] = 1   # Black marble in corner
    board.board[(3, 3)] = 2   # White marble
    board.board[(2, 2)] = 2   # White marble
    
    state = board.get_state()
    corner_idx = AbaloneBoard.hex_to_idx((4, 4))
    assert state[8, corner_idx] == 1  # Should detect diagonal threat

def test_state_consistency():
    """Test that state representation remains consistent across different board configurations."""
    board = AbaloneBoard()
    
    # Test multiple board configurations
    configurations = [
        # Empty board
        [],
        # Single marble
        [((0, 0), 1)],
        # Two marbles
        [((0, 0), 1), ((1, 0), 2)],
        # Complex configuration
        [((0, 0), 1), ((1, 0), 1), ((2, 0), 1),  # Black group
         ((-1, 0), 2), ((-2, 0), 2),             # White group
         ((0, 2), 1), ((1, 2), 2)]               # Mixed positions
    ]
    
    for config in configurations:
        board.empty_board()
        for pos, value in config:
            board.board[pos] = value
            
        # Get state multiple times and verify consistency
        state1 = board.get_state()
        state2 = board.get_state()
        state3 = board.get_state()
        
        # All states should be identical
        np.testing.assert_array_equal(state1, state2)
        np.testing.assert_array_equal(state2, state3)
        
        # Verify channel properties
        assert np.all(state1[0:3] >= 0) and np.all(state1[0:3] <= 1)  # Occupancy channels
        assert np.all(state1[3:5] >= 0) and np.all(state1[3:5] <= 1)  # Distance features
        assert np.all(state1[5:7] >= 0) and np.all(state1[5:7] <= 1)  # Neighbor counts
        assert np.all(state1[7] >= 0) and np.all(state1[7] <= 1)      # Group membership
        assert np.all(state1[8] >= 0) and np.all(state1[8] <= 1)      # Threats

def test_rim_tip_threat():
    """Test threat detection for a marble on a rim tip."""
    board = AbaloneBoard()
    board.empty_board()
    
    # Set up a tip threat scenario
    # Place a black marble at the tip (-4, -4)
    board.board[(-4, -4)] = 1
    # Place two white marbles in position to threaten
    board.board[(-3, -4)] = 2  # First enemy marble
    board.board[(-2, -4)] = 2  # Second enemy marble
    
    state = board.get_state()
    tip_idx = AbaloneBoard.hex_to_idx((-4, -4))
    assert state[8, tip_idx] == 1  # Should be under threat

def test_rim_side_threat():
    """Test threat detection for a marble on a rim side."""
    board = AbaloneBoard()
    board.empty_board()
    
    # Set up a side threat scenario
    # Place a black marble on the side (-4, 0)
    board.board[(-4, 0)] = 1
    # Place two white marbles in position to threaten inward
    board.board[(-3, 0)] = 2  # First enemy marble
    board.board[(-2, 0)] = 2  # Second enemy marble
    
    state = board.get_state()
    side_idx = AbaloneBoard.hex_to_idx((-4, 0))
    assert state[8, side_idx] == 1  # Should be under threat

def test_rim_expulsion_threat():
    """Test expulsion threat detection for a marble on the rim."""
    board = AbaloneBoard()
    board.empty_board()
    
    # Set up an expulsion threat scenario
    # Place a black marble on the rim (-4, 0)
    board.board[(-4, 0)] = 1
    # Place a friendly black marble next to it
    board.board[(-3, 0)] = 1
    # Place three white marbles in position to push both off
    board.board[(-2, 0)] = 2  # First enemy marble
    board.board[(-1, 0)] = 2  # Second enemy marble
    board.board[(0, 0)] = 2  # Third enemy marble

    state = board.get_state()
    rim_idx = AbaloneBoard.hex_to_idx((-4, 0))
    assert state[8, rim_idx] == 1  # Should be under threat

def test_no_threat_scenarios():
    """Test scenarios where marbles should not be under threat."""
    board = AbaloneBoard()
    board.empty_board()
    
    # Test case 1: Single enemy marble not enough for threat
    board.board[(-4, -4)] = 1  # Black marble at tip
    board.board[(-3, -4)] = 2  # Single white marble
    
    state = board.get_state()
    tip_idx = AbaloneBoard.hex_to_idx((-4, -4))
    assert state[8, tip_idx] == 0  # Should not be under threat
    
    # Test case 2: Friendly marble blocking
    board.empty_board()
    board.board[(-4, 0)] = 1  # Black marble on side
    board.board[(-3, 0)] = 1  # Friendly marble blocking
    board.board[(-2, 0)] = 2  # White marble
    board.board[(-1, 0)] = 2  # White marble
    
    print("\nTest case 2 - Board state:")
    print(board)
    print("\nChecking threats...")
    
    state = board.get_state()
    side_idx = AbaloneBoard.hex_to_idx((-4, 0))
    assert state[8, side_idx] == 0  # Should not be under threat
    
    # Test case 3: Enemy marbles not in threatening position
    board.empty_board()
    board.board[(-4, 0)] = 1  # Black marble on side
    board.board[(-3, 1)] = 2  # White marble (not in threatening position)
    board.board[(-3, -1)] = 2  # White marble (not in threatening position)
    
    state = board.get_state()
    side_idx = AbaloneBoard.hex_to_idx((-4, 0))
    assert state[8, side_idx] == 0  # Should not be under threat

def test_state_flipping():
    """Test that state flipping preserves distance features and threat indicators."""
    board = AbaloneBoard()
    board.initialize_board()
    original_state = board.get_state()
    flipped_state = board.flip_state_for_player_2(original_state)
    
    # Check that distance features remain unchanged
    np.testing.assert_array_equal(original_state[3], flipped_state[3])  # Distance from center
    np.testing.assert_array_equal(original_state[4], flipped_state[4])  # Distance from edge
    
    # Verify occupancy channels are properly flipped
    # Count marbles in original state
    black_count_original = np.sum(original_state[1])
    white_count_original = np.sum(original_state[2])
    
    # Count marbles in flipped state
    black_count_flipped = np.sum(flipped_state[1])
    white_count_flipped = np.sum(flipped_state[2])
    
    # Verify counts remain the same
    assert black_count_original == white_count_flipped
    assert white_count_original == black_count_flipped
    
    # Check that neighbor counts are properly flipped
    # Friendly neighbors in original become enemy neighbors in flipped
    np.testing.assert_array_equal(original_state[5], flipped_state[6])
    # Enemy neighbors in original become friendly neighbors in flipped
    np.testing.assert_array_equal(original_state[6], flipped_state[5])
    
    # Check that group indicators are properly flipped
    # Group indicators should be preserved at flipped positions
    # Get positions of groups in original state
    groups_original = original_state[7] > 0
    # Get positions of groups in flipped state
    groups_flipped = flipped_state[7] > 0
    # The number of grouped marbles should be the same
    assert np.sum(groups_original) == np.sum(groups_flipped)
    # The group values (0.5 for pairs, 1.0 for triples) should be preserved
    group_values_original = original_state[7][groups_original]
    group_values_flipped = flipped_state[7][groups_flipped]
    assert np.array_equal(np.sort(group_values_original), np.sort(group_values_flipped))
    
    # Check that threat indicators are properly flipped
    # Threats to black marbles become threats to white marbles and vice versa
    black_threats_original = np.logical_and(original_state[8] > 0, original_state[1] > 0)
    white_threats_flipped = np.logical_and(flipped_state[8] > 0, flipped_state[2] > 0)
    np.testing.assert_array_equal(black_threats_original, white_threats_flipped)

def get_simple_state(board):
    """Simplified version of get_state with only 5 channels."""
    state = np.zeros((3, 61), dtype=np.float32)
    
    # For each valid position
    idx = 0
    for y in range(4, -5, -1):  # Top to bottom
        for x in range(-4, 5):  # Left to right
            pos = (x, y)
            if board.is_valid_position(pos):
                # Set occupancy channels (0-2)
                val = board.board[pos]
                if val == 0:
                    state[0, idx] = 1  # Empty
                elif val == 1:
                    state[1, idx] = 1  # Black
                else:  # val == 2
                    state[2, idx] = 1  # White
                                
                idx += 1
    
    return state

def test_state_performance_comparison():
    """Compare performance between simple, basic, and enhanced state generation."""
    board = AbaloneBoard()
    board.initialize_board()
    
    n_iterations = 1000
    
    # Time the simple state generation (5 channels)
    simple_times = []
    for _ in range(n_iterations):
        start_time = timeit.default_timer()
        get_simple_state(board)
        simple_times.append(timeit.default_timer() - start_time)
    
    # Time the basic state generation (3 channels)
    basic_times = []
    for _ in range(n_iterations):
        start_time = timeit.default_timer()
        board.get_state(fast_mode=True)
        basic_times.append(timeit.default_timer() - start_time)
    
    # Time the enhanced state generation (9 channels)
    enhanced_times = []
    for _ in range(n_iterations):
        start_time = timeit.default_timer()
        board.get_state(fast_mode=False)
        enhanced_times.append(timeit.default_timer() - start_time)
    
    # Calculate statistics
    simple_avg = statistics.mean(simple_times) * 1000
    basic_avg = statistics.mean(basic_times) * 1000
    enhanced_avg = statistics.mean(enhanced_times) * 1000
    
    print("\n" + "="*50)
    print("State Generation Performance Comparison")
    print("="*50)
    print(f"\nSimple State (5 channels):")
    print(f"  - Average: {simple_avg:.3f} ms")
    print(f"  - Min: {min(simple_times)*1000:.3f} ms")
    print(f"  - Max: {max(simple_times)*1000:.3f} ms")
    
    print(f"\nBasic State (3 channels):")
    print(f"  - Average: {basic_avg:.3f} ms")
    print(f"  - Min: {min(basic_times)*1000:.3f} ms")
    print(f"  - Max: {max(basic_times)*1000:.3f} ms")
    
    print(f"\nEnhanced State (9 channels):")
    print(f"  - Average: {enhanced_avg:.3f} ms")
    print(f"  - Min: {min(enhanced_times)*1000:.3f} ms")
    print(f"  - Max: {max(enhanced_times)*1000:.3f} ms")
    
    print(f"\nRelative Performance:")
    print(f"  - Basic takes {basic_avg/simple_avg:.2f}x vs Simple")
    print(f"  - Enhanced takes {enhanced_avg/simple_avg:.2f}x vs Simple")
    print(f"  - Enhanced takes {enhanced_avg/basic_avg:.2f}x vs Basic")
    print("="*50)

if __name__ == '__main__':
    pytest.main([__file__]) 