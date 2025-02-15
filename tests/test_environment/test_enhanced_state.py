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
    """Test that distance features are properly normalized."""
    board = AbaloneBoard()
    state = board.get_state()
    
    # Check that distance features are normalized between 0 and 1
    assert np.all(state[3:5] >= 0)
    assert np.all(state[3:5] <= 1)
    
    # Check center position has expected values
    center_idx = board._coord_to_index((0, 0))
    assert state[3, center_idx] == 0  # Distance from center should be 0
    assert state[4, center_idx] == 1  # Distance from edge should be 1
    
    # Check corner positions have expected values
    corner_positions = [(-4, -4), (-4, 0), (0, -4), (4, 4), (4, 0), (0, 4)]
    for pos in corner_positions:
        if board.is_valid_position(pos):
            idx = board._coord_to_index(pos)
            assert state[3, idx] == 1  # Distance from center should be 1
            assert state[4, idx] == 0  # Distance from edge should be 0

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
    tip_idx = board._coord_to_index((-4, -4))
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
    side_idx = board._coord_to_index((-4, 0))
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
    rim_idx = board._coord_to_index((-4, 0))
    assert state[8, rim_idx] == 1  # Should be under threat

def test_no_threat_scenarios():
    """Test scenarios where marbles should not be under threat."""
    board = AbaloneBoard()
    board.empty_board()
    
    # Test case 1: Single enemy marble not enough for threat
    board.board[(-4, -4)] = 1  # Black marble at tip
    board.board[(-3, -4)] = 2  # Single white marble
    
    state = board.get_state()
    tip_idx = board._coord_to_index((-4, -4))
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
    side_idx = board._coord_to_index((-4, 0))
    assert state[8, side_idx] == 0  # Should not be under threat
    
    # Test case 3: Enemy marbles not in threatening position
    board.empty_board()
    board.board[(-4, 0)] = 1  # Black marble on side
    board.board[(-3, 1)] = 2  # White marble (not in threatening position)
    board.board[(-3, -1)] = 2  # White marble (not in threatening position)
    
    state = board.get_state()
    side_idx = board._coord_to_index((-4, 0))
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
    state = np.zeros((5, 61), dtype=np.float32)
    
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
                
                # Calculate and set distance from center (channel 3)
                dist_from_center = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
                state[3, idx] = dist_from_center / 4.0  # Normalize by max distance
                
                # Calculate and set distance from edge (channel 4)
                dist_from_edge = 4 - dist_from_center  # Invert distance from center
                state[4, idx] = dist_from_edge / 4.0  # Normalize by max distance
                
                idx += 1
    
    return state

def test_state_performance_comparison():
    """Compare performance between simple and enhanced state generation."""
    board = AbaloneBoard()
    board.initialize_board()
    
    # Number of iterations for timing
    n_iterations = 100
    
    # Time the simple state generation
    simple_times = []
    for _ in range(n_iterations):
        start_time = timeit.default_timer()
        get_simple_state(board)
        simple_times.append(timeit.default_timer() - start_time)
    
    # Time the enhanced state generation
    enhanced_times = []
    for _ in range(n_iterations):
        start_time = timeit.default_timer()
        board.get_state()
        enhanced_times.append(timeit.default_timer() - start_time)
    
    # Calculate statistics
    simple_avg = statistics.mean(simple_times) * 1000  # Convert to ms
    enhanced_avg = statistics.mean(enhanced_times) * 1000
    simple_std = statistics.stdev(simple_times) * 1000
    enhanced_std = statistics.stdev(enhanced_times) * 1000
    
    print(f"\nPerformance Comparison (over {n_iterations} iterations):")
    print(f"Simple State (5 channels):")
    print(f"  - Average: {simple_avg:.2f} ms")
    print(f"  - Std Dev: {simple_std:.2f} ms")
    print(f"  - Min: {min(simple_times)*1000:.2f} ms")
    print(f"  - Max: {max(simple_times)*1000:.2f} ms")
    
    print(f"\nEnhanced State (9 channels):")
    print(f"  - Average: {enhanced_avg:.2f} ms")
    print(f"  - Std Dev: {enhanced_std:.2f} ms")
    print(f"  - Min: {min(enhanced_times)*1000:.2f} ms")
    print(f"  - Max: {max(enhanced_times)*1000:.2f} ms")
    
    print(f"\nRelative Performance:")
    print(f"  - Enhanced takes {enhanced_avg/simple_avg:.1f}x longer than Simple")
    
    # Optional: Add assertions to catch major performance regressions
    assert enhanced_avg < 0.1 * 1000, f"Enhanced state generation took {enhanced_avg:.2f} ms, exceeding 100ms threshold"
    assert simple_avg < 0.05 * 1000, f"Simple state generation took {simple_avg:.2f} ms, exceeding 50ms threshold"

if __name__ == '__main__':
    pytest.main([__file__]) 