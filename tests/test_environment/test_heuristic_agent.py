import pytest
import numpy as np
from environment.board import AbaloneBoard
from agents.heuristic_agent import HeuristicAgent
import sys

class TestHeuristicAgent:
    @pytest.fixture
    def empty_board(self):
        return AbaloneBoard()
    
    def test_symmetric_evaluation(self, empty_board):
        """Test that the heuristic evaluation is symmetric for equivalent positions."""
        
        # Create agents for both players
        black_agent = HeuristicAgent(player=1)
        white_agent = HeuristicAgent(player=2)
        
        def setup_and_evaluate(board, positions_black, positions_white):
            """Helper to setup board and get evaluation."""
            board.empty_board()
            # Place black marbles
            for pos in positions_black:
                board.board[pos] = 1
            # Place white marbles
            for pos in positions_white:
                board.board[pos] = 2
            # Get state instead of passing board
            state = board.get_state(fast_mode=True)  # We can use fast mode for heuristic
            return black_agent._evaluate_position(state), white_agent._evaluate_position(state)
        
        def mirror_position(pos):
            """Mirror a position through the center (point symmetry)."""
            x, y = pos
            return (-x, -y)  # Invert both coordinates for point symmetry
        
        # Test cases with symmetric positions
        test_cases = [
            # Empty center (no marbles)
            ([], []),
            
            # Two marbles in line near edges
            ([(3, 3), (4, 3)], [(-3, -3), (-4, -3)]),
            
            # Three marbles in line near edges
            ([(2, 4), (3, 4), (4, 4)], [(-2, -4), (-3, -4), (-4, -4)]),
            
            # All corners and their neighbors
            ([
                (4, 4), (3, 4),     # Top right corner
                (4, -4), (4, -3),   # Bottom right corner
                (-4, -4), (-3, -4), # Bottom left corner
                (-4, 4), (-4, 3),   # Top left corner
            ], [
                (-4, -4), (-3, -4), # Bottom left corner
                (-4, 4), (-4, 3),   # Top left corner
                (4, 4), (3, 4),     # Top right corner
                (4, -4), (4, -3),   # Bottom right corner
            ]),
            
            # Complex pattern with marbles in all quadrants, avoiding center
            ([
                (4, 4), (3, 4),     # Top right
                (4, -4), (3, -4),   # Bottom right
                (-4, -4), (-3, -4), # Bottom left
                (-4, 4), (-3, 4),   # Top left
                (2, 3), (3, 3),     # Near top right
                (2, -3), (3, -3),   # Near bottom right
            ], [
                (-4, -4), (-3, -4), # Bottom left
                (-4, 4), (-3, 4),   # Top left
                (4, 4), (3, 4),     # Top right
                (4, -4), (3, -4),   # Bottom right
                (-2, -3), (-3, -3), # Near bottom left
                (-2, 3), (-3, 3),   # Near top left
            ]),
        ]
        
        for black_positions, white_positions in test_cases:
            # Get evaluations from both perspectives
            black_score, white_score = setup_and_evaluate(
                empty_board, black_positions, white_positions)
            
            # Mirror positions for opposite perspective
            mirrored_black = [mirror_position(pos) for pos in black_positions]
            mirrored_white = [mirror_position(pos) for pos in white_positions]
            
            # Get evaluations with mirrored positions
            black_score_mirrored, white_score_mirrored = setup_and_evaluate(
                empty_board, mirrored_black, mirrored_white)
            
            print(f"\nTest case: Black at {black_positions}, White at {white_positions}", file=sys.stderr)
            print(f"Black's perspective - Original: {black_score:.2f}, Mirrored: {black_score_mirrored:.2f}", file=sys.stderr)
            print(f"White's perspective - Original: {white_score:.2f}, Mirrored: {white_score_mirrored:.2f}", file=sys.stderr)
            
            # Original and mirrored positions should give same scores
            assert abs(black_score - black_score_mirrored) < 1e-10, \
                f"Inconsistent black evaluation: Original {black_score}, Mirrored {black_score_mirrored}"
            assert abs(white_score - white_score_mirrored) < 1e-10, \
                f"Inconsistent white evaluation: Original {white_score}, Mirrored {white_score_mirrored}"
    
    def test_position_weights_symmetry(self, empty_board):
        """Test that position weights are symmetric for both players."""
        black_agent = HeuristicAgent(player=1)
        white_agent = HeuristicAgent(player=2)
        
        # Test symmetry of weights
        for i in range(61):
            x, y = black_agent._index_to_coord(i)
            mirrored_pos = (-x, -y)  # Point symmetry through center
            mirrored_idx = black_agent._coord_to_index(mirrored_pos)
            
            black_weight = black_agent.position_weights[i]
            white_weight = white_agent.position_weights[mirrored_idx]
            
            print(f"\nPosition ({x}, {y}) - Index {i}", file=sys.stderr)
            print(f"Black weight: {black_weight:.3f}, White weight at ({-x}, {-y}): {white_weight:.3f}", file=sys.stderr)
            
            # Weights should be equal for symmetric positions
            assert abs(black_weight - white_weight) < 1e-10, \
                f"Asymmetric weights at ({x}, {y}): Black {black_weight}, White {white_weight}" 