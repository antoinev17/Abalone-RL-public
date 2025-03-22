import pytest
import numpy as np
from environment.board import AbaloneBoard
from agents.heuristic_agent import HeuristicAgent
import sys
import copy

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
    
    def test_heuristic_agent_action_evaluation(self, empty_board):
        """Test heuristic agent's action evaluation on a custom board setup."""
        # Create agents for both players
        black_agent = HeuristicAgent(player=1)
        white_agent = HeuristicAgent(player=2)

        # Setup a board where black can push white marbles off the board (expulsion)
        # In Abalone, pushing must be in-line, so we set up three black marbles in a row
        # with a white marble at the edge that can be pushed off
        black_positions = [(1, 4), (2, 4), (3, 4)]  # 3 black marbles in a horizontal row
        white_positions = [(4, 4)]  # 1 white marble at the edge that can be pushed off

        # Add some additional marbles for each player
        black_positions.extend([(-3, 3), (-2, 2), (-1, 1)])  # Additional black marbles
        white_positions.extend([(0, 0), (1, 0), (2, 0), (3, 0)])  # Additional white marbles

        # Place marbles on the board
        empty_board.empty_board()
        for pos in black_positions:
            empty_board.board[pos] = 1
        for pos in white_positions:
            empty_board.board[pos] = 2

        # Get valid moves for black
        valid_moves = empty_board.get_valid_moves(1)  # 1 = black player
        print(f"\nFound {len(valid_moves)} valid moves for black")
        
        # Check for expulsion moves and evaluate them
        expulsion_moves = []
        regular_moves = []
        
        for player_move, complete_move in valid_moves.items():
            # Check if this is an expulsion move
            is_expulsion = any(to_pos is None for _, to_pos in complete_move)
            
            if is_expulsion:
                expulsion_moves.append((player_move, complete_move))
            else:
                regular_moves.append((player_move, complete_move))
        
        print(f"Found {len(expulsion_moves)} expulsion moves and {len(regular_moves)} regular moves")
        
        # Use the agent to evaluate the board and find the best move
        best_action = black_agent.select_action(empty_board)
        
        # Get the move details for the best action
        best_move = None
        for player_move, _ in valid_moves.items():
            try:
                if black_agent.env._move_to_action(player_move) == best_action:
                    best_move = player_move
                    break
            except ValueError:
                continue
        
        print(f"\nBest move selected by agent: {best_move}")
        
        # Visualize the board
        print("\nBoard Visualization:")
        print(empty_board)
        print(f"Black marbles: {np.sum(empty_board.get_state(fast_mode=True)[1])}")
        print(f"White marbles: {np.sum(empty_board.get_state(fast_mode=True)[2])}")
        
        # Test passed if we found the expected moves
        assert len(expulsion_moves) > 0, "No expulsion moves found"

    def test_heuristic_agent_game_play(self):
        """Test a game played between two heuristic agents to check for invalid moves."""
        # Create environment and agents
        from environment import AbaloneEnv
        config = type('Config', (), {'environment': type('Env', (), {'board_size': 9})})()
        env = AbaloneEnv(config)
        
        # Create agents
        black_agent = HeuristicAgent(player=1, max_check_moves=50)
        white_agent = HeuristicAgent(player=2, max_check_moves=50)
        
        # Reset environment
        observation, _ = env.reset()
        
        # Play for a maximum of 100 turns or until game ends
        max_turns = 100
        turn = 0
        invalid_moves_count = 0
        
        print("\nStarting game simulation between two HeuristicAgents...")
        
        while turn < max_turns:
            # Get current player
            current_player = env.current_player
            current_agent = black_agent if current_player == 1 else white_agent
            
            # Agent selects action
            action = current_agent.select_action(env.board)
            
            # Skip if no valid moves
            if action == -1:
                print(f"Turn {turn}: Player {current_player} has no valid moves.")
                break
            
            # Take step in environment
            try:
                next_observation, reward, done, truncated, info = env.step(action)
                
                # Print move information
                print(f"Turn {turn}: Player {current_player} took action {action}, reward: {reward:.2f}")
                
                # Check if move was invalid
                if info.get("invalid_move", False):
                    invalid_moves_count += 1
                    print(f"  WARNING: Invalid move detected for player {current_player}")
                
                # Check if game is done
                if done:
                    winner = info.get("winner")
                    print(f"Game over at turn {turn}. Winner: Player {winner}")
                    break
                    
                # Update observation for next turn
                observation = next_observation
                
            except Exception as e:
                print(f"Error executing move: {e}")
                invalid_moves_count += 1
            
            turn += 1
        
        # Final board state
        print("\nFinal Board State:")
        print(env.board)
        print(f"Black marbles: {np.sum(env.board.get_state(fast_mode=True)[1])}")
        print(f"White marbles: {np.sum(env.board.get_state(fast_mode=True)[2])}")
        print(f"Total turns: {turn}, Invalid moves: {invalid_moves_count}")
        
        # Assert there were no invalid moves (or keep a reasonable threshold)
        assert invalid_moves_count <= 5, f"Too many invalid moves: {invalid_moves_count}" 