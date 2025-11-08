import pytest
import numpy as np
import random
from environment.board import AbaloneBoard
from environment.abalone_env import AbaloneEnv
from agents.heuristic_agent import HeuristicAgent
from src.evaluation.heuristic_tournament import ParameterizedHeuristicAgent
from types import SimpleNamespace
import matplotlib.pyplot as plt
import sys

class TestHeuristicDebug:
    @pytest.fixture
    def empty_board(self):
        return AbaloneBoard()
    
    @pytest.fixture
    def env(self):
        config = SimpleNamespace()
        config.environment = SimpleNamespace()
        config.environment.board_size = 9
        return AbaloneEnv(config)
    
    def test_sanity_material_advantage(self, empty_board):
        """Test that material advantage is properly factored into evaluation."""
        black_agent = HeuristicAgent(player=1)
        white_agent = HeuristicAgent(player=2)
        
        board = empty_board
        board.empty_board()
        
        # Setup a board with black having more pieces
        for i in range(10):
            pos = AbaloneBoard.idx_to_hex(i)
            board.board[pos] = 1  # 10 black marbles
        
        for i in range(10, 16):
            pos = AbaloneBoard.idx_to_hex(i)
            board.board[pos] = 2  # 6 white marbles
        
        state = board.get_state(fast_mode=True)
        
        black_eval = black_agent._evaluate_position(state)
        white_eval = white_agent._evaluate_position(state)
        
        # Black should have a significantly positive evaluation
        assert black_eval > 50, f"Black's evaluation {black_eval} is not strongly positive despite material advantage"
        # White should have a significantly negative evaluation
        assert white_eval < -50, f"White's evaluation {white_eval} is not strongly negative despite material disadvantage"
        
        # Material should dominate other factors
        assert black_eval > 0 and white_eval < 0, "Material advantage not properly reflected in evaluation"
        
        # The evaluations should be roughly opposite
        assert abs(black_eval + white_eval) < 10, f"Evaluations not symmetric: Black {black_eval}, White {white_eval}"
    
    def test_preference_for_winning_moves(self, env):
        """Test that the agent prefers moves that lead to winning."""
        # Create an agent with higher material weight
        agent = ParameterizedHeuristicAgent(
            player=1,
            material_weight=100.0,  # Very high material weight
            position_weight=3.0,
            cohesion_weight=3.0,
            pushing_weight=10.0,    # Higher pushing weight
            center_bias=1.0,
            max_check_moves=1000    # Check all moves
        )
        
        # Set up a board where black can win by pushing a white marble off
        board = env.board
        board.empty_board()
        
        # Place some black marbles in position to push
        board.board[(2, 4)] = 1
        board.board[(3, 4)] = 1
        board.board[(4, 4)] = 1  # Black marble at edge
        
        # Place white marble at the edge where it can be pushed off
        board.board[(0, 4)] = 2
        board.board[(1, 4)] = 2  # This can be pushed off
        
        # Add some other pieces
        for i in range(10, 20):
            pos = AbaloneBoard.idx_to_hex(i)
            board.board[pos] = 1  # Black marbles
        
        for i in range(20, 30):
            pos = AbaloneBoard.idx_to_hex(i)
            board.board[pos] = 2  # White marbles
        
        # Set current player to black
        env.current_player = 1
        
        # Get the action from the agent
        action = agent.select_action(board)
        
        # Make the move
        state, reward, done, truncated, info = env.step(action)
        
        # The game should end with black winning
        assert done, "Game should end after making winning move"
        assert info.get('winner') == 1, "Black should win after pushing white marble off"
    
    def test_prefer_pushing_to_random_moves(self, env):
        """Test that the agent prefers pushing opponent marbles over random moves."""
        black_agent = ParameterizedHeuristicAgent(
            player=1,
            material_weight=25.0,
            position_weight=3.0,
            cohesion_weight=3.0,
            pushing_weight=10.0,  # High pushing weight
            center_bias=1.0,
            max_check_moves=1000   # Check all moves
        )
        
        # Setup a board with pushing opportunities
        board = env.board
        board.empty_board()
        
        # Place black marbles in pushing formation
        board.board[(0, 0)] = 1
        board.board[(1, 0)] = 1
        
        # Place white marble that can be pushed
        board.board[(2, 0)] = 2
        
        # Add some other pieces
        for i in range(5, 15):
            pos = AbaloneBoard.idx_to_hex(i)
            board.board[pos] = 1  # Black marbles
        
        for i in range(15, 25):
            pos = AbaloneBoard.idx_to_hex(i)
            board.board[pos] = 2  # White marbles
        
        # Set current player to black
        env.current_player = 1
        
        # Get valid moves
        valid_moves = board.get_valid_moves(1)
        
        # Find pushing moves
        pushing_moves = [move for move, details in valid_moves.items() 
                        if any(from_pos != to_pos and board.board.get(to_pos, 0) == 2 
                            for from_pos, to_pos in details if to_pos is not None)]
        
        # Get the action from the agent
        action = black_agent.select_action(board)
        
        # Check if the selected action corresponds to a pushing move
        selected_move = None
        for move, encoded in black_agent.env._valid_actions.items():
            if encoded == action:
                selected_move = move
                break
        
        assert selected_move in pushing_moves, "Agent should prefer pushing moves when pushing weight is high"
    
    def test_black_white_symmetry(self, env):
        """Test that the agent performs similarly regardless of color."""
        # Create two identical agents with different colors
        black_agent = ParameterizedHeuristicAgent(
            player=1,
            material_weight=30.0,
            position_weight=4.0,
            cohesion_weight=3.0,
            pushing_weight=5.0,
            center_bias=1.0,
            max_check_moves=50
        )
        
        white_agent = ParameterizedHeuristicAgent(
            player=2,
            material_weight=30.0,
            position_weight=4.0,
            cohesion_weight=3.0,
            pushing_weight=5.0,
            center_bias=1.0,
            max_check_moves=50
        )
        
        # Create symmetrical board positions
        board = env.board
        
        # Run multiple tests with randomized, but symmetric setups
        for test_num in range(5):
            board.empty_board()
            
            # Create a random but balanced board
            num_marbles = random.randint(8, 12)
            
            # Place black marbles in random positions
            black_positions = []
            for _ in range(num_marbles):
                while True:
                    x = random.randint(-4, 4)
                    y = random.randint(-4, 4)
                    if board.is_valid_position((x, y)) and board.board.get((x, y), 0) == 0:
                        board.board[(x, y)] = 1
                        black_positions.append((x, y))
                        break
            
            # Place white marbles in mirrored positions
            for x, y in black_positions:
                # Point symmetry through center
                mirrored_pos = (-x, -y)
                if board.is_valid_position(mirrored_pos):
                    board.board[mirrored_pos] = 2
            
            # Evaluate from both perspectives
            state = board.get_state(fast_mode=True)
            black_eval = black_agent._evaluate_position(state)
            white_eval = white_agent._evaluate_position(state)
            
            # Evaluations should be nearly equivalent
            assert abs(black_eval - white_eval) < 1e-6, \
                f"Asymmetric evaluation in symmetrical position: Black {black_eval}, White {white_eval}"
    
    def test_progress_in_game(self, env):
        """Test that the agent makes progress in the game and doesn't get stuck."""
        # Create agents with high pushing and material weights
        black_agent = ParameterizedHeuristicAgent(
            player=1,
            material_weight=50.0,
            position_weight=3.0,
            cohesion_weight=3.0,
            pushing_weight=10.0,
            center_bias=1.0,
            max_check_moves=50
        )
        
        white_agent = ParameterizedHeuristicAgent(
            player=2,
            material_weight=50.0,
            position_weight=3.0,
            cohesion_weight=3.0,
            pushing_weight=10.0,
            center_bias=1.0,
            max_check_moves=50
        )
        
        # Reset the environment to initial state
        env.reset()
        
        # Play a short game and track board states
        board_states = []
        repeated_states = 0
        max_steps = 100
        
        for step in range(max_steps):
            # Get current state
            board_state = env.board._board.copy()
            
            # Check if this state has been seen before
            for prev_state in board_states:
                if np.array_equal(board_state, prev_state):
                    repeated_states += 1
                    break
            
            board_states.append(board_state)
            
            # Choose action based on current player
            if env.current_player == 1:
                action = black_agent.select_action(env.board)
            else:
                action = white_agent.select_action(env.board)
            
            # Take step
            state, reward, done, truncated, info = env.step(action)
            
            if done:
                break
        
        # Check if game ended within max steps
        assert len(board_states) < max_steps, f"Game didn't end in {max_steps} steps"
        
        # Check if there weren't too many repeated states
        assert repeated_states < len(board_states) * 0.3, \
            f"Too many repeated states: {repeated_states}/{len(board_states)}"
    
    def test_moving_toward_center(self, env):
        """Test that the agent prefers moving toward the center with high center bias."""
        # Create an agent with high center bias
        agent = ParameterizedHeuristicAgent(
            player=1,
            material_weight=25.0,
            position_weight=20.0,    # High position weight
            cohesion_weight=3.0,
            pushing_weight=3.0,
            center_bias=2.0,         # High center bias
            max_check_moves=1000     # Check all moves
        )
        
        # Setup board with black marbles far from center
        board = env.board
        board.empty_board()
        
        # Place black marbles at edge
        board.board[(4, 0)] = 1
        board.board[(3, 1)] = 1
        board.board[(4, -1)] = 1
        
        # Place white marbles on opposite side
        board.board[(-4, 0)] = 2
        board.board[(-3, -1)] = 2
        board.board[(-4, 1)] = 2
        
        # Set current player to black
        env.current_player = 1
        
        # Get valid moves
        valid_moves = board.get_valid_moves(1)
        
        # Find moves toward center
        center_moves = []
        for move, details in valid_moves.items():
            # Check if this move generally moves toward center
            moves_toward_center = False
            for from_pos, to_pos in details:
                if to_pos is not None:
                    from_x, from_y = from_pos
                    to_x, to_y = to_pos
                    # Calculate distances to center
                    from_dist = max(abs(from_x), abs(from_y)) if from_x * from_y >= 0 else abs(from_x) + abs(from_y)
                    to_dist = max(abs(to_x), abs(to_y)) if to_x * to_y >= 0 else abs(to_x) + abs(to_y)
                    if to_dist < from_dist:
                        moves_toward_center = True
                        break
            if moves_toward_center:
                center_moves.append(move)
        
        # Get the action from the agent
        action = agent.select_action(board)
        
        # Check if the selected action corresponds to a center-approaching move
        selected_move = None
        for move, encoded in agent.env._valid_actions.items():
            if encoded == action:
                selected_move = move
                break
        
        assert selected_move in center_moves, "Agent with high center bias should prefer moves toward center"
    
    def test_cohesion_preference(self, env):
        """Test that agent with high cohesion weight prefers keeping marbles together."""
        # Create an agent with high cohesion weight
        agent = ParameterizedHeuristicAgent(
            player=1,
            material_weight=25.0,
            position_weight=3.0,
            cohesion_weight=20.0,    # High cohesion weight
            pushing_weight=3.0,
            center_bias=1.0,
            max_check_moves=1000     # Check all moves
        )
        
        # Setup board with some separated black marbles
        board = env.board
        board.empty_board()
        
        # Place clustered black marbles
        board.board[(0, 0)] = 1
        board.board[(1, 0)] = 1
        board.board[(0, 1)] = 1
        
        # Place isolated black marble
        board.board[(3, 3)] = 1
        
        # Place white marbles
        board.board[(-2, -2)] = 2
        board.board[(-3, -2)] = 2
        board.board[(-2, -3)] = 2
        
        # Set current player to black
        env.current_player = 1
        
        # Get valid moves
        valid_moves = board.get_valid_moves(1)
        
        # Find moves that increase cohesion (moving the isolated marble closer)
        cohesive_moves = []
        for move, details in valid_moves.items():
            # Check if this move involves the isolated marble
            involves_isolated = False
            for from_pos, to_pos in details:
                if from_pos == (3, 3) and to_pos is not None:
                    # Check if the move brings it closer to other black marbles
                    to_x, to_y = to_pos
                    dist_to_cluster = min(
                        abs(to_x - 0) + abs(to_y - 0),
                        abs(to_x - 1) + abs(to_y - 0),
                        abs(to_x - 0) + abs(to_y - 1)
                    )
                    dist_from_cluster = min(
                        abs(3 - 0) + abs(3 - 0),
                        abs(3 - 1) + abs(3 - 0),
                        abs(3 - 0) + abs(3 - 1)
                    )
                    if dist_to_cluster < dist_from_cluster:
                        involves_isolated = True
                        break
            if involves_isolated:
                cohesive_moves.append(move)
        
        # Get the action from the agent
        action = agent.select_action(board)
        
        # Check if the selected action corresponds to a cohesion-increasing move
        selected_move = None
        for move, encoded in agent.env._valid_actions.items():
            if encoded == action:
                selected_move = move
                break
        
        assert selected_move in cohesive_moves or not cohesive_moves, \
            "Agent with high cohesion weight should prefer moves that increase cohesion"

    def test_cohesion_calculation_symmetry(self, empty_board):
        """Test if cohesion is calculated symmetrically for black and white marbles."""
        # Create agents for both players
        black_agent = HeuristicAgent(player=1)
        white_agent = HeuristicAgent(player=2)
        
        # Create a board with symmetric positions
        board = empty_board
        board.empty_board()
        
        # Setup with identical formation but mirrored
        # Black formation
        black_positions = [(0, 0), (1, 0), (0, 1), (1, 1)]
        for pos in black_positions:
            board.board[pos] = 1  # Black marbles
        
        # White formation (mirrored)
        white_positions = [(-x, -y) for x, y in black_positions]
        for pos in white_positions:
            board.board[pos] = 2  # White marbles
        
        # Get positions
        black_indices = [black_agent._coord_to_index(pos) for pos in black_positions]
        white_indices = [white_agent._coord_to_index(pos) for pos in white_positions]
        
        # Calculate cohesion for both
        black_cohesion = black_agent._calculate_cohesion_fast(black_indices)
        white_cohesion = white_agent._calculate_cohesion_fast(white_indices)
        
        print(f"\nBlack positions: {black_positions}", file=sys.stderr)
        print(f"White positions: {white_positions}", file=sys.stderr)
        print(f"Black cohesion: {black_cohesion}, White cohesion: {white_cohesion}", file=sys.stderr)
        
        # Cohesion should be identical
        assert abs(black_cohesion - white_cohesion) < 1e-6, \
            f"Cohesion calculation is asymmetric: Black {black_cohesion}, White {white_cohesion}"
        
        # Test with a different formation
        board.empty_board()
        
        # Line formation for black
        black_positions = [(0, 0), (1, 0), (2, 0)]
        for pos in black_positions:
            board.board[pos] = 1
        
        # Line formation for white (mirrored)
        white_positions = [(-x, -y) for x, y in black_positions]
        for pos in white_positions:
            board.board[pos] = 2
        
        # Get positions
        black_indices = [black_agent._coord_to_index(pos) for pos in black_positions]
        white_indices = [white_agent._coord_to_index(pos) for pos in white_positions]
        
        # Calculate cohesion for both
        black_cohesion = black_agent._calculate_cohesion_fast(black_indices)
        white_cohesion = white_agent._calculate_cohesion_fast(white_indices)
        
        print(f"\nBlack line positions: {black_positions}", file=sys.stderr)
        print(f"White line positions: {white_positions}", file=sys.stderr)
        print(f"Black line cohesion: {black_cohesion}, White line cohesion: {white_cohesion}", file=sys.stderr)
        
        # Cohesion should be identical
        assert abs(black_cohesion - white_cohesion) < 1e-6, \
            f"Line cohesion calculation is asymmetric: Black {black_cohesion}, White {white_cohesion}"
    
    def test_detailed_position_weights_symmetry(self, empty_board):
        """Test that position weights are truly symmetric across the board."""
        black_agent = HeuristicAgent(player=1)
        
        # Visualize the position weights
        weights = black_agent.position_weights
        
        # Create a 2D matrix to hold the weights for easier visualization
        weight_matrix = np.zeros((9, 9)) - 1  # -1 marks invalid positions
        
        for i in range(61):
            x, y = black_agent._index_to_coord(i)
            # Convert to matrix coordinates (0-8, 0-8)
            matrix_x = x + 4
            matrix_y = 4 - y  # y axis is inverted
            if 0 <= matrix_x < 9 and 0 <= matrix_y < 9:
                weight_matrix[matrix_y, matrix_x] = weights[i]
        
        print("\nPosition Weights Distribution:", file=sys.stderr)
        for row in weight_matrix:
            row_str = " ".join([f"{w:.2f}" if w >= 0 else "    " for w in row])
            print(row_str, file=sys.stderr)
        
        # Test specific symmetric positions
        symmetric_pairs = [
            ((0, 0), (0, 0)),  # Center
            ((1, 0), (-1, 0)),  # Horizontal pair
            ((0, 1), (0, -1)),  # Vertical pair
            ((2, 0), (-2, 0)),  # Further out horizontal
            ((1, 1), (-1, -1)),  # Diagonal pair
            ((3, 0), (-3, 0)),  # Even further horizontal
            ((2, 2), (-2, -2)),  # Further diagonal
            ((4, 0), (-4, 0)),  # Edge horizontal
            ((0, 4), (0, -4)),  # Edge vertical
        ]
        
        for pos1, pos2 in symmetric_pairs:
            if not (black_agent.env.board.is_valid_position(pos1) and 
                  black_agent.env.board.is_valid_position(pos2)):
                continue
                
            idx1 = black_agent._coord_to_index(pos1)
            idx2 = black_agent._coord_to_index(pos2)
            
            weight1 = weights[idx1]
            weight2 = weights[idx2]
            
            print(f"Position {pos1} weight: {weight1:.3f}, Position {pos2} weight: {weight2:.3f}", file=sys.stderr)
            assert abs(weight1 - weight2) < 1e-10, f"Weights not symmetric for {pos1} and {pos2}"
    
    def test_board_state_evaluation_for_black_and_white(self, env):
        """Test that the agent evaluates identical states similarly whether playing as Black or White."""
        # Create agents with same parameters but different colors
        black_agent = ParameterizedHeuristicAgent(
            player=1,
            material_weight=25.0,
            position_weight=3.0,
            cohesion_weight=3.0,
            pushing_weight=5.0,
            center_bias=1.0,
            max_check_moves=200
        )
        
        white_agent = ParameterizedHeuristicAgent(
            player=2,
            material_weight=25.0,
            position_weight=3.0,
            cohesion_weight=3.0,
            pushing_weight=5.0,
            center_bias=1.0,
            max_check_moves=200
        )
        
        # Set up the board with a standard starting position
        board = env.board
        env.reset()  # Reset to starting position
        
        # Check evaluation from both perspectives
        black_eval = black_agent._evaluate_position(board.get_state(fast_mode=True))
        white_eval = white_agent._evaluate_position(board.get_state(fast_mode=True))
        
        print(f"\nStarting position evaluation - Black: {black_eval:.2f}, White: {white_eval:.2f}", file=sys.stderr)
        
        # Evaluations should be comparable with a slight initial advantage (if any)
        assert abs(black_eval) < 10 and abs(white_eval) < 10, \
            f"Starting position should be relatively balanced: Black {black_eval}, White {white_eval}"
            
        # Now test move selection
        # Set current player to black and get action
        env.current_player = 1
        black_action = black_agent.select_action(board)
        black_moves = len(board.get_valid_moves(1))
        
        # Apply the move
        state, reward, done, truncated, info = env.step(black_action)
        
        if not done:
            # Now set to white and get action
            assert env.current_player == 2, "Player should have switched to White"
            white_action = white_agent.select_action(board)
            white_moves = len(board.get_valid_moves(2))
            
            # Both should have a reasonable number of valid moves
            print(f"Valid moves - Black: {black_moves}, White: {white_moves}", file=sys.stderr)
            assert black_moves > 0 and white_moves > 0, "Both players should have valid moves"
    
    def test_color_specific_performance_difference(self, env):
        """Test for differences in agent performance based on color in standard situations."""
        # Test how both agent colors perform in pushing situations
        
        # Create agents with identical parameters
        black_agent = ParameterizedHeuristicAgent(player=1, max_check_moves=1000)
        white_agent = ParameterizedHeuristicAgent(player=2, max_check_moves=1000)
        
        # Count successful push moves for each color
        black_pushes_found = 0
        white_pushes_found = 0
        
        num_tests = 20  # Increased from 10 to 20 for better statistical significance
        
        for i in range(num_tests):
            # Start with an empty board
            board = env.board
            board.empty_board()
            
            # Create symmetric pushing opportunities for both colors
            # Black pushing opportunity
            board.board[(0, 0)] = 1  # Black
            board.board[(1, 0)] = 1  # Black
            board.board[(2, 0)] = 2  # White to be pushed
            
            # White pushing opportunity
            board.board[(0, -2)] = 2  # White
            board.board[(-1, -2)] = 2  # White
            board.board[(-2, -2)] = 1  # Black to be pushed
            
            # Add some random additional pieces to vary the board
            for _ in range(5):
                while True:
                    x = random.randint(-4, 4)
                    y = random.randint(-4, 4)
                    pos = (x, y)
                    if board.is_valid_position(pos) and pos not in [(0, 0), (1, 0), (2, 0), (0, -2), (-1, -2), (-2, -2)]:
                        # Check if position is empty (0)
                        if (pos in board.board and board.board[pos] == 0) or pos not in board.board:
                            board.board[pos] = 1  # Additional black pieces
                            break
                        
            for _ in range(5):
                while True:
                    x = random.randint(-4, 4)
                    y = random.randint(-4, 4)
                    pos = (x, y)
                    if board.is_valid_position(pos) and pos not in [(0, 0), (1, 0), (2, 0), (0, -2), (-1, -2), (-2, -2)]:
                        # Check if position is empty (0)
                        if (pos in board.board and board.board[pos] == 0) or pos not in board.board:
                            board.board[pos] = 2  # Additional white pieces
                            break
            
            # Test black's selection
            env.current_player = 1
            black_action = black_agent.select_action(board)
            
            # Determine if black selected a pushing move
            black_pushing_moves = []
            valid_moves = board.get_valid_moves(1)
            for move, details in valid_moves.items():
                for from_pos, to_pos in details:
                    if to_pos is not None and from_pos in [(0, 0), (1, 0)] and to_pos == (2, 0):
                        black_pushing_moves.append(move)
                        break
            
            # Convert encoded action back to move using the agent's environment
            black_move = None
            for move in valid_moves.keys():
                try:
                    encoded = black_agent.env._move_to_action(move)
                    if encoded == black_action:
                        black_move = move
                        break
                except ValueError:
                    continue
            
            if black_move in black_pushing_moves:
                black_pushes_found += 1
            
            # Test white's selection
            env.current_player = 2
            white_action = white_agent.select_action(board)
            
            # Determine if white selected a pushing move
            white_pushing_moves = []
            valid_moves = board.get_valid_moves(2)
            for move, details in valid_moves.items():
                for from_pos, to_pos in details:
                    if to_pos is not None and from_pos in [(0, -2), (-1, -2)] and to_pos == (-2, -2):
                        white_pushing_moves.append(move)
                        break
            
            # Convert encoded action back to move using the agent's environment
            white_move = None
            for move in valid_moves.keys():
                try:
                    encoded = white_agent.env._move_to_action(move)
                    if encoded == white_action:
                        white_move = move
                        break
                except ValueError:
                    continue
            
            if white_move in white_pushing_moves:
                white_pushes_found += 1
        
        print(f"\nPush move detection - Black: {black_pushes_found}/{num_tests}, White: {white_pushes_found}/{num_tests}", file=sys.stderr)
        
        # Both should be comparable
        assert abs(black_pushes_found - white_pushes_found) <= 2, \
            f"Significant difference in push detection: Black {black_pushes_found}, White {white_pushes_found}"
    
    def test_distance_calculation_bug(self, env):
        """Test for potential bugs in the distance calculation for position weights."""
        # Create an agent
        agent = HeuristicAgent(player=1)
        
        # Test distance calculation for a variety of positions
        test_positions = [
            (0, 0),   # Center
            (1, 0),   # E
            (-1, 0),  # W
            (0, 1),   # NW
            (0, -1),  # SE
            (1, 1),   # NE
            (-1, -1), # SW
            (2, 0),   # Further E
            (-2, 0),  # Further W
            (0, 2),   # Further NW
            (0, -2),  # Further SE
            (2, 2),   # Further NE
            (-2, -2), # Further SW
            (3, 0),   # Even further E
            (4, 0),   # Edge E
            (0, 4),   # Edge NW
            (4, -4)   # Corner
        ]
        
        for x, y in test_positions:
            if not agent.env.board.is_valid_position((x, y)):
                continue
                
            idx = agent._coord_to_index((x, y))
            
            # Calculate distance in different ways
            dist_max = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)  # Current implementation
            dist_alt = max(abs(x), abs(y))  # Alternative: always use max
            dist_sum = abs(x) + abs(y)      # Alternative: always use sum
            dist_eucl = (x**2 + y**2)**0.5  # Alternative: Euclidean distance
            
            print(f"Position ({x}, {y}) - Index {idx}", file=sys.stderr)
            print(f"  Current dist: {dist_max}, Weight: {agent.position_weights[idx]:.3f}", file=sys.stderr)
            print(f"  Alt max dist: {dist_alt}", file=sys.stderr)
            print(f"  Alt sum dist: {dist_sum}", file=sys.stderr)
            print(f"  Alt eucl dist: {dist_eucl:.3f}", file=sys.stderr)
            
            # Check if weight is consistent with distance calculation
            expected_weight = 1.0 - (dist_max / 4.0)
            assert abs(agent.position_weights[idx] - expected_weight) < 1e-10, \
                f"Position weight inconsistent with distance calculation at ({x}, {y})"
    
    def test_evaluation_breakdown(self, env):
        """Test the breakdown of evaluation components to identify issues."""
        # Create agents with identical parameters
        black_agent = ParameterizedHeuristicAgent(
            player=1,
            material_weight=25.0,
            position_weight=3.0,
            cohesion_weight=3.0,
            pushing_weight=5.0,
            center_bias=1.0,
            max_check_moves=200
        )
        
        # Set up the board with a standard starting position
        board = env.board
        env.reset()  # Reset to starting position
        state = board.get_state(fast_mode=True)
        
        # Count pieces
        black_marble_count = np.sum(state[1])
        white_marble_count = np.sum(state[2])
        print(f"\nMarble counts - Black: {black_marble_count}, White: {white_marble_count}", file=sys.stderr)
        
        # Breakdown the evaluation for black
        # 1. Material advantage
        material_score = black_agent.material_weight * (black_marble_count - white_marble_count)
        
        # Get positions of marbles
        black_positions = np.where(state[1] == 1)[0].tolist()
        white_positions = np.where(state[2] == 1)[0].tolist()
        
        # 2. Position control
        black_position_score = sum(black_agent.position_weights[pos] for pos in black_positions)
        white_position_score = sum(black_agent.position_weights[pos] for pos in white_positions)
        position_score = black_agent.position_weight * (black_position_score - white_position_score)
        
        # 3. Group cohesion
        raw_cohesion = black_agent._calculate_cohesion_fast(black_positions)
        cohesion_score = black_agent.cohesion_weight * raw_cohesion
        print(f"Black cohesion calculation - Raw value: {raw_cohesion}, Weighted score: {cohesion_score}", file=sys.stderr)
        
        # 4. Pushing potential
        raw_pushing = black_agent._calculate_pushing_potential_fast(state, black_positions, white_positions)
        pushing_score = black_agent.pushing_weight * raw_pushing
        print(f"Black pushing calculation - Raw value: {raw_pushing}, Weighted score: {pushing_score}", file=sys.stderr)
        
        # Total score
        total_score = material_score + position_score + cohesion_score + pushing_score
        
        # Print the breakdown
        print("\nBlack evaluation breakdown:", file=sys.stderr)
        print(f"  Material advantage: {material_score:.2f} (Black: {black_marble_count}, White: {white_marble_count})", file=sys.stderr)
        print(f"  Position control: {position_score:.2f} (Black: {black_position_score:.2f}, White: {white_position_score:.2f})", file=sys.stderr)
        print(f"  Group cohesion: {cohesion_score:.2f}", file=sys.stderr)
        print(f"  Pushing potential: {pushing_score:.2f}", file=sys.stderr)
        print(f"  Total score: {total_score:.2f}", file=sys.stderr)
        
        # Actual evaluation from agent
        black_eval = black_agent._evaluate_position(state)
        print(f"  Agent evaluation: {black_eval:.2f}", file=sys.stderr)
        
        # The total score should match the agent's evaluation
        assert abs(total_score - black_eval) < 1e-6, \
            f"Calculated score {total_score:.2f} doesn't match agent's evaluation {black_eval:.2f}"
        
        # Now do the same for white agent
        white_agent = ParameterizedHeuristicAgent(
            player=2,
            material_weight=25.0,
            position_weight=3.0,
            cohesion_weight=3.0,
            pushing_weight=5.0,
            center_bias=1.0,
            max_check_moves=200
        )
        
        # Breakdown for white
        # 1. Material advantage
        material_score_white = white_agent.material_weight * (white_marble_count - black_marble_count)
        
        # 2. Position control
        white_pos_score = sum(white_agent.position_weights[pos] for pos in white_positions)
        black_pos_score = sum(white_agent.position_weights[pos] for pos in black_positions)
        position_score_white = white_agent.position_weight * (white_pos_score - black_pos_score)
        
        # 3. Group cohesion
        raw_cohesion_white = white_agent._calculate_cohesion_fast(white_positions)
        cohesion_score_white = white_agent.cohesion_weight * raw_cohesion_white
        print(f"White cohesion calculation - Raw value: {raw_cohesion_white}, Weighted score: {cohesion_score_white}", file=sys.stderr)
        
        # 4. Pushing potential
        raw_pushing_white = white_agent._calculate_pushing_potential_fast(state, white_positions, black_positions)
        pushing_score_white = white_agent.pushing_weight * raw_pushing_white
        print(f"White pushing calculation - Raw value: {raw_pushing_white}, Weighted score: {pushing_score_white}", file=sys.stderr)
        
        # Total score for white
        total_score_white = material_score_white + position_score_white + cohesion_score_white + pushing_score_white
        
        # Print the breakdown
        print("\nWhite evaluation breakdown:", file=sys.stderr)
        print(f"  Material advantage: {material_score_white:.2f} (White: {white_marble_count}, Black: {black_marble_count})", file=sys.stderr)
        print(f"  Position control: {position_score_white:.2f} (White: {white_pos_score:.2f}, Black: {black_pos_score:.2f})", file=sys.stderr)
        print(f"  Group cohesion: {cohesion_score_white:.2f}", file=sys.stderr)
        print(f"  Pushing potential: {pushing_score_white:.2f}", file=sys.stderr)
        print(f"  Total score: {total_score_white:.2f}", file=sys.stderr)
        
        # Actual evaluation from white agent
        white_eval = white_agent._evaluate_position(state)
        print(f"  Agent evaluation: {white_eval:.2f}", file=sys.stderr)
        
        # The total score should match the agent's evaluation
        assert abs(total_score_white - white_eval) < 1e-6, \
            f"Calculated score {total_score_white:.2f} doesn't match agent's evaluation {white_eval:.2f}"

    def test_proposed_cohesion_fix(self, env):
        """Test a proposed fix for the overly high cohesion values."""
        # Create agents for both players
        black_agent = HeuristicAgent(player=1)
        white_agent = HeuristicAgent(player=2)
        
        # Set up the board with a standard starting position
        board = env.board
        env.reset()  # Reset to starting position
        state = board.get_state(fast_mode=True)
        
        # Get positions of marbles
        black_positions = np.where(state[1] == 1)[0].tolist()
        white_positions = np.where(state[2] == 1)[0].tolist()
        
        # Calculate current cohesion
        black_cohesion = black_agent._calculate_cohesion_fast(black_positions)
        white_cohesion = white_agent._calculate_cohesion_fast(white_positions)
        
        print(f"\nCurrent cohesion calculation:", file=sys.stderr)
        print(f"  Black: {black_cohesion}, White: {white_cohesion}", file=sys.stderr)
        print(f"  Number of black marbles: {len(black_positions)}", file=sys.stderr)
        print(f"  Number of white marbles: {len(white_positions)}", file=sys.stderr)
        
        # Proposed fix: normalize by number of marbles
        def normalized_cohesion(positions):
            if not positions:
                return 0.0
                
            # Convert positions to set for O(1) lookup
            pos_set = set(positions)
            cohesion = 0.0
            
            # Only check immediate neighbors
            for pos in positions:
                x, y = black_agent._index_to_coord(pos)
                # Check the six adjacent positions
                for dx, dy in [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1)]:
                    new_x, new_y = x + dx, y + dy
                    # Check validity before conversion to index
                    if black_agent.env.board.is_valid_position((new_x, new_y)):
                        neighbor_pos = black_agent._coord_to_index((new_x, new_y))
                        if neighbor_pos in pos_set:
                            cohesion += 1.0
            
            # Use standard division to prevent 1-marble positions from having 0 cohesion
            normalized = (cohesion / 2.0) / max(1, len(positions) - 1)
            return normalized
        
        # Calculate normalized cohesion
        black_normalized = normalized_cohesion(black_positions)
        white_normalized = normalized_cohesion(white_positions)
        
        print(f"\nProposed normalized cohesion:", file=sys.stderr)
        print(f"  Black: {black_normalized}, White: {white_normalized}", file=sys.stderr)
        
        # Check that normalized values are much smaller and in a reasonable range
        assert black_normalized < 3.0, f"Normalized black cohesion still too high: {black_normalized}"
        assert white_normalized < 3.0, f"Normalized white cohesion still too high: {white_normalized}"
        
        # Test with different configurations
        # Test case 1: Line of 3 marbles
        line_positions = [black_agent._coord_to_index((0, 0)), 
                          black_agent._coord_to_index((1, 0)), 
                          black_agent._coord_to_index((2, 0))]
        line_cohesion = black_agent._calculate_cohesion_fast(line_positions)
        line_normalized = normalized_cohesion(line_positions)
        
        print(f"\nLine of 3 marbles:", file=sys.stderr)
        print(f"  Original cohesion: {line_cohesion}", file=sys.stderr)
        print(f"  Normalized cohesion: {line_normalized}", file=sys.stderr)
        
        # Test case 2: Diamond of 4 marbles
        diamond_positions = [black_agent._coord_to_index((0, 0)), 
                            black_agent._coord_to_index((1, 0)), 
                            black_agent._coord_to_index((0, 1)), 
                            black_agent._coord_to_index((1, 1))]
        diamond_cohesion = black_agent._calculate_cohesion_fast(diamond_positions)
        diamond_normalized = normalized_cohesion(diamond_positions)
        
        print(f"\nDiamond of 4 marbles:", file=sys.stderr)
        print(f"  Original cohesion: {diamond_cohesion}", file=sys.stderr)
        print(f"  Normalized cohesion: {diamond_normalized}", file=sys.stderr)
        
        # Test case 3: Single marble
        single_position = [black_agent._coord_to_index((0, 0))]
        single_cohesion = black_agent._calculate_cohesion_fast(single_position)
        single_normalized = normalized_cohesion(single_position)
        
        print(f"\nSingle marble:", file=sys.stderr)
        print(f"  Original cohesion: {single_cohesion}", file=sys.stderr)
        print(f"  Normalized cohesion: {single_normalized}", file=sys.stderr)
        
        # Show the recalculated total evaluation using normalized cohesion
        black_marbles = np.sum(state[1])
        white_marbles = np.sum(state[2])
        
        # Use values from the _evaluate_position method directly
        material_score = 25.0 * (black_marbles - white_marbles)
        
        black_position_score = sum(black_agent.position_weights[pos] for pos in black_positions)
        white_position_score = sum(black_agent.position_weights[pos] for pos in white_positions)
        position_score = 3.0 * (black_position_score - white_position_score)
        
        # Use normalized cohesion
        cohesion_score = 3.0 * black_normalized
        
        # Pushing potential remains the same
        pushing_score = 3.0 * black_agent._calculate_pushing_potential_fast(state, black_positions, white_positions)
        
        total_score = material_score + position_score + cohesion_score + pushing_score
        
        print(f"\nRecalculated evaluation with normalized cohesion:", file=sys.stderr)
        print(f"  Material advantage: {material_score:.2f}", file=sys.stderr)
        print(f"  Position control: {position_score:.2f}", file=sys.stderr)
        print(f"  Group cohesion (normalized): {cohesion_score:.2f}", file=sys.stderr)
        print(f"  Pushing potential: {pushing_score:.2f}", file=sys.stderr)
        print(f"  Total score: {total_score:.2f}", file=sys.stderr)
        
        # This should be much more balanced
        assert abs(total_score) < 10, f"Evaluation with normalized cohesion is still unbalanced: {total_score:.2f}" 