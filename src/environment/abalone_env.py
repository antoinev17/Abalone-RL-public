import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .board import AbaloneBoard

class AbaloneEnv(gym.Env):
    """Abalone game environment following gym interface."""
    
    def __init__(self, config):
        super().__init__()
        self.board = AbaloneBoard(config.environment.board_size)
        
        # Calculate total possible moves based on board size
        # This needs to be calculated based on your move encoding scheme
        total_moves = self._calculate_total_moves(config.environment.board_size)
        self.action_space = spaces.Discrete(total_moves)
        
        # Update observation space for channel-based representation
        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(9, 61),  # 3 channels, 61 valid positions
            dtype=np.int8
        )
        
        self.current_player = 1  # 1 for black, 2 for white
        
        # Track push information for reward calculation
        # Records what the active player does to opponent marbles
        self.active_push_info = {
            'eliminated': 0,
            'pushed': 0,
            'edge_progress': 0
        }
    
    def _calculate_total_moves(self, board_size):
        """Calculate total possible moves based on board size.

        Action encoding: [cell_idx, group_dir_idx, group_size_idx, move_dir]
        - cell_idx: 0-60 (61 positions)
        - group_dir_idx: 0-2 (3 group directions)
        - group_size_idx: 0-2 (1, 2, or 3 marbles)
        - move_dir: 0-5 (6 movement directions)

        Total: 61 × 3 × 3 × 6 = 3,294 actions
        """
        return 61 * 3 * 3 * 6
    
    def reset(self, seed=None, fast_mode=True):
        super().reset(seed=seed)
        self.board.initialize_board()
        self.current_player = 1
        
        # Reset push tracking info
        self.active_push_info = {
            'eliminated': 0,
            'pushed': 0,
            'edge_progress': 0
        }
        
        return self._get_observation(fast_mode=True), {}
    
    def step(self, action, fast_mode=True):
        """Execute one time step within the environment.

        Args:
            action: The action to take (encoded as single integer)
            fast_mode: If True, use fast state computation. Default True for performance.
        """
        # Decode action: action = cell_idx * (3*3*6) + group_dir_idx * (3*6) + group_size_idx * 6 + move_dir
        move_dir = action % 6
        action = action // 6
        group_size_idx = action % 3
        action = action // 3
        group_dir_idx = action % 3
        action = action // 3
        cell_idx = action

        # Validate action bounds
        if cell_idx >= 61 or cell_idx < 0:
            return self._get_observation(fast_mode=fast_mode), -10, True, False, {"invalid_move": True}

        # Initialize tracking for current player's action effects
        opponent = 3 - self.current_player
        opponent_count_before = np.sum(self.board._board == opponent)

        # Check if move is valid using the board's get_valid_moves
        valid_moves = self.board.get_valid_moves(self.current_player)
        if not valid_moves[cell_idx, group_dir_idx, group_size_idx, move_dir]:
            return self._get_observation(fast_mode=fast_mode), -10, True, False, {"invalid_move": True}

        # Make the move (without validation since we just checked)
        success = self.board.make_move(cell_idx, group_dir_idx, group_size_idx, move_dir, validate=False)

        if not success:
            return self._get_observation(fast_mode=fast_mode), -10, True, False, {"invalid_move": True}

        # Track push information
        opponent_count_after = np.sum(self.board._board == opponent)
        eliminated = opponent_count_before - opponent_count_after

        self.active_push_info = {
            'eliminated': eliminated,
            'pushed': 0,  # Could track this more precisely if needed
            'edge_progress': 0  # Could track this more precisely if needed
        }

        # Check for win condition and get winner
        done, winner = self._check_win()
        reward = self._calculate_reward(done)

        # Create info dictionary with winner if game is done
        info = {"winner": winner} if done else {}
        info["push_info"] = self.active_push_info.copy()

        # Switch players (1 -> 2, 2 -> 1)
        self.current_player = 3 - self.current_player

        return self._get_observation(fast_mode=True), reward, done, False, info
    
    def _get_observation(self, fast_mode=False):
        """Convert board state to observation.
        
        Args:
            fast_mode: If True, use fast state computation. Default False for backward compatibility.
        """
        return self.board.get_state(fast_mode=fast_mode)
    
    def decode_action(self, action):
        """Decode action into its components.

        New encoding: action = cell_idx * 54 + group_dir_idx * 18 + group_size_idx * 6 + move_dir

        Returns:
            tuple: (cell_idx, group_dir_idx, group_size_idx, move_dir)
        """
        move_dir = action % 6
        action = action // 6
        group_size_idx = action % 3
        action = action // 3
        group_dir_idx = action % 3
        action = action // 3
        cell_idx = action
        return cell_idx, group_dir_idx, group_size_idx, move_dir

    def encode_action(self, cell_idx, group_dir_idx, group_size_idx, move_dir):
        """Encode action components into a single integer.

        New encoding: action = cell_idx * 54 + group_dir_idx * 18 + group_size_idx * 6 + move_dir
        """
        return cell_idx * 54 + group_dir_idx * 18 + group_size_idx * 6 + move_dir
    
    def _check_win(self):
        """Check if the game is over and determine winner.
        
        Returns:
            Tuple[bool, Optional[int]]: (is_game_over, winner)
            winner is None if game is not over, 1 for black, 2 for white
        """
        # Count marbles for each player
        black_count = np.sum(self.board.get_state(fast_mode=True)[1])
        white_count = np.sum(self.board.get_state(fast_mode=True)[2])
        
        # Game ends if either player loses 6 marbles
        if black_count <= 8:
            return True, 2  # White wins
        elif white_count <= 8:
            return True, 1  # Black wins
            
        # Check if either player has no valid moves
        black_moves = self.board.get_valid_moves(1)
        white_moves = self.board.get_valid_moves(2)

        # Only end the game if both players have no valid moves
        has_black_moves = np.any(black_moves)
        has_white_moves = np.any(white_moves)

        if not has_black_moves and not has_white_moves:
            # If both players have no moves, winner is player with more marbles
            if black_count > white_count:
                return True, 1
            elif white_count > black_count:
                return True, 2
            else:
                return True, None  # True draw

        # Continue game if at least one player has valid moves
        return False, None
    
    def _calculate_reward(self, done):
        """Calculate the reward for the current state."""
        # Terminal rewards
        if done:
            if self._check_win()[1] == self.current_player:  # Won
                return 100.0
            elif self._check_win()[1] == 3 - self.current_player:  # Lost
                return -100.0
            else:  # Draw or invalid move
                return -10.0
        
        # Base reward - slight negative to encourage finishing games
        reward = -0.05
        
        # Get states before and after the move
        state = self.board.get_state(fast_mode=True)
        player_marbles = state[self.current_player]
        opponent_marbles = state[3 - self.current_player]
        
        # Define position weights (pre-compute these constants)
        position_weights = {
            (0, 0): 3.0,    # Center
            (1, 0): 2.0, (0, 1): 2.0, (-1, 1): 2.0,  # Inner ring
            (-1, 0): 2.0, (0, -1): 2.0, (1, -1): 2.0,
            (2, 0): 1.0, (1, 1): 1.0, (0, 2): 1.0,   # Middle ring
            (-1, 2): 1.0, (-2, 2): 1.0, (-2, 1): 1.0,
            (-2, 0): 1.0, (-1, -1): 1.0, (0, -2): 1.0,
            (1, -2): 1.0, (2, -2): 1.0, (2, -1): 1.0
        }
        
        # Calculate positional score
        positional_score = 0
        opponent_positional_score = 0
        
        for pos, weight in position_weights.items():
            idx = self.board._coord_to_index(pos)
            if player_marbles[idx] == 1:
                positional_score += weight
            if opponent_marbles[idx] == 1:
                opponent_positional_score += weight
        
        # Calculate relative positional advantage
        position_advantage = positional_score - opponent_positional_score
        
        # Add scaled positional reward
        reward += 0.2 * position_advantage
        
        # Existing push rewards (with adjusted weights)
        if hasattr(self, 'active_push_info') and self.active_push_info is not None:
            # Eliminated an opponent marble (still high reward)
            if self.active_push_info.get('eliminated', 0) > 0:
                reward += 10.0 * self.active_push_info['eliminated']
            
            # Pushing opponents (adjusted based on position)
            if self.active_push_info.get('pushed', 0) > 0:
                # Only reward pushes that move marbles toward the edge
                if self.active_push_info.get('edge_progress', 0) > 0:
                    reward += 2.0 * self.active_push_info['edge_progress']
        
        return reward
    

    def flip_action_for_player_2(self, action_idx):
        """
        Convert an action from player 2's perspective to actual board position.
        Uses central symmetry: flips the cell index and reverses the move direction.

        Args:
            action_idx: Action index from player 2's perspective

        Returns:
            Flipped action index for actual board execution, or -1 if invalid
        """
        try:
            # Decode the action
            cell_idx, group_dir_idx, group_size_idx, move_dir = self.decode_action(action_idx)

            # Flip the cell position through central symmetry
            hex_pos = self.board._index_to_coord(cell_idx)
            flipped_hex = (-hex_pos[0], -hex_pos[1])
            flipped_cell_idx = self.board._coord_to_index(flipped_hex)

            # Flip the move direction (opposite direction)
            # Directions: 0=right, 1=top-right, 2=top-left, 3=left, 4=bottom-left, 5=bottom-right
            flipped_move_dir = (move_dir + 3) % 6

            # Group direction also needs to be flipped
            # Group directions map: 0->0, 1->2, 2->1 (the three unique axes)
            # But with central symmetry, the same axis remains the same
            # Actually, let me think: group_dir 0 is right (dir 0), flipped is left (dir 3)
            # So group_dir should stay the same because it's a relative direction within the group

            # Encode the flipped action
            return self.encode_action(flipped_cell_idx, group_dir_idx, group_size_idx, flipped_move_dir)
        except (KeyError, IndexError):
            return -1
