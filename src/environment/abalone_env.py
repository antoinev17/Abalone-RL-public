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
        """Calculate total possible moves based on board size."""
        directions = 6  # hexagonal board has 6 directions
        max_group_size = 3  # can move up to 3 marbles
        possible_positions = 61  # Fixed number for standard board
        move_types = 3  # inline and 2 possible broadside orientations
        return directions * max_group_size * possible_positions * move_types
    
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
            action: The action to take
            fast_mode: If True, use fast state computation. Default True for performance.
        """
        # Convert action index to actual move
        move = self._action_to_move(action)
        
        # Initialize tracking for current player's action effects
        self.active_push_info = {
            'eliminated': 0,
            'pushed': 0,
            'edge_progress': 0
        }
        
        # Add validation checks
        if not move:
            print(f"Invalid move format from action {action}")
            return self._get_observation(fast_mode=fast_mode), -10, True, False, {"invalid_move": True}
            
        # Check if the move starts with the current player's marble
        start_pos = move[0][0]
        if self.board.board[start_pos] != self.current_player:
            print(f"Invalid move: Starting position {start_pos} does not contain current player's marble")
            return self._get_observation(fast_mode=fast_mode), -10, True, False, {"invalid_move": True}
        
        # Get valid moves dictionary
        valid_moves = self.board.get_valid_moves(self.current_player)
        
        # Convert move list to tuple for dictionary lookup
        move_tuple = tuple(move)
        if move_tuple not in valid_moves:
            return self._get_observation(fast_mode=fast_mode), -10, True, False, {"invalid_move": True}
        
        # Get the complete move (including opponent marbles)
        complete_move = valid_moves[move_tuple]
        
        # Analyze the move for push information (what current player does to opponent)
        opponent = 3 - self.current_player  # 1->2, 2->1
        
        for from_pos, to_pos in complete_move:
            # Check if this is an opponent marble
            if self.board.board[from_pos] == opponent:
                if to_pos is None:
                    # This is an expulsion - opponent marble pushed off the board
                    self.active_push_info['eliminated'] += 1
                else:
                    # This is a push - opponent marble moved but stays on board
                    self.active_push_info['pushed'] += 1
                    
                    # Check if it's moved closer to the edge
                    from_x, from_y = from_pos
                    to_x, to_y = to_pos
                    
                    # Distance from center: higher value = closer to edge
                    from_dist = max(abs(from_x), abs(from_y)) if from_x * from_y >= 0 else abs(from_x) + abs(from_y)
                    to_dist = max(abs(to_x), abs(to_y)) if to_x * to_y >= 0 else abs(to_x) + abs(to_y)
                    
                    if to_dist > from_dist:
                        self.active_push_info['edge_progress'] += 1
        
        # Make the move
        valid_move = self.board.make_move(move, self.current_player)
        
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
    
    def _action_to_move(self, action):
        """Convert action index to actual move coordinates."""
        directions = [
            (1, 0),    # right
            (-1, 0),   # left
            (0, 1),    # up-left
            (0, -1),   # down-right
            (1, 1),    # up-right
            (-1, -1)   # down-left
        ]
        
        # Decode action
        move_type = action % 3
        action = action // 3
        direction_idx = action % 6
        action = action // 6
        group_size = (action % 3) + 1  # 1-3 marbles
        action = action // 3
        hex_position = action % 61
        start_pos = self.board._index_to_coord(hex_position)
        
        direction = directions[direction_idx]
        marble_positions = []
        
        if group_size == 1:  # Single marble
            if move_type != 0:
                return tuple()  # Invalid move
            marble_positions = [start_pos]
        
        else:  # Group of 2-3 marbles
            if move_type == 0:  # Inline move
                # Marbles aligned in movement direction
                for i in range(group_size):
                    pos = (
                        start_pos[0] - i * direction[0],
                        start_pos[1] - i * direction[1]
                    )
                    marble_positions.append(pos)
                
            else:  # Broadside move
                # Get perpendicular directions based on movement direction
                if direction_idx in [0, 1]:  # moving right/left
                    perp = (0, 1) if move_type == 1 else (1, 1)  # up-left or up-right
                elif direction_idx in [2, 3]:  # moving up-left/down-right
                    perp = (1, 0) if move_type == 1 else (1, 1)  # right or up-right
                else:  # moving up-right/down-left
                    perp = (1, 0) if move_type == 1 else (0, 1)  # right or up-left
                
                # Generate positions in the perpendicular direction
                for i in range(group_size):
                    pos = (
                        start_pos[0] + i * perp[0],
                        start_pos[1] + i * perp[1]
                    )
                    marble_positions.append(pos)
        
        # Calculate destination positions
        move = []
        for pos in marble_positions:
            to_pos = (
                pos[0] + direction[0],
                pos[1] + direction[1]
            )
            move.append((pos, to_pos))
        
        return tuple(move)
    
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
        if not black_moves and not white_moves:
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
    
    def _move_to_action(self, move):
        """Convert a move to an action index."""
        # Validate move is a tuple
        if not isinstance(move, tuple):
            raise ValueError("Move must be a tuple")
        
        # Validate group size
        group_size = len(move)
        if not (1 <= group_size <= 3):
            raise ValueError(f"Invalid group size {group_size}")
        
        # Get the first position and direction from the move
        try:
            from_pos, to_pos = move[0]
        except (IndexError, ValueError, TypeError):
            raise ValueError("Invalid move format")
        
        # Validate all positions are within valid hexagonal board bounds
        # and get hex_position for the first marble
        hex_position = None
        for i, (from_p, to_p) in enumerate(move):
            if not self.board.is_valid_position(from_p) or not self.board.is_valid_position(to_p):
                raise ValueError("Position out of bounds")
            if i == 0:  # Store hex_position for the first marble
                hex_position = self.board._coord_to_index(from_p)
        
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        
        # Validate move distance (must be adjacent)
        if abs(dx) > 1 or abs(dy) > 1:
            raise ValueError(f"Invalid move distance: ({dx}, {dy})")
        
        # Determine direction index
        directions = [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1)]
        try:
            direction_idx = directions.index((dx, dy))
        except ValueError:
            raise ValueError(f"Invalid direction ({dx}, {dy})")
        
        # Determine move type and validate marble arrangement
        move_type = 0
        if group_size > 1:
            first_from, first_to = move[0]
            second_from, second_to = move[1]
            second_dir = (second_from[0] - first_from[0], second_from[1] - first_from[1])
            
            if second_dir == (-dx, -dy):  # Inline move
                # For inline moves, no marble should be in front of the first marble
                front_pos = (first_from[0] + dx, first_from[1] + dy)
                if front_pos == second_from:
                    raise ValueError("Invalid inline move ordering - back marble listed first")
                
                # Check remaining marbles are properly aligned behind the first
                prev_pos = first_from
                for i in range(1, group_size):
                    curr_pos, _ = move[i]
                    curr_dir = (curr_pos[0] - prev_pos[0], curr_pos[1] - prev_pos[1])
                    if curr_dir != (-dx, -dy):
                        raise ValueError("Invalid inline move ordering")
                    prev_pos = curr_pos
            else:  # Broadside move
                # Get perpendicular directions based on movement direction
                if direction_idx in [0, 1]:  # moving right/left
                    perp1 = (0, 1)   # up-left
                    perp2 = (1, 1)   # up-right
                elif direction_idx in [2, 3]:  # moving up-left/down-right
                    perp1 = (1, 0)   # right
                    perp2 = (1, 1)   # up-right
                else:  # moving up-right/down-left
                    perp1 = (1, 0)   # right
                    perp2 = (0, 1)   # up-left
                
                # Calculate the actual arrangement direction
                actual_dir = second_dir
                
                # Validate marble adjacency
                if abs(second_dir[0]) > 1 or abs(second_dir[1]) > 1:
                    raise ValueError("Non-adjacent marbles in broadside arrangement")
                
                # Determine move_type based on actual arrangement
                if actual_dir == perp1:
                    move_type = 1
                elif actual_dir == perp2:
                    move_type = 2
                else:
                    raise ValueError(f"Invalid broadside arrangement direction: {actual_dir}")
                
                # Validate remaining marbles follow the same arrangement
                prev_pos = first_from
                for i in range(1, group_size):
                    curr_pos, _ = move[i]
                    curr_dir = (
                        curr_pos[0] - prev_pos[0],
                        curr_pos[1] - prev_pos[1]
                    )
                    if curr_dir != actual_dir:
                        raise ValueError("Inconsistent broadside arrangement")
                    prev_pos = curr_pos
        
        # Calculate final action index
        action = (((hex_position * 3 + (group_size - 1)) * 6 + direction_idx) * 3 + move_type)
        return action

    def flip_action_for_player_2(self, action_idx):
        """
        Convert an action from player 2's perspective to actual board position.
        1. Convert action index to move using the existing encoding scheme
        2. Invert all positions in the move through central symmetry
        3. For broadside moves only, reverse the order of marbles
        4. Convert back to action index
        """
        # 1. Convert action to move using existing method
        try:
            move = self._action_to_move(action_idx)
        except ValueError:
            return -1
        
        # Determine if it's a broadside move
        is_broadside = False
        if len(move) > 1:
            first_dir = (
                move[0][1][0] - move[0][0][0],
                move[0][1][1] - move[0][0][1]
            )
            second_dir = (
                move[1][0][0] - move[0][0][0],
                move[1][0][1] - move[0][0][1]
            )
            is_broadside = second_dir != (-first_dir[0], -first_dir[1])
        
        # 2. Invert all positions through central symmetry
        flipped_move = []
        for from_pos, to_pos in move:
            if from_pos is not None:
                from_pos = (-from_pos[0], -from_pos[1])
            if to_pos is not None:
                to_pos = (-to_pos[0], -to_pos[1])
            flipped_move.append((from_pos, to_pos))
        
        # 3. For broadside moves only, reverse the order
        if is_broadside:
            flipped_move.reverse()
        
        # 4. Convert back to action index
        try:
            return self._move_to_action(tuple(flipped_move))
        except ValueError:
            return -1

def transform_actions_to_moves(env, action_indices):
    """Transform a list of action indices into moves using the environment's _action_to_move method."""
    moves = []
    for action in action_indices:
        try:
            move = env._action_to_move(action)
            moves.append((action, move))
        except Exception as e:
            moves.append((action, f"Error: {str(e)}"))
    return moves

# Example usage
# env = AbaloneEnv(config)  # Assuming env is already created
# action_indices = [2574, 2461, 2436, 2451, 2725]  # Example action indices from logs
# moves = transform_actions_to_moves(env, action_indices)
# print(moves)  # This will print the action index and corresponding move or error
