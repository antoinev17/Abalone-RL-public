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
            shape=(3, 61),  # 3 channels, 61 valid positions
            dtype=np.int8
        )
        
        self.current_player = 1  # 1 for black, 2 for white
    
    def _calculate_total_moves(self, board_size):
        """Calculate total possible moves based on board size."""
        directions = 6  # hexagonal board has 6 directions
        max_group_size = 3  # can move up to 3 marbles
        possible_positions = 61  # Fixed number for standard board
        move_types = 3  # inline and 2 possible broadside orientations
        return directions * max_group_size * possible_positions * move_types
    
    def reset(self, seed=None):
        super().reset(seed=seed)
        self.board.initialize_board()
        self.current_player = 1
        return self._get_observation(), {}
    
    def step(self, action):
        """
        Execute one time step within the environment.
        """
        # Convert action index to actual move
        move = self._action_to_move(action)
        
        # Try to make the move
        valid_move = self.board.make_move(move, self.current_player)
        
        if not valid_move:
            return self._get_observation(), -10, True, False, {"invalid_move": True}
        
        # Check for win condition and get winner
        done, winner = self._check_win()
        reward = self._calculate_reward(done)
        
        # Create info dictionary with winner if game is done
        info = {"winner": winner} if done else {}
        
        # Switch players (1 -> 2, 2 -> 1)
        self.current_player = 3 - self.current_player
        
        return self._get_observation(), reward, done, False, info
    
    def _get_observation(self):
        """Convert board state to observation."""
        return self.board.get_state()
    
    def _action_to_move(self, action):
        """Convert action index to actual move coordinates.
        
        Action encoding matches how get_valid_moves generates moves:
        - position (0-60): reference position of the group
        - size (0-2): number of marbles - 1 (1-3 marbles)
        - direction_idx (0-5): movement direction
        - move_type (0-2): 
          0: inline (marbles aligned with movement)
          1,2: broadside arrangements
        
        For size=1:
        - Only move_type=0 is valid (single marble move)
        - Simply moves in the specified direction
        
        For size>1:
        - move_type=0: marbles aligned in movement direction (inline)
        - move_type=1,2: marbles arranged perpendicular (broadside)
          The move_type determines which perpendicular arrangement
        """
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
                return []  # Invalid move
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
                    perp1 = (0, 1)   # up-left
                    perp2 = (1, 1)   # up-right
                elif direction_idx in [2, 3]:  # moving up-left/down-right
                    perp1 = (1, 0)   # right
                    perp2 = (1, 1)   # up-right
                else:  # moving up-right/down-left
                    perp1 = (1, 0)   # right
                    perp2 = (0, 1)   # up-left
                
                # Choose perpendicular direction based on move_type
                perp_dir = perp1 if move_type == 1 else perp2
                
                # Generate positions perpendicular to movement
                for i in range(group_size):
                    pos = (
                        start_pos[0] + i * perp_dir[0],
                        start_pos[1] + i * perp_dir[1]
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
        
        return move
       
    def _check_win(self):
        """Check if the game is over and determine winner.
        
        Returns:
            Tuple[bool, Optional[int]]: (is_game_over, winner)
            winner is None if game is not over, 1 for black, 2 for white
        """
        # Count marbles for each player
        black_count = np.sum(self.board.get_state()[1])
        white_count = np.sum(self.board.get_state()[2])
        
        # Game ends if either player loses 6 marbles
        if black_count <= 8:
            return True, 2  # White wins
        elif white_count <= 8:
            return True, 1  # Black wins
        return False, None
    
    def _calculate_reward(self, done):
        """Calculate the reward for the current state."""
        if done:
            return 100 if self.current_player == 1 else -100
        return 0