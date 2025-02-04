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
        
        # Check for win condition
        done = self._check_win()
        reward = self._calculate_reward(done)
        
        # Switch players (1 -> 2, 2 -> 1)
        self.current_player = 3 - self.current_player
        
        return self._get_observation(), reward, done, False, {}
    
    def _get_observation(self):
        """Convert board state to observation."""
        return self.board.get_state()
    
    def _action_to_move(self, action):
        """Convert action index to actual move coordinates.
        Returns a list of (from_pos, to_pos) tuples representing the marble movements,
        ordered from front to back for the movement direction."""
        directions = [
            (1, 0),    # right
            (-1, 0),   # left
            (0, 1),    # top-left
            (0, -1),   # bottom-right
            (1, 1),    # top-right
            (-1, -1)   # bottom-left
        ]
        
        # First, determine move type: 0=inline, 1=first broadside orientation, 2=second broadside orientation
        move_type = action % 3
        action = action // 3
        
        # Then get direction (movement direction)
        direction_idx = action % 6
        action = action // 6
        
        # Get group size (1-3 marbles)
        group_size = (action % 3) + 1
        action = action // 3
        
        # Convert linear position index (0-60) to axial coordinates
        hex_position = action % 61
        start_pos = self._hex_index_to_coordinates(hex_position)
        
        # Main direction (movement direction)
        direction = directions[direction_idx]
        
        # Calculate the positions of all marbles in the group
        marble_positions = []
        if move_type > 0:  # broadside move
            # For each movement direction, there are two possible perpendicular lines
            broadside_options = {
                0: [(0, 1), (1, 1)],    # right -> [top-left, top-right]
                1: [(0, 1), (-1, -1)],  # left -> [top-left, bottom-left]
                2: [(1, 0), (1, 1)],    # top-left -> [right, top-right]
                3: [(1, 0), (-1, -1)],  # bottom-right -> [right, bottom-left]
                4: [(1, 0), (0, 1)],    # top-right -> [right, top-left]
                5: [(1, 0), (0, 1)]     # bottom-left -> [right, top-left]
            }
            line_direction = broadside_options[direction_idx][move_type-1]
            
            # For broadside moves, we order marbles consistently from one end to the other
            for i in range(group_size):
                pos = (
                    start_pos[0] + i * line_direction[0],
                    start_pos[1] + i * line_direction[1]
                )
                marble_positions.append(pos)
        else:  # inline move
            # For inline moves, start_pos is the front marble
            # Add positions from front to back
            for i in range(group_size):
                pos = (
                    start_pos[0] - i * direction[0],  # Go backwards from front position
                    start_pos[1] - i * direction[1]
                )
                marble_positions.append(pos)
        
        # Calculate destination positions, maintaining the order
        move = []
        for pos in marble_positions:
            to_pos = (
                pos[0] + direction[0],
                pos[1] + direction[1]
            )
            move.append((pos, to_pos))
        
        return move
    
    def _hex_index_to_coordinates(self, index):
        """Convert a linear index (0-60) to axial coordinates.
        The board uses axial coordinates where:
        - (0,0) is the center
        - First coordinate (q) increases to the right
        - Second coordinate (r) increases to the top-left
        - All valid positions are within 4 steps of center
        """
        # Map of valid positions in reading order (left-to-right, top-to-bottom)
        # Pre-calculated list of valid coordinates within 4 steps of center
        valid_positions = [
            # Row 0 (top)
            (0,4), (1,4), (2,4), (3,4), (4,4),
            # Row 1
            (-1,3), (0,3), (1,3), (2,3), (3,3), (4,3),
            # Row 2
            (-2,2), (-1,2), (0,2), (1,2), (2,2), (3,2), (4,2),
            # Row 3
            (-3,1), (-2,1), (-1,1), (0,1), (1,1), (2,1), (3,1), (4,1),
            # Row 4 (middle)
            (-4,0), (-3,0), (-2,0), (-1,0), (0,0), (1,0), (2,0), (3,0), (4,0),
            # Row 5
            (-4,-1), (-3,-1), (-2,-1), (-1,-1), (0,-1), (1,-1), (2,-1), (3,-1),
            # Row 6
            (-4,-2), (-3,-2), (-2,-2), (-1,-2), (0,-2), (1,-2), (2,-2),
            # Row 7
            (-4,-3), (-3,-3), (-2,-3), (-1,-3), (0,-3), (1,-3),
            # Row 8 (bottom)
            (-4,-4), (-3,-4), (-2,-4), (-1,-4), (0,-4)
        ]
        
        return valid_positions[index]
    
    def _check_win(self):
        """Check if the game is over."""
        # Count marbles for each player
        black_count = np.sum(self.board.get_state()[1])
        white_count = np.sum(self.board.get_state()[2])
        
        # Game ends if either player loses 6 marbles
        return black_count <= 8 or white_count <= 8
    
    def _calculate_reward(self, done):
        """Calculate the reward for the current state."""
        if done:
            return 100 if self.current_player == 1 else -100
        return 0