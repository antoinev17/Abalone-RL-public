import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .board import AbaloneBoard

class AbaloneEnv(gym.Env):
    """Abalone game environment following gym interface."""
    
    def __init__(self, config):
        super().__init__()
        self.board = AbaloneBoard(config.environment.board_size)
        
        # Define action and observation spaces
        # This is a simplified action space - you might want to expand it
        self.action_space = spaces.Discrete(100)  # Placeholder - calculate actual number
        self.observation_space = spaces.Box(
            low=-1,
            high=1,
            shape=(config.environment.board_size, config.environment.board_size),
            dtype=np.float32
        )
        
        self.current_player = 1  # 1 for black, -1 for white
    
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
        
        # Switch players
        self.current_player *= -1
        
        return self._get_observation(), reward, done, False, {}
    
    def _get_observation(self):
        """Convert board state to observation."""
        return self.board.get_state().astype(np.float32)
    
    def _action_to_move(self, action):
        """Convert action index to actual move coordinates."""
        # Implementation needed: convert action number to actual move
        pass
    
    def _check_win(self):
        """Check if the game is over."""
        # Implementation needed: check win conditions
        return False
    
    def _calculate_reward(self, done):
        """Calculate the reward for the current state."""
        if done:
            return 100 if self.current_player == 1 else -100
        return 0