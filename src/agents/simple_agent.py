import random
import numpy as np
from typing import List, Tuple, Dict
from environment.board import AbaloneBoard

class SimpleRandomAgent:
    """A simple agent that randomly selects from valid moves using geometric encoding."""

    def __init__(self, player: int):
        """Initialize the agent.

        Args:
            player: The player number (1 for black, 2 for white)
        """
        self.player = player

    def select_action(self, board: AbaloneBoard) -> int:
        """Select a random valid move from the current board state.

        Args:
            board: The current game board

        Returns:
            An integer representing the action index using geometric encoding
        """
        # Get valid moves using geometric encoding (shape: [61, 6, 7])
        valid_moves = board.get_valid_moves(self.player)

        # Find all valid actions
        valid_action_indices = np.argwhere(valid_moves)  # Returns [N, 3] array

        if len(valid_action_indices) == 0:
            return -1  # No valid moves

        # Select random valid action
        idx = random.randint(0, len(valid_action_indices) - 1)
        front_marble, move_direction, move_type = valid_action_indices[idx]

        # Encode using geometric encoding: action = front_marble * 42 + move_direction * 7 + move_type
        action = front_marble * 42 + move_direction * 7 + move_type

        return action 