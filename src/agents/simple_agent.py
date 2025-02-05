import random
from typing import List, Tuple, Dict
from environment.board import AbaloneBoard

class SimpleRandomAgent:
    """A simple agent that randomly selects from valid moves."""
    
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
            An integer representing the action index in the action space
        """
        # Calculate total possible actions
        # This matches the environment's _calculate_total_moves method
        directions = 6  # hexagonal board has 6 directions
        max_group_size = 3  # can move up to 3 marbles
        possible_positions = 61  # Fixed number for standard board
        move_types = 3  # inline and 2 possible broadside orientations
        total_actions = directions * max_group_size * possible_positions * move_types
        
        # Try random actions until we find a valid one
        max_attempts = 1000  # Prevent infinite loop
        attempts = 0
        
        while attempts < max_attempts:
            # Select a random action
            action = random.randint(0, total_actions - 1)
            
            # Get the move corresponding to this action
            move = self._action_to_move(action, board)
            
            # Check if the move is valid for the current player
            valid_moves = board.get_valid_moves(self.player)
            if move and tuple(move) in valid_moves:
                return action
                
            attempts += 1
            
        return -1  # No valid move found

    def _action_to_move(self, action: int, board: AbaloneBoard) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Convert action index to actual move coordinates.
        This matches the environment's _action_to_move method.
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
        start_pos = board._index_to_coord(hex_position)
        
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