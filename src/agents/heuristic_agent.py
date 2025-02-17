import random
import numpy as np
import sys
from typing import List, Tuple, Dict
from environment import AbaloneBoard
from environment import AbaloneEnv

class HeuristicAgent:
    """A smarter agent that uses heuristics to evaluate moves."""
    
    def __init__(self, player: int, max_check_moves: int = 50):
        """Initialize the agent.
        
        Args:
            player: The player number (1 for black, 2 for white)
        """
        self.player = player
        self.opponent = 3 - player
        self.max_check_moves = max_check_moves
        
        # Position weights for board evaluation (center positions are worth more)
        self.position_weights = self._initialize_position_weights()
        # Create an environment instance for move conversion
        config = type('Config', (), {'environment': type('Env', (), {'board_size': 9})})()
        self.env = AbaloneEnv(config)
        
    def _initialize_position_weights(self) -> np.ndarray:
        """Initialize weights for each position on the board.
        Accounts for the board's asymmetric x-coordinate layout.
        """
        weights = np.zeros(61)
        for i in range(61):
            x, y = self._index_to_coord(i)
            # Normalize x coordinate to account for asymmetric layout
            # Convert x range from [-4,4] to [0,8] for distance calculation
            x_normalized = x + 4
            # Use normalized x for distance calculation
            distance = max(abs(x_normalized - 4), abs(y))  # Distance from center (4,0)
            # Assign weight based on distance (4 is max distance)
            weights[i] = 1.0 - (distance / 4.0)
        return weights
        
    def select_action(self, board_state):
        """Select action based on heuristic evaluation."""
        # Get board state and copy it
        board_copy = board_state._board.copy()  # Copy the internal board array
        
        # Get valid moves for current player
        valid_moves = board_state.get_valid_moves(self.player)
        if not valid_moves:
            return -1
            
        # Try up to max_check_moves random valid moves instead of all possible moves
        best_action = None
        best_score = float('-inf')
        moves_to_try = min(self.max_check_moves, len(valid_moves))
        
        # Sample from valid_moves and keep both player moves and complete moves
        move_pairs = random.sample(list(valid_moves.items()), moves_to_try)
        
        for player_move, complete_move in move_pairs:
            try:
                # Use environment's move_to_action method
                encoded_action = self.env._move_to_action(player_move)
                
                # Apply the complete move to see the full effect including pushed marbles
                for from_pos, to_pos in complete_move:
                    if to_pos is None:  # Marble pushed off the board
                        board_copy[from_pos] = 0
                    else:
                        board_copy[to_pos] = board_copy[from_pos]
                        board_copy[from_pos] = 0
                
                # Evaluate the resulting position
                score = self._evaluate_position(board_copy)
                
                # Update best move if this is better
                if score > best_score:
                    best_score = score
                    best_action = encoded_action
                    
            except ValueError:
                # Skip moves that can't be encoded
                continue
        
        if best_action is None:
            # If no valid moves were found, try one more time with a different random sample
            move_pairs = random.sample(list(valid_moves.items()), moves_to_try)
            for player_move, _ in move_pairs:
                try:
                    return self.env._move_to_action(player_move)
                except ValueError:
                    continue
            return -1  # If still no valid moves found
            
        return best_action
    
    def _evaluate_position(self, board_state) -> float:
        """Evaluate the current board position."""
        state = board_state
        
        # 1. Material advantage (marble count difference) - most important
        my_marbles = np.sum(state[self.player])
        opponent_marbles = np.sum(state[self.opponent])
        material_score = 25.0 * (my_marbles - opponent_marbles)
        
        # Get positions of marbles (only calculate once)
        my_positions = np.where(state[self.player] == 1)[0].tolist()
        opponent_positions = np.where(state[self.opponent] == 1)[0].tolist()
        
        # 2. Position control - control center
        my_position_score = sum(self.position_weights[pos] for pos in my_positions)
        opp_position_score = sum(self.position_weights[pos] for pos in opponent_positions)
        position_score = 3.0 * (my_position_score - opp_position_score)
        
        # 3. Group cohesion - keep marbles together
        cohesion_score = 3.0 * self._calculate_cohesion_fast(my_positions)
        
        # 4. Pushing potential - reward positions that can push opponent marbles
        pushing_score = 3.0 * self._calculate_pushing_potential_fast(board_state, my_positions, opponent_positions)
        
        return material_score + position_score + cohesion_score + pushing_score
    
    def _calculate_cohesion_fast(self, positions: List[int]) -> float:
        """Faster cohesion calculation focusing on immediate neighbors."""
        if not positions:
            return 0.0
            
        # Convert positions to set for O(1) lookup
        pos_set = set(positions)
        cohesion = 0.0
        
        # Only check immediate neighbors
        for pos in positions:
            x, y = self._index_to_coord(pos)
            # Check the six adjacent positions
            for dx, dy in [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1)]:
                new_x, new_y = x + dx, y + dy
                # Check validity before conversion to index
                if self.env.board.is_valid_position((new_x, new_y)):
                    neighbor_pos = self._coord_to_index((new_x, new_y))
                    if neighbor_pos in pos_set:
                        cohesion += 1.0
                    
        return cohesion / 2.0  # Divide by 2 as each connection is counted twice
    
    def _calculate_pushing_potential_fast(self, board_state: AbaloneBoard,
                                        my_positions: List[int],
                                        opponent_positions: List[int]) -> float:
        """Simplified pushing potential calculation."""
        if not opponent_positions:
            return 0.0
        
        pushing_score = 0.0
        my_pos_set = set(my_positions)
        opp_pos_set = set(opponent_positions)
        
        # Only check positions near opponent marbles
        for opp_pos in opponent_positions:
            x, y = self._index_to_coord(opp_pos)
            
            # Check the six Abalone directions
            for dx, dy in [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1)]:
                new_x, new_y = x + dx, y + dy
                if self.env.board.is_valid_position((new_x - dx, new_y - dy)) and self.env.board.is_valid_position((new_x, new_y)):
                    push_from = self._coord_to_index((x - dx, y - dy))
                    push_to = self._coord_to_index((new_x, new_y))
                    
                    if push_from in my_pos_set and push_to not in opp_pos_set:
                        pushing_score += 1.0
                        
        return pushing_score
    
    def _index_to_coord(self, index: int) -> Tuple[int, int]:
        """Convert 1D index (0-60) to board coordinates."""
        row = 0
        row_start = 0
        while index >= row_start + (5 + row if row <= 4 else 13 - row):
            row_start += 5 + row if row <= 4 else 13 - row
            row += 1
            
        y = 4 - row
        
        if row <= 4:
            x = (index - row_start) + (-row)
        else:
            x = (index - row_start) + (-4)
            
        return (x, y)
        
    def _coord_to_index(self, pos: Tuple[int, int]) -> int:
        """Convert board coordinates to 1D index (0-60)."""
        x, y = pos
        row = 4 - y
        
        row_start = sum(5 + i if i <= 4 else 13 - i for i in range(row))
        
        if row <= 4:
            x_offset = x - (-row)
        else:
            x_offset = x - (-4)
            
        return row_start + x_offset 

    def get_next_action(self, env):
        """Get next action using heuristic evaluation.
        
        Args:
            env: The game environment
        
        Returns:
            tuple: Selected action
        """
        # Get state in fast mode since we only need basic features
        state = env.board.get_state(fast_mode=True)
        # ... rest of the method remains the same ... 