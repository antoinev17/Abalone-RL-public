import random
import numpy as np
import sys
from typing import List, Tuple, Dict
from environment import AbaloneBoard
from environment import AbaloneEnv
import copy

class HeuristicAgent:
    """A smarter agent that uses heuristics to evaluate moves."""
    
    def __init__(self, player: int, max_check_moves: int = 50,
                 material_weight: float = 35.0,
                 position_weight: float = 3.0,
                 cohesion_weight: float = 2.0,
                 edge_advantage_weight: float = 5.0,
                 center_bias: float = 1.9):
        """Initialize the agent.
        
        Args:
            player: The player number (1 for black, 2 for white)
            max_check_moves: Maximum number of moves to check
            material_weight: Weight for material advantage
            position_weight: Weight for position control
            cohesion_weight: Weight for group cohesion
            edge_advantage_weight: Weight for edge advantage (opponent marbles on edge)
            center_bias: How strongly to favor center positions (higher = more center bias)
        """
        self.player = player
        self.opponent = 3 - player
        self.max_check_moves = max_check_moves
        
        # Store evaluation weights
        self.material_weight = material_weight
        self.position_weight = position_weight
        self.cohesion_weight = cohesion_weight
        self.edge_advantage_weight = edge_advantage_weight
        self.center_bias = center_bias
        
        # Position weights for board evaluation (center positions are worth more)
        self.position_weights = self._initialize_position_weights()
        # Create an environment instance for move conversion
        config = type('Config', (), {'environment': type('Env', (), {'board_size': 9})})()
        self.env = AbaloneEnv(config)
        
        # Set to track seen states
        self.seen_states = set()
        
    def _initialize_position_weights(self) -> np.ndarray:
        """Initialize weights for each position on the board.
        Accounts for the board's asymmetric x-coordinate layout and applies center bias.
        """
        weights = np.zeros(61)
        max_distance = 4  # Maximum distance from center
        
        for i in range(61):
            x, y = self._index_to_coord(i)
            # Use the correct distance calculation for hexagonal board
            dist_from_center = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
            
            # Apply center bias if specified
            if self.center_bias != 1.0:
                adjusted_distance = dist_from_center ** self.center_bias
                max_adjusted = max_distance ** self.center_bias
                weights[i] = 1.0 - (adjusted_distance / max_adjusted)
            else:
                # Standard linear distance weighting
                weights[i] = 1.0 - (dist_from_center / max_distance)
                
        return weights
        
    def select_action(self, board_state: AbaloneBoard):
        """Select action based on heuristic evaluation."""
   
        # Reset seen states at the start of each game
        if not self.seen_states:
            self.seen_states = set()

        # Get valid moves and actions
        valid_moves = board_state.get_valid_moves(self.player)
        if not valid_moves:
            return None  # No valid moves
            
        # Try up to max_check_moves random valid moves instead of all possible moves
        best_action = None
        best_score = float('-inf')
        moves_to_try = min(self.max_check_moves, len(valid_moves))
        
        # Sample from valid_moves and keep both player moves and complete moves
        move_pairs = random.sample(list(valid_moves.items()), moves_to_try)
        
        # Create a simulation board that we'll reuse
        sim_board = AbaloneBoard(size=9)
        
        for player_move, complete_move in move_pairs:
            try:
                # Get action encoding first (to validate the move)
                encoded_action = self.env._move_to_action(player_move)
                
                # Use the BoardAccessor's copy method to efficiently copy the current board state
                sim_board.board = board_state.board.copy()
                
                # Apply the move directly to the simulation board
                for from_pos, to_pos in complete_move:
                    if to_pos is None:  # Expulsion move
                        sim_board.board[from_pos] = 0
                    else:
                        # Get the marble at the starting position
                        marble = sim_board.board[from_pos]
                        
                        # Move the marble
                        sim_board.board[to_pos] = marble
                        sim_board.board[from_pos] = 0
                
                # Get the state for evaluation
                observation = sim_board.get_state(fast_mode=True)
                
                # Evaluate the resulting position
                score = self._evaluate_position(observation)

                # Update best move if this is better
                if score > best_score:
                    best_score = score
                    best_action = encoded_action
                    # Add the resulting state to seen states
                    player_positions = tuple(sorted(np.where(observation[self.player] == 1)[0]))
                    self.seen_states.add(player_positions)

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
        material_score = self.material_weight * (my_marbles - opponent_marbles)
        
        # Get positions of marbles (only calculate once)
        my_positions = np.where(state[self.player] == 1)[0].tolist()
        opponent_positions = np.where(state[self.opponent] == 1)[0].tolist()
        
        # 2. Position control - control center
        my_position_score = sum(self.position_weights[pos] for pos in my_positions)
        opp_position_score = sum(self.position_weights[pos] for pos in opponent_positions)
        position_score = self.position_weight * (my_position_score - opp_position_score)
        
        # 3. Group cohesion - keep marbles together
        cohesion_score = self.cohesion_weight * self._calculate_cohesion_fast(my_positions)
        
        # 4. Edge proximity for opponent - reward having opponent marbles on the edge
        opponent_edge_score = self._evaluate_edge_advantage(my_positions, opponent_positions)
        
        return material_score + position_score + cohesion_score + opponent_edge_score
    
    def _evaluate_edge_advantage(self, my_positions: List[int], opponent_positions: List[int]) -> float:
        """Evaluate advantage based on opponent marbles being on the edge.
        
        Args:
            my_positions: List of indices representing my marbles
            opponent_positions: List of indices representing opponent marbles
            
        Returns:
            float: Score reflecting edge advantage (number of opponent marbles on edge)
        """
        # Count opponent marbles that are on the edge (distance = 4)
        edge_marbles = 0
        
        for pos in opponent_positions:
            x, y = self._index_to_coord(pos)
            # Use the correct distance calculation for hexagonal board
            dist_from_center = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
            
            # Marble is on the edge
            if dist_from_center == 4:
                edge_marbles += 1
        
        # Return raw count - the weight is applied in _evaluate_position
        return edge_marbles
    
    def _calculate_cohesion_fast(self, positions: List[int]) -> float:
        """Faster cohesion calculation focusing on immediate neighbors, normalized by marble count."""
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
        
        # Normalize by number of marbles minus 1 (to avoid division by zero for single marbles)
        # This prevents cohesion from being artificially high just because there are many marbles
        normalized_cohesion = (cohesion / 2.0) / max(1, len(positions) - 1)
                    
        return normalized_cohesion
        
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

    def __str__(self):
        """String representation of the agent with its parameters."""
        return (f"HeuristicAgent(mat={self.material_weight:.1f}, "
                f"pos={self.position_weight:.1f}, "
                f"coh={self.cohesion_weight:.1f}, "
                f"edge={self.edge_advantage_weight:.1f}, "
                f"center={self.center_bias:.1f})")
