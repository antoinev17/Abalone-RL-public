import random
import numpy as np
import sys
from typing import List
from src.environment.board import AbaloneBoard

class HeuristicAgent:
    """A smarter agent that uses heuristics to evaluate moves."""

    def __init__(self, player: int = 2, board_size: int = 9, max_check_moves: int = 50,
                 material_weight: float = 35.0,
                 position_weight: float = 3.0,
                 cohesion_weight: float = 2.0,
                 edge_advantage_weight: float = 5.0,
                 center_bias: float = 1.9):
        """Initialize the agent.

        Args:
            player: The player number (1 for black, 2 for white)
            board_size: Size of the board (5, 7, or 9)
            max_check_moves: Maximum number of moves to check
            material_weight: Weight for material advantage
            position_weight: Weight for position control
            cohesion_weight: Weight for group cohesion
            edge_advantage_weight: Weight for edge advantage (opponent marbles on edge)
            center_bias: How strongly to favor center positions (higher = more center bias)
        """
        self.player = player
        self.opponent = 3 - player
        self.board_size = board_size
        self.max_check_moves = max_check_moves

        # Calculate board dimensions
        self.num_positions = {5: 19, 7: 37, 9: 61}[board_size]
        self.radius = {5: 2, 7: 3, 9: 4}[board_size]

        # Store evaluation weights
        self.material_weight = material_weight
        self.position_weight = position_weight
        self.cohesion_weight = cohesion_weight
        self.edge_advantage_weight = edge_advantage_weight
        self.center_bias = center_bias

        # Position weights for board evaluation (center positions are worth more)
        self.position_weights = self._initialize_position_weights()

        # Set to track seen states
        self.seen_states = set()
        
    def _initialize_position_weights(self) -> np.ndarray:
        """Initialize weights for each position on the board.
        Accounts for the board's asymmetric x-coordinate layout and applies center bias.
        """
        weights = np.zeros(self.num_positions)

        for i in range(self.num_positions):
            x, y = AbaloneBoard.idx_to_hex(i, radius=self.radius)
            # Use the correct distance calculation for hexagonal board
            dist_from_center = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)

            # Apply center bias if specified
            if self.center_bias != 1.0:
                adjusted_distance = dist_from_center ** self.center_bias
                max_adjusted = self.radius ** self.center_bias
                weights[i] = 1.0 - (adjusted_distance / max_adjusted)
            else:
                # Standard linear distance weighting
                weights[i] = 1.0 - (dist_from_center / self.radius)

        return weights
        
    def select_action(self, board_state: AbaloneBoard):
        """Select action based on heuristic evaluation using geometric encoding."""

        # Reset seen states at the start of each game
        if not self.seen_states:
            self.seen_states = set()

        # Get valid moves using geometric encoding (shape: [num_positions, 6, 7])
        valid_moves = board_state.get_valid_moves(self.player)

        # Count total valid moves
        total_valid = np.sum(valid_moves)
        if total_valid == 0:
            return None  # No valid moves

        # Collect all valid actions
        valid_actions = []
        for front_marble in range(self.num_positions):
            for move_direction in range(6):
                for move_type in range(7):
                    if valid_moves[front_marble, move_direction, move_type]:
                        # Encode to action index
                        action_idx = front_marble * 42 + move_direction * 7 + move_type
                        valid_actions.append((front_marble, move_direction, move_type, action_idx))

        # Try up to max_check_moves random valid moves
        moves_to_try = min(self.max_check_moves, len(valid_actions))
        sampled_actions = random.sample(valid_actions, moves_to_try)

        # Create a simulation board that we'll reuse
        sim_board = board_state.copy()

        best_action = None
        best_score = float('-inf')

        for front_marble, move_direction, move_type, action_idx in sampled_actions:
            try:
                # Copy the current board state
                sim_board._board = board_state._board.copy()
                sim_board._move_cache.clear()

                # Apply the move to the simulation board
                success = sim_board.make_move(front_marble, move_direction, move_type, validate=False)

                if not success:
                    continue

                # Get the state for evaluation
                observation = sim_board.get_state(fast_mode=True)

                # Evaluate the resulting position
                score = self._evaluate_position(observation)

                # Update best move if this is better
                if score > best_score:
                    best_score = score
                    best_action = action_idx
                    # Add the resulting state to seen states
                    player_positions = tuple(sorted(np.where(observation[self.player] == 1)[0]))
                    self.seen_states.add(player_positions)

            except Exception as e:
                # Skip moves that fail
                continue

        if best_action is None and len(valid_actions) > 0:
            # Fallback: return first valid action
            return valid_actions[0][3]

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
            x, y = AbaloneBoard.idx_to_hex(pos)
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
            x, y = AbaloneBoard.idx_to_hex(pos)
            # Check the six adjacent positions
            for dx, dy in [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1)]:
                new_x, new_y = x + dx, y + dy
                # Check validity before conversion to index
                try:
                    neighbor_pos = AbaloneBoard.hex_to_idx((new_x, new_y))
                    if neighbor_pos in pos_set:
                        cohesion += 1.0
                except KeyError:
                    # Invalid position, skip
                    continue

        # Normalize by number of marbles minus 1 (to avoid division by zero for single marbles)
        # This prevents cohesion from being artificially high just because there are many marbles
        normalized_cohesion = (cohesion / 2.0) / max(1, len(positions) - 1)

        return normalized_cohesion 

    def __str__(self):
        """String representation of the agent with its parameters."""
        return (f"HeuristicAgent(mat={self.material_weight:.1f}, "
                f"pos={self.position_weight:.1f}, "
                f"coh={self.cohesion_weight:.1f}, "
                f"edge={self.edge_advantage_weight:.1f}, "
                f"center={self.center_bias:.1f})")
