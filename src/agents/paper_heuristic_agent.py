import random
import numpy as np
from typing import List
from environment.board import AbaloneBoard

class PaperHeuristicAgent:
    """
    Heuristic agent based on the Maastricht University paper:
    "Play it!: An investigation into strategy game Abalone" (2020)

    Implements three key heuristics:
    1. Remaining Balls Difference (δ) - Material advantage
    2. Average Proximity to Center Difference (σ) - Positional control
    3. Cohesion (ω) - Group compactness

    Uses optimized weights found via Simulated Annealing: {100, -0.878, 0.143}
    """

    def __init__(self, player: int = 2, board_size: int = 9, max_check_moves: int = 50,
                 material_weight: float = 100.0,
                 center_proximity_weight: float = -0.878,
                 cohesion_weight: float = 0.143):
        """Initialize the paper-based heuristic agent.

        Args:
            player: The player number (1 for black, 2 for white)
            board_size: Size of the board (5, 7, or 9)
            max_check_moves: Maximum number of moves to check
            material_weight: Weight for remaining balls difference (δ)
            center_proximity_weight: Weight for average proximity to center (σ)
            cohesion_weight: Weight for cohesion (ω)
        """
        self.player = player
        self.opponent = 3 - player
        self.board_size = board_size
        self.max_check_moves = max_check_moves

        # Calculate board dimensions
        self.num_positions = {5: 19, 7: 37, 9: 61}[board_size]
        self.radius = {5: 2, 7: 3, 9: 4}[board_size]

        # Store evaluation weights (optimized via Simulated Annealing)
        self.material_weight = material_weight
        self.center_proximity_weight = center_proximity_weight
        self.cohesion_weight = cohesion_weight

        # Precompute distance to center for each position
        self._distance_to_center = self._precompute_distances_to_center()

    def _precompute_distances_to_center(self) -> np.ndarray:
        """Precompute normalized distance from center for each board position.

        Distances are normalized by the board radius to be comparable across board sizes.
        """
        distances = np.zeros(self.num_positions)

        for i in range(self.num_positions):
            x, y = AbaloneBoard.idx_to_hex(i, radius=self.radius)
            # Hexagonal distance calculation
            dist = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
            # Normalize by radius so distances are comparable across board sizes
            distances[i] = dist / self.radius

        return distances

    def select_action(self, board_state: AbaloneBoard):
        """Select action based on paper's evaluation function.

        Evaluation function: h = w1*δ + w2*σ + w3*ω
        where:
        - δ (delta): Remaining balls difference
        - σ (sigma): Average proximity to center difference
        - ω (omega): Cohesion
        """
        # Get valid moves using geometric encoding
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

                # Evaluate using paper's evaluation function
                score = self._evaluate_position(observation)

                # Update best move if this is better
                if score > best_score:
                    best_score = score
                    best_action = action_idx

            except Exception as e:
                # Skip moves that fail
                continue

        if best_action is None and len(valid_actions) > 0:
            # Fallback: return first valid action
            return valid_actions[0][3]

        return best_action

    def _evaluate_position(self, board_state) -> float:
        """
        Evaluate board position using the paper's evaluation function.

        h = w1*δ + w2*σ + w3*ω

        Returns:
            float: Evaluation score (higher is better for current player)
        """
        state = board_state

        # Get positions of marbles
        my_positions = np.where(state[self.player] == 1)[0].tolist()
        opponent_positions = np.where(state[self.opponent] == 1)[0].tolist()

        # 1. δ (delta): Remaining Balls Difference
        # "The most fundamental expression of a board state's value"
        # Count of friendly balls - count of enemy balls
        my_marbles = len(my_positions)
        opponent_marbles = len(opponent_positions)
        delta = my_marbles - opponent_marbles

        # 2. σ (sigma): Average Proximity to Center Difference
        # "One of the main tactics in Abalone is to be the player who conquers
        # and holds the middle ground"
        # Lower distance to center is better, so we negate it
        if my_marbles > 0:
            my_avg_distance = sum(self._distance_to_center[pos] for pos in my_positions) / my_marbles
        else:
            my_avg_distance = 0

        if opponent_marbles > 0:
            opp_avg_distance = sum(self._distance_to_center[pos] for pos in opponent_positions) / opponent_marbles
        else:
            opp_avg_distance = 0

        # Sigma is the difference (opponent distance - my distance)
        # Positive when we're closer to center
        sigma = opp_avg_distance - my_avg_distance

        # 3. ω (omega): Cohesion
        # "Cohesion is crucial in terms of defensive play"
        # Count total number of neighbors for friendly balls
        omega = self._calculate_cohesion(my_positions)

        # Combine heuristics with weights
        evaluation = (self.material_weight * delta +
                     self.center_proximity_weight * sigma +
                     self.cohesion_weight * omega)

        return evaluation

    def _calculate_cohesion(self, positions: List[int]) -> float:
        """
        Calculate normalized cohesion by counting total neighbors.

        From paper: "The value is calculated by counting the total number of
        neighbours for all balls on the board."

        Normalized by number of marbles to be comparable across board sizes.

        Args:
            positions: List of marble positions

        Returns:
            float: Normalized neighbor count
        """
        if not positions:
            return 0.0

        # Convert positions to set for O(1) lookup
        pos_set = set(positions)
        neighbor_count = 0.0

        # Check all six directions for each position
        for pos in positions:
            x, y = AbaloneBoard.idx_to_hex(pos, radius=self.radius)

            # Six hexagonal directions
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]:
                new_x, new_y = x + dx, y + dy
                try:
                    neighbor_pos = AbaloneBoard.hex_to_idx((new_x, new_y), radius=self.radius)
                    if neighbor_pos in pos_set:
                        neighbor_count += 1.0
                except KeyError:
                    # Invalid position, skip
                    continue

        # Normalize by number of marbles to be comparable across board sizes
        # Divide by 2 since each neighbor is counted twice
        normalized_cohesion = (neighbor_count / 2.0) / max(1, len(positions))

        return normalized_cohesion

    def __str__(self):
        """String representation of the agent with its parameters."""
        return (f"PaperHeuristicAgent(δ={self.material_weight:.3f}, "
                f"σ={self.center_proximity_weight:.3f}, "
                f"ω={self.cohesion_weight:.3f})")
