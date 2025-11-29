import numpy as np
from typing import List, Tuple, Optional
from src.environment.board import AbaloneBoard


class NegaMaxAgent:
    """
    NegaMax agent with Alpha-Beta pruning and move ordering.

    Based on the Maastricht University paper:
    "Play it!: An investigation into strategy game Abalone" (2020)

    This agent implements:
    1. NegaMax algorithm (simplified MiniMax for zero-sum games)
    2. Alpha-Beta pruning (reduces complexity from O(b^d) to O(b^(d/2)))
    3. Move ordering (evaluates most promising moves first for better pruning)

    The paper's experiments showed this approach significantly outperforms:
    - Basic MiniMax (12x fewer nodes investigated at depth 4)
    - MCTS (won 6-1.9 balls on average with 10s time limit)

    Evaluation function uses optimized weights from Simulated Annealing:
    - Material (δ): 100.0
    - Center proximity (σ): -0.878
    - Cohesion (ω): 0.143
    """

    def __init__(self,
                 player: int = 2,
                 board_size: int = 9,
                 search_depth: int = 2,
                 material_weight: float = 100.0,
                 center_proximity_weight: float = -0.878,
                 cohesion_weight: float = 0.143):
        """Initialize the NegaMax agent.

        Args:
            player: The player number (1 for black, 2 for white)
            board_size: Size of the board (5, 7, or 9)
            search_depth: Maximum search depth (paper used depth 2-4)
            material_weight: Weight for remaining balls difference (δ)
            center_proximity_weight: Weight for average proximity to center (σ)
            cohesion_weight: Weight for cohesion (ω)
        """
        self.player = player
        self.opponent = 3 - player
        self.board_size = board_size
        self.search_depth = search_depth

        # Calculate board dimensions
        self.num_positions = {5: 19, 7: 37, 9: 61}[board_size]
        self.radius = {5: 2, 7: 3, 9: 4}[board_size]

        # Store evaluation weights (optimized via Simulated Annealing)
        self.material_weight = material_weight
        self.center_proximity_weight = center_proximity_weight
        self.cohesion_weight = cohesion_weight

        # Precompute distance to center for each position
        self._distance_to_center = self._precompute_distances_to_center()

        # Statistics
        self.nodes_evaluated = 0

    def _precompute_distances_to_center(self) -> np.ndarray:
        """Precompute normalized distance from center for each board position."""
        distances = np.zeros(self.num_positions)

        for i in range(self.num_positions):
            x, y = AbaloneBoard.idx_to_hex(i, radius=self.radius)
            # Hexagonal distance calculation
            dist = max(abs(x), abs(y)) if x * y >= 0 else abs(x) + abs(y)
            # Normalize by radius
            distances[i] = dist / self.radius

        return distances

    def select_action(self, board_state: AbaloneBoard) -> Optional[int]:
        """Select the best action using NegaMax with Alpha-Beta pruning.

        Args:
            board_state: Current board state

        Returns:
            Action index or None if no valid moves
        """
        self.nodes_evaluated = 0

        # Get all valid moves
        valid_moves = self._get_valid_moves(board_state, self.player)

        if not valid_moves:
            return None

        # Order moves by their immediate heuristic value
        ordered_moves = self._order_moves(board_state, valid_moves, self.player)

        best_action = None
        best_value = float('-inf')
        alpha = float('-inf')
        beta = float('inf')

        # Search each move
        for action_idx, front_marble, direction, move_type in ordered_moves:
            # Make the move
            sim_board = board_state.copy()
            success = sim_board.make_move(front_marble, direction, move_type, validate=False)

            if not success:
                continue

            # Evaluate with NegaMax (from opponent's perspective, negated)
            value = -self._negamax(sim_board, self.search_depth - 1, -beta, -alpha,
                                  self.opponent, -1)

            if value > best_value:
                best_value = value
                best_action = action_idx

            alpha = max(alpha, value)

            # Alpha-Beta cutoff
            if alpha >= beta:
                break

        return best_action

    def _negamax(self, board_state: AbaloneBoard, depth: int,
                 alpha: float, beta: float, player: int, color: int) -> float:
        """NegaMax algorithm with Alpha-Beta pruning.

        Args:
            board_state: Current board state
            depth: Remaining search depth
            alpha: Alpha value for pruning
            beta: Beta value for pruning
            player: Current player
            color: 1 for maximizing player, -1 for minimizing

        Returns:
            Evaluation score
        """
        self.nodes_evaluated += 1

        # Terminal condition: max depth reached or game over
        if depth == 0:
            return color * self._evaluate_position(board_state, player)

        # Check if game is over
        if self._is_terminal(board_state):
            # Heavily penalize loss, reward win
            winner = self._get_winner(board_state)
            if winner == player:
                return color * 10000.0
            elif winner == (3 - player):
                return color * -10000.0
            else:
                return 0.0

        # Get valid moves
        valid_moves = self._get_valid_moves(board_state, player)

        if not valid_moves:
            # No valid moves is a loss
            return color * -10000.0

        # Order moves for better pruning
        ordered_moves = self._order_moves(board_state, valid_moves, player)

        value = float('-inf')

        for action_idx, front_marble, direction, move_type in ordered_moves:
            # Make the move
            sim_board = board_state.copy()
            success = sim_board.make_move(front_marble, direction, move_type, validate=False)

            if not success:
                continue

            # Recursive call (switch player and negate)
            value = max(value, -self._negamax(sim_board, depth - 1, -beta, -alpha,
                                             3 - player, -color))

            alpha = max(alpha, value)

            # Alpha-Beta cutoff
            if alpha >= beta:
                break

        return value

    def _order_moves(self, board_state: AbaloneBoard,
                    moves: List[Tuple[int, int, int, int]],
                    player: int) -> List[Tuple[int, int, int, int]]:
        """Order moves by their immediate heuristic value.

        This is crucial for Alpha-Beta pruning efficiency. The paper showed
        that move ordering reduced investigated nodes by 3.5x at depth 4.

        Args:
            board_state: Current board state
            moves: List of (action_idx, front_marble, direction, move_type)
            player: Current player

        Returns:
            Sorted list of moves (best first)
        """
        move_scores = []

        for action_idx, front_marble, direction, move_type in moves:
            # Quick evaluation of this move
            sim_board = board_state.copy()
            success = sim_board.make_move(front_marble, direction, move_type, validate=False)

            if success:
                score = self._evaluate_position(sim_board, player)
                move_scores.append((score, action_idx, front_marble, direction, move_type))

        # Sort by score (highest first)
        move_scores.sort(reverse=True, key=lambda x: x[0])

        # Return without the score
        return [(action_idx, front_marble, direction, move_type)
                for score, action_idx, front_marble, direction, move_type in move_scores]

    def _get_valid_moves(self, board_state: AbaloneBoard,
                        player: int) -> List[Tuple[int, int, int, int]]:
        """Get all valid moves for a player.

        Returns:
            List of (action_idx, front_marble, direction, move_type) tuples
        """
        valid_moves_array = board_state.get_valid_moves(player)
        valid_moves = []

        for front_marble in range(self.num_positions):
            for direction in range(6):
                for move_type in range(7):
                    if valid_moves_array[front_marble, direction, move_type]:
                        action_idx = front_marble * 42 + direction * 7 + move_type
                        valid_moves.append((action_idx, front_marble, direction, move_type))

        return valid_moves

    def _evaluate_position(self, board_state: AbaloneBoard, player: int) -> float:
        """Evaluate board position using the paper's evaluation function.

        h = w1*δ + w2*σ + w3*ω

        Args:
            board_state: Board to evaluate
            player: Player from whose perspective to evaluate

        Returns:
            Evaluation score (higher is better for player)
        """
        state = board_state.get_state(fast_mode=True)
        opponent = 3 - player

        # Get positions of marbles
        my_positions = np.where(state[player] == 1)[0].tolist()
        opponent_positions = np.where(state[opponent] == 1)[0].tolist()

        # 1. δ (delta): Remaining Balls Difference
        my_marbles = len(my_positions)
        opponent_marbles = len(opponent_positions)
        delta = my_marbles - opponent_marbles

        # 2. σ (sigma): Average Proximity to Center Difference
        if my_marbles > 0:
            my_avg_distance = sum(self._distance_to_center[pos] for pos in my_positions) / my_marbles
        else:
            my_avg_distance = 0

        if opponent_marbles > 0:
            opp_avg_distance = sum(self._distance_to_center[pos] for pos in opponent_positions) / opponent_marbles
        else:
            opp_avg_distance = 0

        sigma = opp_avg_distance - my_avg_distance

        # 3. ω (omega): Cohesion
        omega = self._calculate_cohesion(my_positions)

        # Combine heuristics with weights
        evaluation = (self.material_weight * delta +
                     self.center_proximity_weight * sigma +
                     self.cohesion_weight * omega)

        return evaluation

    def _calculate_cohesion(self, positions: List[int]) -> float:
        """Calculate normalized cohesion by counting total neighbors."""
        if not positions:
            return 0.0

        pos_set = set(positions)
        neighbor_count = 0.0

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
                    continue

        # Normalize by number of marbles, divide by 2 (each neighbor counted twice)
        normalized_cohesion = (neighbor_count / 2.0) / max(1, len(positions))

        return normalized_cohesion

    def _is_terminal(self, board_state: AbaloneBoard) -> bool:
        """Check if the game is over."""
        state = board_state.get_state(fast_mode=True)
        player1_marbles = np.count_nonzero(state[1])
        player2_marbles = np.count_nonzero(state[2])

        # Game ends when a player has lost 6 marbles (has 8 or fewer on size-9 board)
        initial_marbles = {5: 6, 7: 9, 9: 14}[self.board_size]
        return (player1_marbles <= initial_marbles - 6) or (player2_marbles <= initial_marbles - 6)

    def _get_winner(self, board_state: AbaloneBoard) -> Optional[int]:
        """Get the winner if game is over."""
        state = board_state.get_state(fast_mode=True)
        player1_marbles = np.count_nonzero(state[1])
        player2_marbles = np.count_nonzero(state[2])

        initial_marbles = {5: 6, 7: 9, 9: 14}[self.board_size]

        if player1_marbles <= initial_marbles - 6:
            return 2
        elif player2_marbles <= initial_marbles - 6:
            return 1
        else:
            return None

    def __str__(self):
        """String representation of the agent."""
        return (f"NegaMaxAgent(depth={self.search_depth}, "
                f"δ={self.material_weight:.3f}, "
                f"σ={self.center_proximity_weight:.3f}, "
                f"ω={self.cohesion_weight:.3f})")
