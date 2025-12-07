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

    Evaluation function uses empirically tuned weights from the paper:
    - Material (δ): 100.0 - difference in marble count
    - Center proximity (σ): 0.878 - reward for being closer to center than opponent
    - Cohesion (ω): 0.143 - reward for grouped marbles

    The σ (sigma) calculation: opp_avg_distance - my_avg_distance
    Positive when opponent is farther from center, so positive weight rewards this.
    """

    def __init__(self,
                 player: int = 2,
                 board_size: int = 9,
                 search_depth: int = 2,
                 material_weight: float = 100.0,
                 center_proximity_weight: float = 0.878,
                 cohesion_weight: float = 0.143):
        """Initialize the NegaMax agent.

        Args:
            player: The player number (1 for black, 2 for white)
            board_size: Size of the board (5, 7, or 9)
            search_depth: Maximum search depth (paper used depth 2-4)
            material_weight: Weight for remaining balls difference (δ)
                Default 100.0 from paper - heavily rewards capturing opponent marbles
            center_proximity_weight: Weight for average proximity to center (σ)
                Default 0.878 from paper - rewards being closer to center than opponent
            cohesion_weight: Weight for cohesion (ω)
                Default 0.143 from paper - rewards keeping marbles grouped together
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

    def select_action(self, board_state: AbaloneBoard, debug: bool = False) -> Optional[int]:
        """Select the best action using NegaMax with Alpha-Beta pruning.

        Args:
            board_state: Current board state
            debug: If True, print detailed decision trace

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

        if debug:
            print(f"\n{'='*70}")
            print(f"NegaMax Decision Trace - Player {self.player}, Depth {self.search_depth}")
            print(f"{'='*70}")
            print(f"Total valid moves: {len(valid_moves)}")
            print(f"Evaluating moves from positions:")
            positions_with_moves = set(front for _, front, _, _ in valid_moves)
            print(f"  Positions: {sorted(positions_with_moves)}")
            print()

        best_action = None
        best_value = float('-inf')
        alpha = float('-inf')
        beta = float('inf')

        move_evaluations = []

        # Search each move
        for action_idx, front_marble, direction, move_type in ordered_moves:
            # Make move and get undo record
            move_record = board_state.make_move_reversible(front_marble, direction, move_type)

            if move_record is None:
                if debug:
                    print(f"Move {action_idx} (front={front_marble}, dir={direction}, type={move_type}) - INVALID")
                continue

            # Evaluate with NegaMax (from opponent's perspective, negated)
            value = -self._negamax(board_state, self.search_depth - 1, -beta, -alpha,
                                  self.opponent, -1)

            # Restore state after evaluation
            board_state.unmake_move(move_record)

            move_evaluations.append((action_idx, front_marble, direction, move_type, value))

            if debug:
                marker = ""
                if value > best_value:
                    marker = " <- NEW BEST"
                print(f"Action {action_idx:3d} (front={front_marble:2d}, dir={direction}, type={move_type}) = {value:7.4f}{marker}")

            if value > best_value:
                best_value = value
                best_action = action_idx

            alpha = max(alpha, value)

            # Alpha-Beta cutoff
            if alpha >= beta:
                if debug:
                    print(f"  [Alpha-Beta cutoff: α={alpha:.4f} >= β={beta:.4f}]")
                break

        if debug:
            print()
            print(f"{'='*70}")
            print(f"FINAL DECISION: Action {best_action} with value {best_value:.4f}")
            if best_action is not None:
                front = best_action // 42
                direction = (best_action % 42) // 7
                move_type = best_action % 7
                print(f"  Decoded: front={front}, direction={direction}, move_type={move_type}")
            print(f"Nodes evaluated: {self.nodes_evaluated}")
            print(f"{'='*70}\n")

            # Show top 10 moves
            move_evaluations.sort(key=lambda x: x[4], reverse=True)
            print("Top 10 moves by evaluation:")
            for i, (act_idx, front, dir_, type_, val) in enumerate(move_evaluations[:10], 1):
                print(f"  {i:2d}. Action {act_idx:3d} (front={front:2d}, dir={dir_}, type={type_}) = {val:7.4f}")
            print()

        return best_action

    def _negamax(self, board_state: AbaloneBoard, depth: int,
                 alpha: float, beta: float, player: int, color: int) -> float:
        """NegaMax algorithm with Alpha-Beta pruning.

        The evaluation is always from self.player's perspective (the root player).
        The 'color' parameter tracks sign flipping through the tree:
        - color=1 when it's self.player's turn (maximize)
        - color=-1 when it's opponent's turn (minimize, but we negate to maximize)

        Args:
            board_state: Current board state
            depth: Remaining search depth
            alpha: Alpha value for pruning
            beta: Beta value for pruning
            player: Current player making the move
            color: 1 for self.player's turn, -1 for opponent's turn

        Returns:
            Evaluation score from self.player's perspective, sign-adjusted by color
        """
        self.nodes_evaluated += 1

        # Terminal condition: max depth reached or game over
        if depth == 0:
            # Always evaluate from self.player's (root player's) perspective
            # color adjusts the sign based on whose turn it is
            return color * self._evaluate_position(board_state, self.player)

        # Check if game is over
        if self._is_terminal(board_state):
            # Evaluate terminal states from self.player's perspective
            winner = self._get_winner(board_state)
            if winner == self.player:
                return color * 10000.0  # Root player wins
            elif winner == self.opponent:
                return color * -10000.0  # Root player loses
            else:
                return 0.0  # Draw

        # Get valid moves
        valid_moves = self._get_valid_moves(board_state, player)

        if not valid_moves:
            # No valid moves - current player loses
            # From self.player's perspective: good if opponent has no moves, bad if we have no moves
            if player == self.player:
                return color * -10000.0  # We lose
            else:
                return color * 10000.0  # Opponent loses, we win

        # Order moves for better pruning
        ordered_moves = self._order_moves(board_state, valid_moves, player)

        value = float('-inf')

        for action_idx, front_marble, direction, move_type in ordered_moves:
            # Make move and get undo record
            move_record = board_state.make_move_reversible(front_marble, direction, move_type)

            if move_record is None:
                continue

            # Recursive call (switch player and negate)
            value = max(value, -self._negamax(board_state, depth - 1, -beta, -alpha,
                                             3 - player, -color))

            # Restore state after recursive evaluation
            board_state.unmake_move(move_record)

            alpha = max(alpha, value)

            # Alpha-Beta cutoff
            if alpha >= beta:
                break

        return value

    def _order_moves(self, board_state: AbaloneBoard,
                    moves: List[Tuple[int, int, int, int]],
                    player: int) -> List[Tuple[int, int, int, int]]:
        """Order moves using fast heuristics (no board copy/evaluation needed).

        For now, just return moves in original order (no sorting overhead).
        Even without ordering, alpha-beta pruning still works.

        Args:
            board_state: Current board state
            moves: List of (action_idx, front_marble, direction, move_type)
            player: Current player

        Returns:
            List of moves (unordered for now)
        """
        return moves

    def _get_valid_moves(self, board_state: AbaloneBoard,
                        player: int) -> List[Tuple[int, int, int, int]]:
        """Get all valid moves for a player.

        Uses numpy's argwhere for efficient extraction of valid move indices
        from the board's optimized JIT-compiled valid moves array.

        Returns:
            List of (action_idx, front_marble, direction, move_type) tuples
        """
        valid_moves_array = board_state.get_valid_moves(player)

        # Use numpy to efficiently find all True indices
        valid_indices = np.argwhere(valid_moves_array)

        # Convert to list of tuples with action_idx (convert to int for compatibility)
        valid_moves = [
            (int(front_marble * 42 + direction * 7 + move_type),
             int(front_marble), int(direction), int(move_type))
            for front_marble, direction, move_type in valid_indices
        ]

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

        # Paper: "difference between total distances to center of friendly and enemy balls"
        sigma = opp_avg_distance - my_avg_distance

        # 3. ω (omega): Cohesion
        omega = self._calculate_cohesion(my_positions, board_state._neighbors)

        # Combine heuristics with weights
        evaluation = (self.material_weight * delta +
                     self.center_proximity_weight * sigma +
                     self.cohesion_weight * omega)

        return evaluation

    def _calculate_cohesion(self, positions: List[int], neighbors: np.ndarray) -> float:
        """Calculate normalized cohesion using pre-computed neighbor array.

        Args:
            positions: List of marble positions
            neighbors: Pre-computed neighbor array from board

        Returns:
            Normalized cohesion score
        """
        if not positions:
            return 0.0

        pos_set = set(positions)
        neighbor_count = 0.0

        # Use pre-computed neighbors (much faster than hex conversions)
        for pos in positions:
            for neighbor_idx in neighbors[pos]:
                if neighbor_idx != -1 and neighbor_idx in pos_set:
                    neighbor_count += 1.0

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
