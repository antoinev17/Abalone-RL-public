"""
Monte Carlo Tree Search (MCTS) implementation for AlphaZero.

This implements the PUCT (Predictor + Upper Confidence bounds applied to Trees)
algorithm used in AlphaGo Zero and AlphaZero.

Key features:
- Neural network guides the search via policy and value predictions
- UCB formula balances exploration and exploitation
- Efficient caching of visited states
- Temperature-based action selection

Performance optimizations:
- State hashing for fast lookup
- Vectorized probability calculations
- Minimal memory footprint
"""

import numpy as np
from typing import Tuple

from src.environment.board import AbaloneBoard


class MCTS:
    """
    Monte Carlo Tree Search guided by a neural network.

    The neural network provides:
    - P(s, a): Prior probability for each action (policy)
    - V(s): Value estimate for the current state

    MCTS uses these to build a search tree and find better moves.
    """

    def __init__(self, game, nnet, args):
        """
        Initialize MCTS.

        Args:
            game: Game interface (AbaloneGame instance)
            nnet: Neural network with policy and value prediction
            args: Dictionary with MCTS hyperparameters:
                - numMCTSSims: Number of simulations per move (default: 100)
                - cpuct: Exploration constant for PUCT (default: 1.0)
        """
        self.game = game
        self.nnet = nnet
        self.args = args

        # Hyperparameters
        self.numMCTSSims = args.get('numMCTSSims', 100)
        self.cpuct = args.get('cpuct', 1.0)
        self.max_depth = args.get('maxDepth', 500)  # Maximum search depth

        # Dirichlet noise for exploration (AlphaGo Zero)
        self.dirichlet_epsilon = args.get('dirichlet_epsilon', 0.25)
        self.dirichlet_alpha = args.get('dirichlet_alpha', 0.3)

        # MCTS statistics (indexed by state string representation)
        self.Qsa = {}  # Q-values: state_action -> float
        self.Nsa = {}  # Visit counts: state_action -> int
        self.Ns = {}   # State visit counts: state -> int
        self.Ps = {}   # Prior policy: state -> array[action_dim]

        # Terminal state cache
        self.Es = {}   # End state values: state -> {-1, 0, 1}

        # Valid moves cache
        self.Vs = {}   # Valid moves: state -> array[action_dim]

    def getActionProb(self, canonicalBoard, temp=1):
        """
        Perform MCTS simulations and return action probabilities.

        This is the main entry point for MCTS. It runs numMCTSSims
        simulations starting from the given board, then returns
        visit count-based probabilities.

        Args:
            canonicalBoard: Board from current player's perspective
            temp: Temperature parameter:
                - temp = 0: Deterministic (argmax)
                - temp = 1: Proportional to visit counts
                - temp > 1: More exploration

        Returns:
            np.ndarray: Action probability distribution [action_dim]
        """
        # Run MCTS simulations
        for i in range(self.numMCTSSims):
            self.search(canonicalBoard)

        # Get state string representation
        s = self.game.stringRepresentation(canonicalBoard)

        # Get visit counts for each action
        counts = np.zeros(self.game.getActionSize())
        for a in range(self.game.getActionSize()):
            sa = (s, a)
            if sa in self.Nsa:
                counts[a] = self.Nsa[sa]

        if temp == 0:
            # Deterministic: select most visited action
            bestAs = np.array(np.argwhere(counts == np.max(counts))).flatten()
            bestA = np.random.choice(bestAs)
            probs = np.zeros(len(counts))
            probs[bestA] = 1
            return probs
        else:
            # Proportional to visit counts with temperature
            counts = counts ** (1.0 / temp)
            counts_sum = np.sum(counts)
            if counts_sum > 0:
                probs = counts / counts_sum
            else:
                # No visits - use uniform over valid moves
                valid_moves = self.game.getValidMoves(canonicalBoard, 1)
                probs = valid_moves / np.sum(valid_moves)
            return probs

    def search(self, canonicalBoard, depth=0):
        """
        Recursive MCTS search from the given board state.

        This is the core PUCT algorithm:
        1. Check if state is terminal -> return value
        2. If leaf node -> expand with neural network
        3. Select best action using PUCT formula
        4. Recursively search the resulting state
        5. Backpropagate the value

        CANONICAL FORM AND VALUE SIGNS:
        ---------------------------------
        The canonicalBoard is ALWAYS from the Player 1's perspective.
        - When Black plays: canonicalBoard shows Black=1, White=2
        - When White plays: canonicalBoard shows White=1, Black=2 (colors swapped)

        VALUE NEGATION LOGIC:
        - Network is trained where +1 = Player 1 wins, -1 = Player 1 loses
        - When we recurse to opponent's turn, we get value from OPPONENT's perspective
        - We NEGATE this value because opponent's win is our loss (zero-sum game)
        - Example trace:
            1. Black plays excellent move -> White gets terrible position
            2. White's canonical board (colors swapped) shows terrible position for "Player 1" (White)
            3. Network evaluates White's canonical: v ≈ -1 (losing for White)
            4. We negate: -(-1) = +1 (Black benefits from White's loss)

        This is why we:
        - Always pass player=1 to getNextState (line 210): canonical assumes Player 1
        - Negate v during backpropagation (lines 222, 226): convert opponent value to ours
        - Return -v at the end (line 232): parent needs value from ITS opponent's perspective

        Args:
            canonicalBoard: Board from Player 1's perspective
            depth: Current recursion depth (for preventing infinite loops)

        Returns:
            float: Value of this state from Player 1's perspective [-1, 1]
                   +1 = Player 1 wins, -1 = Player 1, loses, 0 = draw
        """
        # Prevent infinite recursion (safety check)
        if depth >= self.max_depth:
            # Hit max depth - evaluate with neural network instead of assuming draw
            # Returning 0 would send wrong signal (position might be winning/losing)
            # This is consistent with AlphaZero: leaf nodes are evaluated by network
            _, v = self._expand(canonicalBoard)
            return v

        # Get string representation for hashing
        s = self.game.stringRepresentation(canonicalBoard)

        # Check if terminal state (cached)
        if s not in self.Es:
            self.Es[s] = self.game.getGameEnded(canonicalBoard, 1)
        if self.Es[s] != 0:
            # Terminal state - return game outcome from current player's perspective
            # NOTE: getGameEnded already returns from current player's perspective,
            # so we DON'T negate here (unlike child nodes in recursion)
            return self.Es[s]

        # Check if this is a leaf node (not yet visited)
        if s not in self.Ps:
            # Leaf node - expand using neural network
            self.Ps[s], v = self._expand(canonicalBoard)

            # Cache valid moves (needed for Dirichlet noise)
            if s not in self.Vs:
                self.Vs[s] = self.game.getValidMoves(canonicalBoard, 1)

            # Add Dirichlet noise at root for exploration (AlphaGo Zero)
            if depth == 0 and self.dirichlet_epsilon > 0:
                self._add_dirichlet_noise(s)

            # Network returns value from current player's perspective, return it directly
            return v

        # Get valid moves
        if s not in self.Vs:
            self.Vs[s] = self.game.getValidMoves(canonicalBoard, 1)
        valid_moves = self.Vs[s]

        # Pick action with highest PUCT value
        cur_best = -float('inf')
        best_act = -1

        # Get state visit count (initialize if first time)
        ns = self.Ns.get(s, 0)

        # PUCT formula: Q(s,a) + cpuct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
        for a in range(self.game.getActionSize()):
            if valid_moves[a]:
                sa = (s, a)
                if sa in self.Qsa:
                    # UCB score
                    u = self.Qsa[sa] + self.cpuct * self.Ps[s][a] * np.sqrt(ns) / (1 + self.Nsa[sa])
                else:
                    # Unvisited action - use prior only
                    u = self.cpuct * self.Ps[s][a] * np.sqrt(ns + 1e-8)

                if u > cur_best:
                    cur_best = u
                    best_act = a

        # Safety check: if no valid action found, this is an error state
        if best_act == -1:
            # No valid moves available - treat as draw
            print("Warning: No valid action found in MCTS search; treating as draw.")
            return 0

        a = best_act

        # Execute action from current player's perspective (always player=1 in canonical form)
        next_s, next_player = self.game.getNextState(canonicalBoard, 1, a)

        # Convert next state to canonical form (from opponent's perspective as Player 1)
        # If we were Black, next_player=-1 (White), so canonical swaps colors
        # If we were White, next_player=-1 (Black), so canonical swaps colors back
        next_board = self.game.getCanonicalForm(next_s, next_player)

        # Recursively search opponent's position
        # v will be from OPPONENT's perspective (opponent is "Player 1" in their canonical)
        v = self.search(next_board, depth + 1)

        # Backpropagate and update Q-values
        # CRITICAL: v is opponent's value, we need to negate it to get OUR value
        # Why? Zero-sum game: opponent's +1 (win) = our -1 (loss)
        # Example: if opponent evaluates their position as v=-0.8 (losing),
        #          then our position value is -(-0.8)=+0.8 (winning)
        sa = (s, a)
        if sa in self.Qsa:
            # Update Q-value with running average: Q_new = (N*Q_old + new_value) / (N+1)
            # We store -v because Q(s,a) must represent value from CURRENT player's perspective
            self.Qsa[sa] = (self.Nsa[sa] * self.Qsa[sa] + (-v)) / (self.Nsa[sa] + 1)
            self.Nsa[sa] += 1
        else:
            # First visit to this (state, action) pair
            # Store -v to convert opponent's value to current player's value
            self.Qsa[sa] = -v
            self.Nsa[sa] = 1

        # Update state visit count
        self.Ns[s] = self.Ns.get(s, 0) + 1

        # Return negated value to parent (parent is our opponent, needs value from their perspective)
        # This maintains the invariant: each level returns value from CURRENT player's perspective
        return -v

    def _expand(self, canonicalBoard):
        """
        Expand a leaf node by querying the neural network.

        Following AlphaGo Zero: applies a random symmetry transformation before
        network evaluation to average over different orientations and add diversity.

        Args:
            canonicalBoard: Board from current player's perspective

        Returns:
            tuple: (policy_array, value)
                - policy_array: Prior probabilities for each action [action_dim]
                - value: Estimated value of this state [-1, 1]
        """
        import torch
        from src.models.graph_builder import AbaloneGraphBuilder
        from src.environment.symmetry_geometric import GeometricSymmetry

        # Get board state (raw board array for symmetry transformation)
        board_array = canonicalBoard._board.copy()

        # Apply random symmetry transformation (AlphaGo Zero approach)
        # Symmetry ID: 0-5 = rotations, 6-11 = reflection + rotation
        if not hasattr(self, '_symmetry'):
            self._symmetry = GeometricSymmetry(board_size=canonicalBoard.size)

        symmetry_id = np.random.randint(0, 12)

        # Transform board array (we use dummy action 0, only care about board transformation)
        transformed_board_array, _ = self._symmetry.apply_symmetry(board_array, 0, symmetry_id)

        # Convert transformed board to state format for network
        
        transformed_board = AbaloneBoard(size=canonicalBoard.size)
        transformed_board._board = transformed_board_array
        transformed_state = transformed_board.get_state(fast_mode=True)

        # Convert to graph format for GNN with global node
        # Create graph builder if not cached
        if not hasattr(self, '_graph_builder'):
            self._graph_builder = AbaloneGraphBuilder(board_size=canonicalBoard.size)

        # Use global node format for ScalableAlphaZero
        graph_data = self._graph_builder.state_to_graph_with_global_node(transformed_state)

        # Convert numpy arrays to tensors
        graph_input = {
            'node_features': torch.FloatTensor(graph_data['node_features']),
            'edge_index': graph_data['edge_index'],  # Already a tensor
            'edge_attr': graph_data['edge_attr']  # Already a tensor
        }

        # Get prediction from network (network is on CPU for fast inference)
        with torch.no_grad():
            # Network returns (policy, value)
            policy, value = self.nnet(graph_input, return_value=True)

            # Convert to numpy
            policy = policy.cpu().numpy()[0]  # Remove batch dimension
            value = value.cpu().numpy()[0][0]  # Remove batch and singleton dimensions

        # Transform policy back to original orientation
        # For each action in transformed space, map it back to original space
        # Inverse symmetry:
        #   - Rotation k → Rotation (6-k) mod 6
        #   - Reflection + Rotation k → Reflection is self-inverse, so inverse is the same
        if symmetry_id < 6:
            # Pure rotation k → inverse is rotation (6-k) mod 6
            inverse_symmetry_id = (6 - symmetry_id) % 6
        else:
            # Reflection + rotation k → reflection is self-inverse
            # So inverse of (reflect then rotate k) is (rotate -k then reflect)
            # Which is the same as the original symmetry
            inverse_symmetry_id = symmetry_id

        # Use pre-computed action transformation table for fast vectorized lookup
        action_transform = self._symmetry.action_tables[inverse_symmetry_id]

        # Vectorized transformation: for each transformed action, map to original action
        # Find non-zero policy entries
        nonzero_mask = policy > 0
        transformed_actions = np.where(nonzero_mask)[0]

        # Map to original actions
        original_actions = action_transform[transformed_actions]

        # Build original policy (only for valid mappings)
        original_policy = np.zeros_like(policy)
        valid_mappings = original_actions != -1
        original_policy[original_actions[valid_mappings]] = policy[transformed_actions[valid_mappings]]

        # Mask invalid moves
        valid_moves = self.game.getValidMoves(canonicalBoard, 1)
        original_policy = original_policy * valid_moves  # Zero out invalid moves

        # Renormalize
        policy_sum = np.sum(original_policy)
        if policy_sum > 0:
            original_policy = original_policy / policy_sum
        else:
            # If all moves were masked (shouldn't happen), use uniform over valid moves
            valid_sum = np.sum(valid_moves)
            if valid_sum > 0:
                original_policy = valid_moves / valid_sum
            else:
                # No valid moves at all - this is a terminal state that wasn't caught
                # Return uniform distribution (will be ignored anyway since game should end)
                original_policy = np.ones_like(valid_moves) / len(valid_moves)

        return original_policy, value

    def _add_dirichlet_noise(self, s):
        """
        Add Dirichlet noise to root node priors for exploration.

        This is the key exploration mechanism from AlphaGo Zero.
        Only applied at the root of the search tree (during self-play).

        Formula: P'(a) = (1 - ε) * P(a) + ε * η_a
        where η ~ Dir(α) is Dirichlet noise

        Args:
            s: State string representation (root state)
        """
        # Get valid actions
        valid_moves = self.Vs.get(s)
        if valid_moves is None:
            return  # No valid moves cached yet

        # Count valid actions
        valid_actions = np.where(valid_moves == 1)[0]
        num_valid = len(valid_actions)

        if num_valid == 0:
            return  # No valid actions

        # Generate Dirichlet noise for valid actions
        noise = np.random.dirichlet([self.dirichlet_alpha] * num_valid)

        # Apply noise to priors: P' = (1-ε)*P + ε*noise
        priors = self.Ps[s].copy()
        for i, action in enumerate(valid_actions):
            priors[action] = (1 - self.dirichlet_epsilon) * priors[action] + \
                            self.dirichlet_epsilon * noise[i]

        # Renormalize to ensure valid probability distribution
        prior_sum = np.sum(priors)
        if prior_sum > 0:
            priors = priors / prior_sum

        self.Ps[s] = priors
