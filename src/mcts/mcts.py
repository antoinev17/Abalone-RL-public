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

        Args:
            canonicalBoard: Board from current player's perspective
            depth: Current recursion depth (for preventing infinite loops)

        Returns:
            float: Value of this state from current player's perspective [-1, 1]
        """
        # Prevent infinite recursion (safety check)
        if depth >= self.max_depth:
            # Hit max depth - return draw value
            return 0

        # Get string representation for hashing
        s = self.game.stringRepresentation(canonicalBoard)

        # Check if terminal state (cached)
        if s not in self.Es:
            self.Es[s] = self.game.getGameEnded(canonicalBoard, 1)
        if self.Es[s] != 0:
            # Terminal state - return game outcome
            return -self.Es[s]  # Negate because we return from opponent's perspective

        # Check if this is a leaf node (not yet visited)
        if s not in self.Ps:
            # Leaf node - expand using neural network
            self.Ps[s], v = self._expand(canonicalBoard)
            return -v  # Negate for current player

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
            return 0

        a = best_act

        # Execute action
        next_s, next_player = self.game.getNextState(canonicalBoard, 1, a)
        next_board = self.game.getCanonicalForm(next_s, next_player)

        # Recursively search with depth tracking
        v = self.search(next_board, depth + 1)

        # Backpropagate
        sa = (s, a)
        if sa in self.Qsa:
            # Update Q-value with running average
            self.Qsa[sa] = (self.Nsa[sa] * self.Qsa[sa] + v) / (self.Nsa[sa] + 1)
            self.Nsa[sa] += 1
        else:
            # First visit
            self.Qsa[sa] = v
            self.Nsa[sa] = 1

        # Update state visit count
        self.Ns[s] = self.Ns.get(s, 0) + 1

        return -v  # Negate because next player's value is negative of current

    def _expand(self, canonicalBoard):
        """
        Expand a leaf node by querying the neural network.

        Args:
            canonicalBoard: Board from current player's perspective

        Returns:
            tuple: (policy_array, value)
                - policy_array: Prior probabilities for each action [action_dim]
                - value: Estimated value of this state [-1, 1]
        """
        import torch
        from src.models.graph_builder import AbaloneGraphBuilder

        # Get board state
        state = canonicalBoard.get_state(fast_mode=True)

        # Convert to graph format for GNN
        # Create graph builder if not cached
        if not hasattr(self, '_graph_builder'):
            self._graph_builder = AbaloneGraphBuilder()

        node_features = self._graph_builder.state_to_graph_features(state)
        edge_index = self._graph_builder.edge_index
        edge_attr = self._graph_builder.edge_features

        # Create graph input dict (network expects [num_nodes, features], not batched)
        graph_input = {
            'node_features': torch.FloatTensor(node_features),  # [61, 6]
            'edge_index': edge_index,  # Already a tensor
            'edge_attr': edge_attr  # Already a tensor
        }

        # Get prediction from network (network is on CPU for fast inference)
        with torch.no_grad():
            # Network returns (policy, value)
            policy, value = self.nnet(graph_input, return_value=True)

            # Convert to numpy
            policy = policy.cpu().numpy()[0]  # Remove batch dimension
            value = value.cpu().numpy()[0][0]  # Remove batch and singleton dimensions

        # Mask invalid moves
        valid_moves = self.game.getValidMoves(canonicalBoard, 1)
        policy = policy * valid_moves  # Zero out invalid moves

        # Renormalize
        policy_sum = np.sum(policy)
        if policy_sum > 0:
            policy = policy / policy_sum
        else:
            # If all moves were masked (shouldn't happen), use uniform
            policy = valid_moves / np.sum(valid_moves)

        return policy, value
