"""
Lightweight inference wrapper for AlphaZero Abalone agent.

Provides a simple interface for web deployment:
- Load model checkpoint once at startup
- Get AI move for a given board state
- Get valid moves for display
"""

import sys
import os
import numpy as np
import torch

# Add project root to path for imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.environment.board import AbaloneBoard
from src.mcts.abalone_game import AbaloneGame
from src.mcts.mcts import MCTS
from src.models.scalable_alphazero_gnn import ScalableAlphaZeroGNN


class AbaloneInference:
    """
    Inference engine for AlphaZero Abalone agent.

    Loads model once and provides methods for move calculation.
    Thread-safe for concurrent requests (MCTS creates new tree each call).
    """

    def __init__(self, checkpoint_path: str, board_size: int = 9,
                 mcts_sims: int = 50, device: str = 'cpu'):
        """
        Initialize inference engine.

        Args:
            checkpoint_path: Path to model checkpoint (.pth.tar)
            board_size: Board size (5, 7, or 9)
            mcts_sims: Number of MCTS simulations per move
            device: 'cpu' or 'cuda'
        """
        self.board_size = board_size
        self.device = device
        self.mcts_sims = mcts_sims

        # Initialize game interface
        self.game = AbaloneGame(board_size=board_size)

        # Load model
        self.model = self._load_model(checkpoint_path)

        # MCTS configuration (inference mode - no exploration noise)
        self.mcts_args = {
            'numMCTSSims': mcts_sims,
            'cpuct': 1.0,
            'dirichlet_epsilon': 0.0,  # No noise during inference
            'dirichlet_alpha': 0.25,
            'maxDepth': 100,
        }

        print(f"AlphaZero inference engine initialized:")
        print(f"  Board size: {board_size}")
        print(f"  MCTS simulations: {mcts_sims}")
        print(f"  Device: {device}")

    def _load_model(self, checkpoint_path: str) -> ScalableAlphaZeroGNN:
        """Load model from checkpoint."""
        print(f"Loading model from {checkpoint_path}...")

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        # Extract model config from checkpoint args (or fall back to model_config for compatibility)
        checkpoint_args = checkpoint.get('args', checkpoint.get('model_config', {}))

        hidden_dim = checkpoint_args.get('hidden_dim', 256)
        # Note: checkpoint uses 'num_layers' but model uses 'num_gin_layers'
        num_gin_layers = checkpoint_args.get('num_layers', checkpoint_args.get('num_gin_layers', 3))
        mlp_layers = checkpoint_args.get('mlp_layers', 1)
        dropout = checkpoint_args.get('dropout', 0.1)

        print(f"  Architecture from checkpoint:")
        print(f"    hidden_dim={hidden_dim}, num_gin_layers={num_gin_layers}, mlp_layers={mlp_layers}, dropout={dropout}")

        # Create model with architecture matching checkpoint
        model = ScalableAlphaZeroGNN(
            hidden_dim=hidden_dim,
            num_gin_layers=num_gin_layers,
            mlp_layers=mlp_layers,
            dropout=dropout,
        )

        # Load weights
        if 'shared_network_state_dict' in checkpoint:
            state_dict = checkpoint['shared_network_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            # Try loading directly (might be just the state dict)
            state_dict = checkpoint

        # Strip 'backbone.' prefix if present (from wrapper class)
        if any(k.startswith('backbone.') for k in state_dict.keys()):
            state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
            print("  Stripped 'backbone.' prefix from state dict keys")

        model.load_state_dict(state_dict)

        model.to(self.device)
        model.eval()

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"  Model loaded: {num_params:,} parameters")

        return model

    def get_ai_move(self, board_state: np.ndarray, current_player: int,
                    temperature: float = 0.0, num_sims: int = None) -> dict:
        """
        Get AI's move for the given board state.

        Args:
            board_state: Flat numpy array of board (61 elements for size 9)
                        Values: 0=empty, 1=black, 2=white
            current_player: Current player (1=black, 2=white)
            temperature: MCTS temperature (0=deterministic, >0=exploration)
            num_sims: Number of MCTS simulations (overrides default if provided)

        Returns:
            dict with:
                - action: int, the action index
                - front_marble: int, marble position
                - direction: int, move direction (0-5)
                - move_type: int, move type (0-6)
                - policy: list, probability distribution over actions
                - value: float, position evaluation
        """
        # Create board from state
        board = AbaloneBoard(size=self.board_size)
        board._board = np.array(board_state, dtype=np.int8)

        # Get canonical form (always from current player's perspective)
        canonical_board = self.game.getCanonicalForm(board, current_player)

        # Create MCTS args with custom num_sims if provided
        mcts_args = self.mcts_args.copy()
        if num_sims is not None:
            mcts_args['numMCTSSims'] = num_sims
            print(f"Using custom num_sims: {num_sims}")

        # Create fresh MCTS tree for this search
        mcts = MCTS(self.game, self.model, mcts_args)

        # Get action probabilities
        with torch.no_grad():
            probs = mcts.getActionProb(canonical_board, temp=temperature)

        # Select action
        if temperature == 0:
            action = int(np.argmax(probs))
        else:
            action = int(np.random.choice(len(probs), p=probs))

        # Decode action
        front_marble = action // 42
        remainder = action % 42
        direction = remainder // 7
        move_type = remainder % 7

        # Get value estimate from MCTS root
        s = self.game.stringRepresentation(canonical_board)
        value = 0.0
        if s in mcts.Qsa:
            # Average Q-value from visited actions
            values = [mcts.Qsa.get((s, a), 0) for a in range(len(probs)) if probs[a] > 0]
            if values:
                value = float(np.mean(values))

        return {
            'action': action,
            'front_marble': front_marble,
            'direction': direction,
            'move_type': move_type,
            'policy': probs.tolist(),
            'value': value,
        }

    def get_valid_moves(self, board_state: np.ndarray, current_player: int) -> dict:
        """
        Get valid moves for the current player.

        Args:
            board_state: Flat numpy array of board
            current_player: Current player (1=black, 2=white)

        Returns:
            dict with:
                - valid_actions: list of valid action indices
                - valid_moves: list of decoded moves (front, dir, type)
        """
        board = AbaloneBoard(size=self.board_size)
        board._board = np.array(board_state, dtype=np.int8)

        valid_mask = self.game.getValidMoves(board, current_player)
        valid_actions = np.where(valid_mask)[0].tolist()

        # Decode moves
        valid_moves = []
        for action in valid_actions:
            front = action // 42
            remainder = action % 42
            direction = remainder // 7
            move_type = remainder % 7
            valid_moves.append({
                'action': action,
                'front_marble': front,
                'direction': direction,
                'move_type': move_type,
            })

        return {
            'valid_actions': valid_actions,
            'valid_moves': valid_moves,
            'count': len(valid_actions),
        }

    def apply_move(self, board_state: np.ndarray, action: int,
                   current_player: int) -> dict:
        """
        Apply a move and return the new board state.

        Args:
            board_state: Flat numpy array of board
            action: Action index to apply
            current_player: Current player (1=black, 2=white)

        Returns:
            dict with:
                - board_state: new board state as list
                - next_player: next player (1 or 2)
                - game_over: bool
                - winner: int or None
        """
        board = AbaloneBoard(size=self.board_size)
        board._board = np.array(board_state, dtype=np.int8)

        # Apply move
        new_board, next_player = self.game.getNextState(board, current_player, action)

        # Check game end
        game_ended = self.game.getGameEnded(new_board, next_player)

        winner = None
        game_over = False
        if game_ended != 0:
            game_over = True
            # game_ended is from next_player perspective
            # +1 means next_player wins, -1 means next_player loses
            winner = next_player if game_ended == 1 else (3 - next_player)

        return {
            'board_state': new_board._board.tolist(),
            'next_player': next_player,
            'game_over': game_over,
            'winner': winner,
        }

    def get_initial_board(self) -> dict:
        """
        Get initial board state.

        Returns:
            dict with:
                - board_state: initial board as list
                - current_player: starting player (always 1=black)
        """
        board = self.game.getInitBoard()
        return {
            'board_state': board._board.tolist(),
            'current_player': 1,  # Black always starts
        }


# Global inference engine (loaded once at startup)
_engine = None


def get_engine() -> AbaloneInference:
    """Get or create the global inference engine."""
    global _engine
    if _engine is None:
        # Default checkpoint path (can be overridden by environment variable)
        checkpoint_path = os.environ.get(
            'CHECKPOINT_PATH',
            os.path.join(PROJECT_ROOT, 'checkpoints_alphazero', 'best.pth.tar')
        )
        board_size = int(os.environ.get('BOARD_SIZE', '9'))
        mcts_sims = int(os.environ.get('MCTS_SIMS', '50'))

        _engine = AbaloneInference(
            checkpoint_path=checkpoint_path,
            board_size=board_size,
            mcts_sims=mcts_sims,
            device='cpu',
        )
    return _engine
