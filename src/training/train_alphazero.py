"""
Training script for AlphaZero with Abalone.

Run with default parameters:
    python src/training/train_alphazero.py

Run with wandb logging:
    python src/training/train_alphazero.py --wandb

Run with custom parameters:
    python src/training/train_alphazero.py --num_iters 200 --num_eps 50 --num_sims 100

Run with different board size:
    python src/training/train_alphazero.py --board_size 5
"""

import argparse
import torch
import numpy as np
import random
import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))


def set_seed(seed):
    """Set random seed for reproducibility."""
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        # For deterministic behavior (may slow down training)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print(f"Random seed set to: {seed}")

from src.training.alphazero_trainer import AlphaZeroTrainer
from src.models.scalable_alphazero_gnn import create_scalable_alphazero_networks


def train_alphazero(
    board_size=9,
    num_iters=100,
    num_eps=25,
    num_sims=50,
    cpuct=1.0,
    temp_threshold=15,
    update_threshold=0.6,
    arena_compare=40,
    num_iters_history=20,
    max_train_samples=None,
    resample_between_epochs=False,
    max_moves=500,
    lr=0.001,
    batch_size=64,
    epochs=10,
    checkpoint_dir='checkpoints_alphazero',
    load_checkpoint=None,
    clear_history=False,
    use_wandb=False,
    device='auto',
    # GNN architecture parameters
    hidden_dim=512,
    num_layers=3,
    dropout=0.3,
    mlp_layers=1,
    # Exploration parameters
    dirichlet_epsilon=0.25,
    dirichlet_alpha=0.3,
    max_depth=500,
    # Intermediate rewards
    use_intermediate_rewards=False,
    reward_discount=0.99,
    skip_draws=False,
    draw_penalty=0.0,
    resignation_enabled=False,
    resignation_threshold=-0.85,
    # Multi-size training
    board_sizes=None,
    curriculum='progressive',
    num_workers=None,
    seed=None,
):
    """
    Train AlphaZero agent for Abalone.

    Args:
        board_size: Board size (5, 7, or 9)
        num_iters: Number of training iterations
        num_eps: Number of self-play episodes per iteration
        num_sims: Number of MCTS simulations per move
        cpuct: PUCT exploration constant (higher = more exploration)
        temp_threshold: Move number to switch from temp=1 to temp=0
        update_threshold: Win rate threshold to accept new model
        arena_compare: Number of arena games for model comparison
        max_queue_length: Maximum training examples to keep in buffer
        num_iters_history: Number of iterations of examples to keep
        max_moves: Maximum moves per game (prevent infinite games)
        lr: Learning rate for neural network
        batch_size: Training batch size
        epochs: Training epochs per iteration
        checkpoint_dir: Directory to save checkpoints
        clear_history: If True, clear training history after loading checkpoint (useful for transfer learning)
        use_wandb: Enable Weights & Biases logging
        device: Device to train on ('auto', 'cuda', 'mps', or 'cpu')
        hidden_dim: Hidden dimension for GNN
        num_layers: Number of GNN layers
        dropout: Dropout rate
        mlp_layers: Number of MLP layers in each GIN layer
        dirichlet_epsilon: Dirichlet noise weight for exploration
        dirichlet_alpha: Dirichlet noise concentration parameter
        max_depth: Maximum MCTS search depth (prevents infinite recursion)
        num_workers: Number of parallel workers for self-play
        seed: Random seed for reproducibility (None = random)
    """
    # Set random seed for reproducibility
    set_seed(seed)

    print("="*60)
    print("AlphaZero Training for Abalone")
    print("="*60)

    # Calculate board dimensions
    num_positions = {5: 19, 7: 37, 9: 61}[board_size]
    action_dim = num_positions * 6 * 7
    initial_marbles = {5: 7, 7: 11, 9: 14}[board_size]
    win_threshold = {5: 4, 7: 6, 9: 8}[board_size]

    print(f"\nBoard Configuration:")
    print(f"  Size: {board_size}")
    print(f"  Positions: {num_positions}")
    print(f"  Action space: {action_dim}")
    print(f"  Starting marbles: {initial_marbles} per player")
    print(f"  Win condition: Opponent has <{win_threshold} marbles")

    print(f"\nTraining Configuration:")
    print(f"  Iterations: {num_iters}")
    print(f"  Episodes per iteration: {num_eps}")
    print(f"  MCTS simulations per move: {num_sims}")
    print(f"  Arena comparison games: {arena_compare}")
    print(f"  Max moves per game: {max_moves}")
    print(f"  Max train samples: {max_train_samples if max_train_samples else 'All'}")
    print(f"  Parallel workers: {num_workers if num_workers else 'Sequential'}")
    print(f"  Wandb logging: {use_wandb}")

    print(f"\nGNN Architecture:")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Num layers: {num_layers}")
    print(f"  Dropout: {dropout}")
    print(f"  MLP layers: {mlp_layers}")

    print(f"\nHyperparameters:")
    print(f"  Learning rate: {lr}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs per iteration: {epochs}")
    print(f"  CPUCT: {cpuct}")
    print(f"  Temperature threshold: {temp_threshold}")
    print(f"  Update threshold: {update_threshold}")
    print(f"  Dirichlet epsilon: {dirichlet_epsilon}")
    print(f"  Dirichlet alpha: {dirichlet_alpha}")
    print(f"  Use intermediate rewards: {use_intermediate_rewards}")
    if use_intermediate_rewards:
        print(f"  Reward discount (γ): {reward_discount}")
    print("="*60 + "\n")

    # Create checkpoint directory
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    # Device selection
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    # Initialize ScalableAlphaZero GNN network
    print("Initializing ScalableAlphaZero GNN network...")
    state_dim = (9, num_positions)

    policy_net, value_net = create_scalable_alphazero_networks(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        edge_feature_dim=6,
        mlp_layers=mlp_layers,
        device=device
    )

    # Count parameters
    # Note: policy_net and value_net share the same backbone instance
    # The shared_network contains: backbone + policy head + value head
    total_params = sum(p.numel() for p in policy_net.shared_network.parameters())

    # Count individual components
    backbone = policy_net.shared_network.backbone
    backbone_params = sum(p.numel() for p in [
        *backbone.input_projection.parameters(),
        *backbone.gin_layers.parameters(),
        *backbone.layer_norms.parameters(),
        *backbone.fc1.parameters(),
        *backbone.bn1.parameters(),
        *backbone.fc2.parameters(),
        *backbone.bn2.parameters(),
    ])

    policy_head_params = sum(p.numel() for p in [
        *backbone.policy_node_selection.parameters(),
        *backbone.policy_node_action.parameters(),
    ])

    value_head_params = sum(p.numel() for p in backbone.value_head.parameters())

    print(f"Network architecture:")
    print(f"  Shared backbone: {backbone_params:,} parameters")
    print(f"  Policy head: {policy_head_params:,} parameters")
    print(f"  Value head: {value_head_params:,} parameters")
    print(f"  Total: {total_params:,} parameters")
    print()

    # Training configuration
    args = {
        # Board
        'board_size': board_size,

        # Training
        'numIters': num_iters,
        'numEps': num_eps,
        'tempThreshold': temp_threshold,
        'updateThreshold': update_threshold,
        'numItersForTrainExamplesHistory': num_iters_history,
        'max_train_samples': max_train_samples,
        'resample_between_epochs': resample_between_epochs,

        # MCTS
        'numMCTSSims': num_sims,
        'cpuct': cpuct,
        'dirichlet_epsilon': dirichlet_epsilon,
        'dirichlet_alpha': dirichlet_alpha,
        'maxDepth': max_depth,

        # Intermediate rewards
        'use_intermediate_rewards': use_intermediate_rewards,
        'reward_discount': reward_discount,
        'skip_draws': skip_draws,
        'draw_penalty': draw_penalty,
        'resignation_enabled': resignation_enabled,
        'resignation_threshold': resignation_threshold,

        # Multi-size training
        'curriculum': curriculum,

        # Reproducibility
        'seed': seed,

        # Arena
        'arenaCompare': arena_compare,

        # Neural network training
        'lr': lr,
        'batch_size': batch_size,
        'epochs': epochs,

        # Network architecture
        'hidden_dim': hidden_dim,
        'num_layers': num_layers,
        'dropout': dropout,
        'mlp_layers': mlp_layers,

        # Checkpointing
        'checkpoint': str(checkpoint_path),

        # Other
        'maxMoves': max_moves,
    }

    # Initialize trainer
    print("Initializing AlphaZero trainer...")
    trainer = AlphaZeroTrainer(
        network=policy_net,
        args=args,
        use_wandb=use_wandb,
        num_workers=num_workers,
        board_sizes=board_sizes
    )

    # Load checkpoint if specified
    if load_checkpoint:
        checkpoint_file = Path(load_checkpoint)
        if checkpoint_file.is_file():
            success = trainer.loadCheckpoint(str(checkpoint_file.parent), checkpoint_file.name)
            if not success:
                print(f"Warning: Failed to load checkpoint from {load_checkpoint}")
                print("Starting training from scratch...")
            elif clear_history:
                print("Clearing training history as requested...")
                trainer.trainExamplesHistory = []
                trainer.current_iteration = 0
                print(f"Training history cleared. Iteration counter reset. Starting fresh with loaded weights.")
        else:
            print(f"Warning: Checkpoint not found at {load_checkpoint}")
            print("Starting training from scratch...")

    print()
    print("="*60)
    print("Starting AlphaZero Training")
    print("="*60)
    print()

    # Start training
    try:
        trainer.learn()

        print()
        print("="*60)
        print("Training Complete!")
        print("="*60)
        print(f"Final model saved to: {checkpoint_dir}/best.pth.tar")
        print(f"All checkpoints saved in: {checkpoint_dir}/")

    except KeyboardInterrupt:
        print("\n" + "="*60)
        print("Training interrupted by user")
        print("="*60)

        # Save current state
        print("Saving current model state...")
        trainer.saveCheckpoint(folder=trainer.checkpoint_folder, filename='interrupted.pth.tar')
        print(f"Model saved to: {trainer.checkpoint_folder}/interrupted.pth.tar")
        print("You can resume training with --load_checkpoint")

    except Exception as e:
        print("\n" + "="*60)
        print("Training failed with error:")
        print("="*60)
        print(f"{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

        # Try to save current state
        try:
            print("\nAttempting to save current model state...")
            trainer.saveCheckpoint(folder=trainer.checkpoint_folder, filename='error.pth.tar')
            print(f"Model saved to: {trainer.checkpoint_folder}/error.pth.tar")
        except:
            print("Could not save model state")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train AlphaZero agent for Abalone')

    # Board configuration
    parser.add_argument('--board_size', type=int, default=5, choices=[5, 7, 9],
                       help='Board size (5=small, 7=medium, 9=standard) (default: 5)')

    # Training loop parameters
    parser.add_argument('--num_iters', type=int, default=20,
                       help='Number of training iterations (default: 100)')
    parser.add_argument('--num_eps', type=int, default=24,
                       help='Number of self-play episodes per iteration (default: 10)')
    parser.add_argument('--num_sims', type=int, default=250,
                       help='Number of MCTS simulations per move (default: 50)')
    parser.add_argument('--arena_compare', type=int, default=0,
                       help='Number of arena games for model comparison (default: 5)')
    parser.add_argument('--max_moves', type=int, default=350,
                       help='Maximum moves per game (prevent infinite games) (default: 200)')

    # MCTS hyperparameters
    parser.add_argument('--cpuct', type=float, default=1.0,
                       help='PUCT exploration constant (default: 1.0)')
    parser.add_argument('--temp_threshold', type=int, default=15,
                       help='Move number to switch from exploration to exploitation (default: 15)')
    parser.add_argument('--update_threshold', type=float, default=0.6,
                       help='Win rate threshold to accept new model (default: 0.5)')

    # Exploration with Dirichlet noise
    parser.add_argument('--dirichlet_epsilon', type=float, default=0.25,
                       help='Dirichlet noise weight for exploration (0=no noise, 0.25=AlphaGo Zero default)')
    parser.add_argument('--dirichlet_alpha', type=float, default=0.25,
                       help='Dirichlet noise concentration parameter (default: 0.25)')
    parser.add_argument('--max_depth', type=int, default=50,
                       help='Maximum MCTS search depth to prevent infinite recursion (default: 50)')

    # Intermediate rewards
    parser.add_argument('--use_intermediate_rewards', action='store_true',
                       help='Use intermediate rewards (marble eliminations) in addition to terminal outcome')
    parser.add_argument('--reward_discount', type=float, default=0.99,
                       help='Discount factor for intermediate rewards (default: 0.99)')
    parser.add_argument('--skip_draws', action='store_true',
                       help='Skip draw games - do not include them in training data')
    parser.add_argument('--draw_penalty', type=float, default=0.0,
                       help='Penalty for draw/timeout games (e.g., -0.3 means draws get value -0.3 instead of 0)')
    parser.add_argument('--resignation_enabled', action='store_true',
                       help='Enable resignation when value prediction is very negative')
    parser.add_argument('--resignation_threshold', type=float, default=-0.99,
                       help='Resign if value prediction < threshold (default: -0.85)')

    # Multi-size training
    parser.add_argument('--board_sizes', type=int, nargs='+', default=None,
                       help='Board sizes to train on (e.g., 5 7 9). If not specified, uses --board_size only.')
    parser.add_argument('--curriculum', type=str, default='progressive',
                       choices=['progressive', 'equal', 'proportional'],
                       help='Curriculum strategy for multi-size training (default: progressive)')

    # Reproducibility
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility (default: None = random)')

    # Training parameters
    parser.add_argument('--lr', type=float, default=0.0001,
                       help='Learning rate (default: 0.01)')
    parser.add_argument('--batch_size', type=int, default=256,
                       help='Training batch size (default: 256)')
    parser.add_argument('--epochs', type=int, default=5,
                       help='Training epochs per iteration (default: 5)')

    # Buffer parameters (MEMORY OPTIMIZED - reduce data storage)
    parser.add_argument('--num_iters_history', type=int, default=6,
                       help='Number of iterations of examples to keep (default: 10)')
    parser.add_argument('--max_train_samples', type=int, default=32768,
                       help='Max samples per training iteration (default: 32768)')
    parser.add_argument('--resample_between_epochs', action='store_true',
                       help='Resample from buffer between each epoch for better data diversity')

    # GNN architecture
    parser.add_argument('--hidden_dim', type=int, default=256,
                       help='Hidden dimension for GNN (default: 256)')
    parser.add_argument('--num_layers', type=int, default=5,
                       help='Number of GNN layers (default: 3)')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate (default: 0.1)')
    parser.add_argument('--mlp_layers', type=int, default=1, choices=[1, 2],
                       help='Number of MLP layers in each GIN layer (default: 1)')

    # System parameters
    parser.add_argument('--device', type=str, default='auto',
                       help='Device for training (auto, cuda, mps, cpu) (default: auto)')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of parallel workers for self-play (default: None = sequential)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints_alphazero',
                       help='Directory to save checkpoints (default: checkpoints_alphazero)')
    parser.add_argument('--load_checkpoint', type=str, default=None,
                       help='Path to checkpoint file to load')
    parser.add_argument('--clear_history', action='store_true',
                       help='Clear training history after loading checkpoint (useful for transfer learning)')
    parser.add_argument('--wandb', action='store_true',
                       help='Enable Weights & Biases logging')

    args = parser.parse_args()

    # Run training
    train_alphazero(
        board_size=args.board_size,
        num_iters=args.num_iters,
        num_eps=args.num_eps,
        num_sims=args.num_sims,
        cpuct=args.cpuct,
        temp_threshold=args.temp_threshold,
        update_threshold=args.update_threshold,
        arena_compare=args.arena_compare,
        num_iters_history=args.num_iters_history,
        max_train_samples=args.max_train_samples,
        resample_between_epochs=args.resample_between_epochs,
        max_moves=args.max_moves,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        load_checkpoint=args.load_checkpoint,
        clear_history=args.clear_history,
        use_wandb=args.wandb,
        device=args.device,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        mlp_layers=args.mlp_layers,
        dirichlet_epsilon=args.dirichlet_epsilon,
        dirichlet_alpha=args.dirichlet_alpha,
        max_depth=args.max_depth,
        use_intermediate_rewards=args.use_intermediate_rewards,
        reward_discount=args.reward_discount,
        skip_draws=args.skip_draws,
        draw_penalty=args.draw_penalty,
        resignation_enabled=args.resignation_enabled,
        resignation_threshold=args.resignation_threshold,
        board_sizes=args.board_sizes,
        curriculum=args.curriculum,
        num_workers=args.workers,
        seed=args.seed,
    )
