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
    num_iters_history=20,
    max_train_samples=None,
    max_moves=500,
    lr=0.001,
    weight_decay=1e-4,
    batch_size=64,
    epochs=10,
    min_coverage_ratio=1.0,
    batch_log_frequency=50,
    # Learning rate scheduling
    use_lr_scheduler=True,
    lr_decay_milestones=None,
    lr_decay_factor=0.1,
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
    early_termination_threshold=2,
    # Multi-size training
    board_sizes=None,
    curriculum='progressive',
    num_workers=None,
    seed=None,
    # Evaluation
    eval_frequency=10,
    negamax_eval_games=20,
    negamax_depth=3,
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
    print(f"  Max moves per game: {max_moves}")
    print(f"  Max train samples: {max_train_samples if max_train_samples else 'All'}")
    print(f"  Parallel workers: {num_workers if num_workers else 'Sequential'}")
    print(f"  Wandb logging: {use_wandb}")
    print(f"  Eval frequency: every {eval_frequency} iterations")

    print(f"\nGNN Architecture:")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Num layers: {num_layers}")
    print(f"  Dropout: {dropout}")
    print(f"  MLP layers: {mlp_layers}")

    print(f"\nHyperparameters:")
    print(f"  Learning rate: {lr}")
    if use_lr_scheduler:
        if lr_decay_milestones:
            print(f"  LR scheduler: Step decay at iterations {lr_decay_milestones} (factor={lr_decay_factor})")
        else:
            milestone_percents = [25, 50, 75]
            milestone_iters = [int(num_iters * p / 100) for p in milestone_percents]
            print(f"  LR scheduler: Step decay at 25%, 50%, 75% ({milestone_iters}) (factor={lr_decay_factor})")
    else:
        print(f"  LR scheduler: Disabled (constant LR)")
    print(f"  Weight decay (L2): {weight_decay}")
    print(f"  Batch size: {batch_size}")
    print(f"  Base epochs per iteration: {epochs}")
    print(f"  Min coverage ratio: {min_coverage_ratio}x (epochs auto-adjust)")
    print(f"  Batch log frequency: {batch_log_frequency} (wandb)")
    print(f"  CPUCT: {cpuct}")
    print(f"  Temperature threshold: {temp_threshold}")
    print(f"  Dirichlet epsilon: {dirichlet_epsilon}")
    print(f"  Dirichlet alpha: {dirichlet_alpha}")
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
        'numItersForTrainExamplesHistory': num_iters_history,
        'max_train_samples': max_train_samples,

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
        'early_termination_threshold': early_termination_threshold,

        # Multi-size training
        'curriculum': curriculum,

        # Reproducibility
        'seed': seed,

        # Neural network training
        'lr': lr,
        'weight_decay': weight_decay,
        'batch_size': batch_size,
        'epochs': epochs,
        'min_coverage_ratio': min_coverage_ratio,
        'batch_log_frequency': batch_log_frequency,

        # Learning rate scheduling
        'use_lr_scheduler': use_lr_scheduler,
        'lr_decay_milestones': lr_decay_milestones,
        'lr_decay_factor': lr_decay_factor,

        # Network architecture
        'hidden_dim': hidden_dim,
        'num_layers': num_layers,
        'dropout': dropout,
        'mlp_layers': mlp_layers,

        # Checkpointing
        'checkpoint': str(checkpoint_path),

        # Evaluation
        'eval_frequency': eval_frequency,
        'negamax_eval_games': negamax_eval_games,
        'negamax_depth': negamax_depth,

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
    parser.add_argument('--max_moves', type=int, default=350,
                       help='Maximum moves per game (prevent infinite games) (default: 200)')

    # MCTS hyperparameters
    parser.add_argument('--cpuct', type=float, default=1.0,
                       help='PUCT exploration constant (default: 1.0)')
    parser.add_argument('--temp_threshold', type=int, default=15,
                       help='Move number to switch from exploration to exploitation (default: 15)')

    # Exploration with Dirichlet noise
    parser.add_argument('--dirichlet_epsilon', type=float, default=0.25,
                       help='Dirichlet noise weight for exploration (0=no noise, 0.25=AlphaGo Zero default)')
    parser.add_argument('--dirichlet_alpha', type=float, default=0.25,
                       help='Dirichlet noise concentration parameter (default: 0.25)')
    parser.add_argument('--max_depth', type=int, default=50,
                       help='Maximum MCTS search depth to prevent infinite recursion (default: 50)')

    parser.add_argument('--skip_draws', action='store_true',
                       help='Skip draw games - do not include them in training data')
    parser.add_argument('--draw_penalty', type=float, default=0.0,
                       help='Penalty for draw/timeout games (e.g., -0.3 means draws get value -0.3 instead of 0)')
    parser.add_argument('--resignation_enabled', action='store_true',
                       help='Enable resignation when value prediction is very negative')
    parser.add_argument('--resignation_threshold', type=float, default=-0.99,
                       help='Resign if value prediction < threshold (default: -0.85)')
    parser.add_argument('--early_termination_threshold', type=int, default=2,
                       help='Stop all workers after N timeouts when workers >= episodes (default: 2)')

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
                       help='Learning rate (default: 0.0001)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='L2 regularization weight decay (default: 1e-4, AlphaGo Zero value)')
    parser.add_argument('--batch_size', type=int, default=256,
                       help='Training batch size (default: 256)')
    parser.add_argument('--epochs', type=int, default=5,
                       help='Base training epochs per iteration (default: 5, auto-adjusts for coverage)')
    parser.add_argument('--min_coverage_ratio', type=float, default=0.4,
                       help='Minimum buffer coverage ratio (default: 0.4 = see 40% of buffer once)')

    # Buffer parameters (MEMORY OPTIMIZED - reduce data storage)
    parser.add_argument('--num_iters_history', type=int, default=5,
                       help='Number of iterations of examples to keep (default: 10)')
    parser.add_argument('--max_train_samples', type=int, default=32768,
                       help='Max samples per training iteration (default: 32768)')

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

    # Evaluation parameters
    parser.add_argument('--eval_frequency', type=int, default=10,
                       help='Evaluate vs NegaMax and save checkpoint every N iterations (default: 10)')
    parser.add_argument('--negamax_eval_games', type=int, default=20,
                       help='Number of games to play vs NegaMax during evaluation (default: 20)')
    parser.add_argument('--negamax_depth', type=int, default=3,
                       help='Search depth for NegaMax opponent during evaluation (default: 3)')

    # Logging parameters
    parser.add_argument('--batch_log_frequency', type=int, default=50,
                       help='Log to wandb every N batches (always logs first and last batch) (default: 50)')

    # Learning rate scheduling parameters
    parser.add_argument('--no_lr_scheduler', action='store_true',
                       help='Disable learning rate scheduler (use constant LR)')
    parser.add_argument('--lr_decay_milestones', type=int, nargs='+', default=None,
                       help='Iterations at which to decay LR (e.g., 25 50 75). If not specified, uses 25%%, 50%%, 75%% of total iterations.')
    parser.add_argument('--lr_decay_factor', type=float, default=0.1,
                       help='Factor to multiply LR by at each milestone (default: 0.1 = 10x reduction, AlphaZero default)')

    args = parser.parse_args()

    # Run training
    train_alphazero(
        board_size=args.board_size,
        num_iters=args.num_iters,
        num_eps=args.num_eps,
        num_sims=args.num_sims,
        cpuct=args.cpuct,
        temp_threshold=args.temp_threshold,
        num_iters_history=args.num_iters_history,
        max_train_samples=args.max_train_samples,
        max_moves=args.max_moves,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        min_coverage_ratio=args.min_coverage_ratio,
        batch_log_frequency=args.batch_log_frequency,
        use_lr_scheduler=not args.no_lr_scheduler,
        lr_decay_milestones=args.lr_decay_milestones,
        lr_decay_factor=args.lr_decay_factor,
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
        skip_draws=args.skip_draws,
        draw_penalty=args.draw_penalty,
        resignation_enabled=args.resignation_enabled,
        resignation_threshold=args.resignation_threshold,
        early_termination_threshold=args.early_termination_threshold,
        board_sizes=args.board_sizes,
        curriculum=args.curriculum,
        num_workers=args.workers,
        seed=args.seed,
        eval_frequency=args.eval_frequency,
        negamax_eval_games=args.negamax_eval_games,
        negamax_depth=args.negamax_depth,
    )
