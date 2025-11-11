"""
Training script for AlphaZero with Abalone.

Run with default parameters:
    python src/training/train_alphazero.py

Run with wandb logging:
    python src/training/train_alphazero.py --wandb

Run with custom parameters:
    python src/training/train_alphazero.py --num_iters 200 --num_eps 50 --num_sims 100
"""

import argparse
import torch
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.training.alphazero_trainer import AlphaZeroTrainer
from src.models.shared_gnn import create_shared_gnn_networks


def train_alphazero(
    num_iters=100,
    num_eps=25,
    num_sims=50,
    cpuct=1.0,
    temp_threshold=15,
    update_threshold=0.6,
    arena_compare=40,
    max_queue_length=200000,
    num_iters_history=20,
    lr=0.001,
    batch_size=64,
    epochs=10,
    checkpoint_dir='checkpoints_alphazero',
    load_checkpoint=None,
    use_wandb=False,
    device='cuda',
    # GNN architecture parameters
    hidden_dim=256,
    num_layers=5,
    node_head_dim=32,
    num_workers=None,
):
    """
    Train AlphaZero agent for Abalone.

    Args:
        num_iters: Number of training iterations
        num_eps: Number of self-play episodes per iteration
        num_sims: Number of MCTS simulations per move
        cpuct: PUCT exploration constant (higher = more exploration)
        temp_threshold: Move number to switch from temp=1 to temp=0
        update_threshold: Win rate threshold to accept new model
        arena_compare: Number of arena games for model comparison
        max_queue_length: Maximum training examples to keep in buffer
        num_iters_history: Number of iterations of examples to keep
        lr: Learning rate for neural network
        batch_size: Training batch size
        epochs: Training epochs per iteration
        checkpoint_dir: Directory to save checkpoints
        use_wandb: Enable Weights & Biases logging
        device: Device to train on ('cuda' or 'cpu')
        hidden_dim: Hidden dimension for GNN
        num_layers: Number of GNN layers
        node_head_dim: Node-wise head dimension
    """
    print("="*60)
    print("AlphaZero Training for Abalone")
    print("="*60)
    print(f"\nTraining Configuration:")
    print(f"  Iterations: {num_iters}")
    print(f"  Episodes per iteration: {num_eps}")
    print(f"  MCTS simulations per move: {num_sims}")
    print(f"  Arena comparison games: {arena_compare}")
    print(f"  Device: {device}")
    print(f"  Wandb logging: {use_wandb}")
    print(f"\nGNN Architecture:")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Num layers: {num_layers}")
    print(f"  Node head dim: {node_head_dim}")
    print(f"\nHyperparameters:")
    print(f"  Learning rate: {lr}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs per iteration: {epochs}")
    print(f"  CPUCT: {cpuct}")
    print(f"  Temperature threshold: {temp_threshold}")
    print(f"  Update threshold: {update_threshold}")
    print("="*60 + "\n")

    # Create checkpoint directory
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    # Set device with automatic detection
    if device == 'cuda':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            print("Using Apple Metal (MPS) GPU")
        else:
            device = torch.device('cpu')
            print("Using CPU (no GPU detected)")
    elif device == 'mps':
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            print("Using Apple Metal (MPS) GPU")
        else:
            device = torch.device('cpu')
            print("Using CPU (MPS not available)")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    # Initialize GNN network
    print("\nInitializing Shared GNN network...")
    state_dim = (9, 61)  # 9-channel state representation, 61 positions
    action_dim = 2562  # Geometric action encoding

    policy_net, value_net = create_shared_gnn_networks(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        head_dim=node_head_dim,
        device=device
    )

    # Use the shared network (policy and value share the same backbone)
    network = policy_net
    print(f"Network initialized: GNN with {num_layers} layers, hidden dim {hidden_dim}")

    # Training configuration
    args = {
        'numIters': num_iters,
        'numEps': num_eps,
        'tempThreshold': temp_threshold,
        'updateThreshold': update_threshold,
        'maxlenOfQueue': max_queue_length,
        'numMCTSSims': num_sims,
        'arenaCompare': arena_compare,
        'cpuct': cpuct,
        'checkpoint': str(checkpoint_path),
        'numItersForTrainExamplesHistory': num_iters_history,
        'lr': lr,
        'batch_size': batch_size,
        'epochs': epochs,
        'num_workers': num_workers,
        'hidden_dim': hidden_dim,
        'num_layers': num_layers,
        'head_dim': node_head_dim,
    }

    # Initialize trainer
    print("\nInitializing AlphaZero trainer...")
    num_workers = args.get('num_workers', None)
    trainer = AlphaZeroTrainer(
        network=network,
        args=args,
        use_wandb=use_wandb,
        num_workers=num_workers
    )

    # Load checkpoint if specified (e.g., from PPO training)
    if load_checkpoint:
        checkpoint_path = Path(load_checkpoint)
        if checkpoint_path.is_file():
            success = trainer.loadCheckpoint(str(checkpoint_path.parent), checkpoint_path.name)
            if success:
                print(f"\nSuccessfully loaded checkpoint from {load_checkpoint}")
            else:
                print(f"\nFailed to load checkpoint from {load_checkpoint}")
        else:
            print(f"\nCheckpoint file not found: {load_checkpoint}")

    print("\nStarting training...\n")
    try:
        trainer.learn()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Saving checkpoint...")
        trainer.saveCheckpoint(
            folder=trainer.checkpoint_folder,
            filename='interrupted.pth.tar'
        )
        print("Checkpoint saved!")

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train AlphaZero agent for Abalone')

    # Training loop parameters
    parser.add_argument('--num_iters', type=int, default=100,
                       help='Number of training iterations (default: 100)')
    parser.add_argument('--num_eps', type=int, default=25,
                       help='Number of self-play episodes per iteration (default: 25)')
    parser.add_argument('--num_sims', type=int, default=25,
                       help='Number of MCTS simulations per move (default: 25)')
    parser.add_argument('--arena_compare', type=int, default=40,
                       help='Number of arena games for model comparison (default: 40)')

    # MCTS hyperparameters
    parser.add_argument('--cpuct', type=float, default=1.0,
                       help='PUCT exploration constant (default: 1.0)')
    parser.add_argument('--temp_threshold', type=int, default=15,
                       help='Move number to switch from exploration to exploitation (default: 15)')
    parser.add_argument('--update_threshold', type=float, default=0.6,
                       help='Win rate threshold to accept new model (default: 0.6)')

    # Training parameters
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Training batch size (default: 64)')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Training epochs per iteration (default: 10)')

    # Buffer parameters
    parser.add_argument('--max_queue_length', type=int, default=200000,
                       help='Maximum training examples in buffer (default: 200000)')
    parser.add_argument('--num_iters_history', type=int, default=20,
                       help='Number of iterations of examples to keep (default: 20)')

    # GNN architecture
    parser.add_argument('--hidden_dim', type=int, default=256,
                       help='Hidden dimension for GNN (default: 256)')
    parser.add_argument('--num_layers', type=int, default=5,
                       help='Number of GNN layers (default: 5)')
    parser.add_argument('--node_head_dim', type=int, default=32,
                       help='Node-wise head dimension (default: 32)')

    # System parameters
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'mps', 'cpu'],
                       help='Device for training/backprop: cuda (NVIDIA), mps (Apple Metal), cpu (default: cuda)')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of parallel workers for self-play (default: None = sequential)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints_alphazero',
                       help='Directory to save checkpoints (default: checkpoints_alphazero)')
    parser.add_argument('--load_checkpoint', type=str, default=None,
                       help='Path to checkpoint file to load (PPO or AlphaZero format)')
    parser.add_argument('--wandb', action='store_true',
                       help='Enable Weights & Biases logging')

    args = parser.parse_args()

    # Run training
    train_alphazero(
        num_iters=args.num_iters,
        num_eps=args.num_eps,
        num_sims=args.num_sims,
        cpuct=args.cpuct,
        temp_threshold=args.temp_threshold,
        update_threshold=args.update_threshold,
        arena_compare=args.arena_compare,
        max_queue_length=args.max_queue_length,
        num_iters_history=args.num_iters_history,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        load_checkpoint=args.load_checkpoint,
        use_wandb=args.wandb,
        device=args.device,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        node_head_dim=args.node_head_dim,
        num_workers=args.workers,
    )
