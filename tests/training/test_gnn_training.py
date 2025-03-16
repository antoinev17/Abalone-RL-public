import torch
import numpy as np
from environment.wrappers import create_env
from training.trainer import PPOTrainer
from types import SimpleNamespace

def test_gnn_training(verbose=True):
    """Test that the GNN agent works with the trainer."""
    print("=== Starting GNN Training Test ===")
    
    # Create environment config
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    
    # Create GNN environment
    print("Creating GNN environment...")
    env = create_env(config, agent_type="gnn")  # fast_mode=True is now the default for GNN
    
    # Create trainer with GNN
    print("Creating PPOTrainer with GNN networks...")
    trainer = PPOTrainer(
        env=env,
        state_dim=None,  # GNN doesn't need state_dim
        action_dim=3294,
        hidden_dim=64,   # Smaller for faster testing
        device='cpu',
        buffer_size=128, # Small buffer for testing
        opponent_type='random',
        initialize_pool=False,  # Don't initialize opponent pool for testing
        hall_of_fame_dir=None   # Don't load hall of fame models
    )
    
    # Check network types
    print(f"Policy network type: {type(trainer.policy).__name__}")
    print(f"Value network type: {type(trainer.value).__name__}")
    
    # Collect a trajectory to test experience gathering
    print("\nCollecting trajectory (max 20 steps)...")
    result = trainer.collect_trajectory(max_steps=20)
    
    # Report result
    print(f"Collected {len(result['trajectory'])} steps in trajectory")
    
    if verbose and result['trajectory']:
        print("\nTrajectory details:")
        first_state = result['trajectory'][0]['state']
        print(f"State type: {type(first_state)}")
        if isinstance(first_state, dict):
            print(f"State keys: {list(first_state.keys())}")
            print(f"Node features shape: {first_state['node_features'].shape}")
            print(f"Edge index shape: {first_state['edge_index'].shape}")
            print(f"Edge attributes shape: {first_state['edge_attr'].shape}")
    
    # Run an update to test training
    print("\nRunning PPO update...")
    try:
        update_info = trainer.update(batch_size=4, epochs=2)
        print("Update successful!")
        print(f"Policy loss: {update_info['policy_loss']:.4f}")
        print(f"Value loss: {update_info['value_loss']:.4f}")
        print(f"Entropy: {update_info['entropy']:.4f}")
    except Exception as e:
        print(f"Error during update: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n=== GNN Training Test Complete! ===")

if __name__ == "__main__":
    test_gnn_training(verbose=True) 