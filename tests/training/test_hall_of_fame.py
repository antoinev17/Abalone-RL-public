import torch
import numpy as np
from environment.abalone_env import AbaloneEnv
from environment.wrappers import create_env
from training.trainer import PPOTrainer, HallOfFameOpponent
from types import SimpleNamespace
import copy

def test_hall_of_fame_opponent():
    """Test that the Hall of Fame opponents can be loaded and used correctly."""
    print("=== Testing Hall of Fame Opponents ===")
    
    # Create environment config
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    
    # Create environment
    print("Creating environment...")
    env = create_env(config, agent_type="nn")
    
    # Create trainer with Hall of Fame directory
    print("Creating trainer with Hall of Fame directory...")
    trainer = PPOTrainer(
        env=env,
        hidden_dim=64,  # Smaller for faster testing
        device='cpu',
        buffer_size=128,  # Small buffer for testing
        hall_of_fame_dir="hallOfFame",  # Use the Hall of Fame directory
        initialize_pool=False  # Don't initialize the pool to avoid errors
    )
    
    # Check if Hall of Fame models were loaded
    print(f"Number of Hall of Fame models loaded: {len(trainer.hall_of_fame)}")
    
    if len(trainer.hall_of_fame) == 0:
        print("No Hall of Fame models were loaded. Test failed.")
        return
    
    # Create a Hall of Fame opponent from the first model
    print("\nCreating Hall of Fame opponent...")
    # Get the model name (string) from the hall of fame list
    hof_model_name = trainer.hall_of_fame[0] 
    
    # Ensure it's a string (model name)
    if not isinstance(hof_model_name, str):
        print(f"Warning: Expected model name to be a string but got {type(hof_model_name)}")
        if hasattr(hof_model_name, 'model_name'):
            hof_model_name = hof_model_name.model_name
            print(f"Extracted model name: {hof_model_name}")
        else:
            print("Could not extract model name, using first one in hall of fame directory")
            import os
            hof_model_name = os.listdir("hallOfFame")[0]
    
    opponent = HallOfFameOpponent(trainer, hof_model_name)
    print(f"Created opponent using model: {hof_model_name}")
    
    # Reset the environment and get an initial state
    print("\nResetting environment...")
    state, _ = env.reset()
    
    # Instead of cloning, create a deep copy of the board
    board = copy.deepcopy(env.board)
    
    # Set appropriate board state for player 2
    board.current_player = 2
    
    # Test opponent's select_action method
    print("Testing opponent's select_action method...")
    try:
        action = opponent.select_action(board)
        print(f"Opponent selected action: {action}")
        print("Action selection successful!")
    except Exception as e:
        print(f"Error in select_action: {e}")
        import traceback
        traceback.print_exc()
        
    print("\n=== Hall of Fame Opponent Test Complete! ===")

if __name__ == "__main__":
    test_hall_of_fame_opponent() 