import pytest
import torch
import numpy as np
from types import SimpleNamespace
from environment.abalone_env import AbaloneEnv
from training.trainer import PPOTrainer
import math
from environment.wrappers import create_env

def test_move_encoding_decoding():
    """Test that moves are correctly encoded and decoded."""
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    env.board.initialize_board()
    
    # Get valid moves
    valid_moves = env.board.get_valid_moves(1)  # Get moves for black
    
    # Test each move
    for player_move, complete_move in valid_moves.items():
        try:
            # Encode the move
            action_idx = env._move_to_action(player_move)
            
            # Decode back to move
            decoded_move = env._action_to_move(action_idx)
            
            # Verify the decoded move matches the original
            assert decoded_move is not None, f"Failed to decode action {action_idx}"
            assert set(map(tuple, decoded_move)) == set(map(tuple, list(player_move))), \
                f"Move mismatch: Original {player_move}, Decoded {decoded_move}"
        except Exception as e:
            pytest.fail(f"Error processing move {player_move}: {str(e)}")

def test_valid_actions_mask():
    """Test that valid actions mask is correctly generated."""
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    trainer = PPOTrainer(env)
    
    # Reset environment
    state, _ = env.reset()
    
    # Get valid moves and create mask
    valid_moves = env.board.get_valid_moves(1)
    valid_actions = torch.zeros(trainer.policy.action_mask.shape, dtype=torch.bool)
    
    # Track successful encodings
    successful_encodings = 0
    failed_encodings = 0
    
    # Try to encode each move
    for player_move in valid_moves.keys():
        try:
            action_idx = env._move_to_action(player_move)
            decoded_move = env._action_to_move(action_idx)
            if decoded_move and set(map(tuple, decoded_move)) == set(map(tuple, list(player_move))):
                valid_actions[action_idx] = True
                successful_encodings += 1
            else:
                failed_encodings += 1
        except Exception as e:
            failed_encodings += 1
            print(f"Failed to encode move {player_move}: {str(e)}")
    
    # Verify we have some valid actions
    assert successful_encodings > 0, "No moves were successfully encoded"
    print(f"Successfully encoded {successful_encodings} moves, failed to encode {failed_encodings} moves")
    assert torch.any(valid_actions), "No valid actions in mask"

def test_action_selection():
    """Test that action selection works with valid actions mask."""
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = PPOTrainer(env, device=device)
    
    # Reset environment
    state, _ = env.reset()
    
    # Convert state to tensor
    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
    
    # Get valid moves and create mask
    valid_moves = env.board.get_valid_moves(1)
    valid_actions = torch.zeros(trainer.policy.action_mask.shape, dtype=torch.bool, device=device)
    
    # Create valid actions mask
    for player_move in valid_moves.keys():
        try:
            action_idx = env._move_to_action(player_move)
            decoded_move = env._action_to_move(action_idx)
            if decoded_move and set(map(tuple, decoded_move)) == set(map(tuple, list(player_move))):
                valid_actions[action_idx] = True
        except Exception:
            continue
    
    # Get action probabilities
    with torch.no_grad():
        action_probs = trainer.policy(state_tensor, valid_actions.unsqueeze(0))
        value = trainer.value(state_tensor)
        
        # Ensure probabilities are valid
        action_probs = action_probs.masked_fill(~valid_actions.unsqueeze(0), 0.0)
        action_probs = action_probs / action_probs.sum(dim=-1, keepdim=True)
        
        # Sample action
        action_dist = torch.distributions.Categorical(action_probs)
        action = action_dist.sample()
    
    # Verify probabilities
    assert torch.all(action_probs >= 0), "Negative probabilities found"
    assert torch.all(action_probs[0, ~valid_actions] == 0), "Non-zero probabilities for invalid actions"
    assert torch.isclose(action_probs.sum(), torch.tensor(1.0, device=device)), "Probabilities do not sum to 1"
    
    # Verify selected action is valid
    assert valid_actions[action], "Selected action is not valid"
    
    # Verify action can be used in environment
    decoded_move = env._action_to_move(action.item())
    assert decoded_move is not None, "Action could not be decoded"
    next_state, reward, terminated, truncated, info = env.step(action.item())
    assert not info.get('invalid_move', False), "Environment rejected the move"

def test_trajectory_collection():
    """Test that trajectory collection works end-to-end."""
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    
    # Use NNEnvWrapper instead of raw env
    env = create_env(config, agent_type="nn", fast_mode=False)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = PPOTrainer(
        env=env,
        device=device,
        opponent_type='random',
        state_dim=(9, 61)  # Specify state dimensions
    )

    # Collect a trajectory
    result = trainer.collect_trajectory()
    trajectory = result['trajectory']
    
    # Verify trajectory is not empty
    assert len(trajectory) > 0, "No experiences collected"
    
    # Check collected experiences
    first_exp = trajectory[0]
    assert 'state' in first_exp
    assert 'action' in first_exp
    assert 'reward' in first_exp
    assert 'value' in first_exp
    assert 'action_probs' in first_exp
    assert 'valid_actions' in first_exp
    
    # Verify state shape
    assert first_exp['state'].shape == (9, 61), "Incorrect state shape"  # Updated for 9 channels
    
    # Verify no invalid values
    assert not math.isnan(first_exp['reward']), "NaN values in reward"
    assert not math.isnan(first_exp['value']), "NaN values in value"
    assert not torch.isnan(first_exp['action_probs']).any(), "NaN values in action_probs"
    
    # Verify trajectory info
    assert 'episodes_completed' in result
    assert 'episode_reward' in result
    assert 'avg_episode_length' in result
    assert 'black_wins' in result
    assert 'white_wins' in result 