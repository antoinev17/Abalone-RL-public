"""Test that GNN action mapping correctly handles the new geometric encoding."""

import torch
import numpy as np
from models.gnn_model import HierarchicalNodeWiseGNNPolicyNetwork, GlobalAwareHierarchicalGNNPolicyNetwork
from environment.geometric_actions import encode_geometric_action, decode_geometric_action


def test_action_space_dimensions():
    """Test that action space dimensions are correct."""
    # Create network
    policy = HierarchicalNodeWiseGNNPolicyNetwork(
        hidden_dim=16,
        num_layers=2,
        action_dim=2562
    )

    # Check dimensions
    assert policy.action_dim == 2562, f"Expected action_dim=2562, got {policy.action_dim}"
    assert policy.actions_per_pos == 42, f"Expected actions_per_pos=42, got {policy.actions_per_pos}"

    # Check buffer dimensions
    assert len(policy.hex_positions) == 2562, f"Expected 2562 hex_positions, got {len(policy.hex_positions)}"
    assert len(policy.local_action_indices) == 2562, f"Expected 2562 local_action_indices, got {len(policy.local_action_indices)}"

    print("✓ Action space dimensions are correct")


def test_action_mapping_correctness():
    """Test that action mapping correctly converts between representations."""
    policy = HierarchicalNodeWiseGNNPolicyNetwork(
        hidden_dim=16,
        num_layers=2,
        action_dim=2562
    )

    # Test a few specific action mappings
    test_cases = [
        # (front_marble, move_direction, move_type, expected_env_action, expected_local_action)
        (0, 0, 0, 0, 0),           # First action: marble 0, dir 0, type 0
        (0, 0, 1, 1, 1),           # marble 0, dir 0, type 1
        (0, 1, 0, 7, 7),           # marble 0, dir 1, type 0
        (1, 0, 0, 42, 0),          # marble 1, dir 0, type 0
        (60, 5, 6, 2561, 41),      # Last action: marble 60, dir 5, type 6
    ]

    for front_marble, move_direction, move_type, expected_env_action, expected_local_action in test_cases:
        # Calculate expected environment action
        env_action = encode_geometric_action(front_marble, move_direction, move_type)
        assert env_action == expected_env_action, \
            f"Action encoding mismatch: {front_marble},{move_direction},{move_type} -> {env_action} (expected {expected_env_action})"

        # Check mapping buffers
        hex_pos = policy.hex_positions[env_action].item()
        local_idx = policy.local_action_indices[env_action].item()

        assert hex_pos == front_marble, \
            f"hex_positions[{env_action}] = {hex_pos}, expected {front_marble}"
        assert local_idx == expected_local_action, \
            f"local_action_indices[{env_action}] = {local_idx}, expected {expected_local_action}"

        print(f"✓ Action ({front_marble}, {move_direction}, {move_type}) -> env_action={env_action}, local={local_idx}")


def test_action_mapping_coverage():
    """Test that all actions are covered exactly once."""
    policy = HierarchicalNodeWiseGNNPolicyNetwork(
        hidden_dim=16,
        num_layers=2,
        action_dim=2562
    )

    # Check that all environment actions [0, 2561] are covered
    covered_actions = set()

    for front_marble in range(61):
        for move_direction in range(6):
            for move_type in range(7):
                env_action = encode_geometric_action(front_marble, move_direction, move_type)

                # Check it's in valid range
                assert 0 <= env_action < 2562, f"Action {env_action} out of range"

                # Check not already covered (no duplicates)
                assert env_action not in covered_actions, f"Action {env_action} covered multiple times"
                covered_actions.add(env_action)

                # Check mapping
                hex_pos = policy.hex_positions[env_action].item()
                local_idx = policy.local_action_indices[env_action].item()

                assert hex_pos == front_marble
                assert local_idx == move_direction * 7 + move_type

    # Check all actions covered
    assert len(covered_actions) == 2562, f"Only {len(covered_actions)} actions covered, expected 2562"
    assert covered_actions == set(range(2562)), "Not all actions covered"

    print("✓ All 2562 actions covered exactly once")


def test_node_output_structure():
    """Test that node outputs are structured correctly."""
    policy = HierarchicalNodeWiseGNNPolicyNetwork(
        hidden_dim=16,
        num_layers=2,
        action_dim=2562
    )

    # Each node should output 42 actions (6 directions × 7 move types)
    # Local action index should be: direction * 7 + move_type

    for marble in range(61):
        marble_actions = []
        for direction in range(6):
            for move_type in range(7):
                env_action = encode_geometric_action(marble, direction, move_type)
                local_idx = policy.local_action_indices[env_action].item()
                hex_pos = policy.hex_positions[env_action].item()

                assert hex_pos == marble
                marble_actions.append(local_idx)

        # Check that local indices cover [0, 41]
        assert sorted(marble_actions) == list(range(42)), \
            f"Marble {marble} local indices don't cover [0, 41]: {sorted(marble_actions)}"

    print("✓ Node output structure is correct (42 actions per node)")


def test_global_aware_network():
    """Test GlobalAwareHierarchicalGNNPolicyNetwork has same fixes."""
    policy = GlobalAwareHierarchicalGNNPolicyNetwork(
        hidden_dim=16,
        num_layers=2,
        action_dim=2562
    )

    assert policy.action_dim == 2562
    assert policy.actions_per_pos == 42
    assert len(policy.hex_positions) == 2562
    assert len(policy.local_action_indices) == 2562

    # Test a few mappings
    for front_marble, direction, move_type in [(0, 0, 0), (30, 3, 5), (60, 5, 6)]:
        env_action = encode_geometric_action(front_marble, direction, move_type)
        hex_pos = policy.hex_positions[env_action].item()
        local_idx = policy.local_action_indices[env_action].item()

        assert hex_pos == front_marble
        assert local_idx == direction * 7 + move_type

    print("✓ GlobalAwareHierarchicalGNNPolicyNetwork has correct action mapping")


if __name__ == "__main__":
    print("Testing GNN action mapping with geometric encoding...\n")

    test_action_space_dimensions()
    test_action_mapping_correctness()
    test_action_mapping_coverage()
    test_node_output_structure()
    test_global_aware_network()

    print("\n" + "="*70)
    print("ALL TESTS PASSED! ✓")
    print("="*70)
    print("\nSummary:")
    print("- Action space: 2,562 actions (61 × 6 × 7)")
    print("- Actions per position: 42 (6 directions × 7 move types)")
    print("- Encoding: action = front_marble * 42 + direction * 7 + move_type")
    print("- All actions correctly mapped between representations")
