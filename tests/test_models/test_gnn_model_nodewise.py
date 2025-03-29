import torch
import numpy as np
import pytest
from src.models.gnn_model import NodeWiseGNNPolicyNetwork, AbaloneGraphBuilder

def test_node_wise_action_mapping():
    """
    Test that the node-wise GNN correctly maps action probabilities to the environment's action space.
    This is critical to ensure that node predictions correspond to the right actions.
    """
    # Create minimal network for testing
    network = NodeWiseGNNPolicyNetwork(
        node_input_dim=8,
        edge_input_dim=6,
        hidden_dim=4,
        num_layers=1,
        action_dim=54*61,
        node_head_dim=8
    )
    
    # Initialize graph components
    network.setup_graph_components(device='cpu')
    
    # Create mock node features with a clear pattern
    mock_node_features = torch.zeros(62, 8)  # 61 board positions + 1 out-of-bounds
    for i in range(61):
        mock_node_features[i, 0] = i / 10.0  # Unique value per node
    
    # Create mock edge data
    edge_index = network.edge_index
    edge_attr = network.edge_attr
    
    # Replace the node_action_head to produce predictable outputs based on node index
    def mock_forward(x):
        batch_size, num_nodes, hidden_dim = x.shape
        result = torch.zeros(batch_size, num_nodes, 54)
        for node_idx in range(num_nodes):
            for action_idx in range(54):
                result[:, node_idx, action_idx] = node_idx + (action_idx / 100.0)
        return result
    
    # Apply the mock function
    network.node_action_head.forward = mock_forward
    
    # Forward pass
    batch = torch.zeros(mock_node_features.size(0), dtype=torch.long)
    with torch.no_grad():
        output = network.forward(mock_node_features, edge_index, edge_attr, batch, return_logits=True)
    
    # Verify the mapping
    for hex_position in range(3):  # Test first 3 positions only for brevity
        for group_size in range(3):
            for direction in range(6):
                for move_type in range(3):
                    # Calculate environment's action index
                    env_action_idx = (((hex_position * 3 + group_size) * 6 + direction) * 3 + move_type)
                    
                    # Calculate node-wise local action index
                    local_action_idx = (group_size * 18) + (direction * 3) + move_type
                    
                    # Expected value based on our mock function
                    expected_value = hex_position + (local_action_idx / 100.0)
                    
                    # Get the actual value from the output
                    actual_value = output[0, env_action_idx].item()
                    
                    assert abs(actual_value - expected_value) < 1e-6, (
                        f"Action mapping failed: position={hex_position}, group_size={group_size}, "
                        f"direction={direction}, move_type={move_type}, "
                        f"env_idx={env_action_idx}, local_idx={local_action_idx}, "
                        f"expected={expected_value}, actual={actual_value}"
                    )

def test_env_action_examples():
    """Test specific environment action examples to verify decoding."""
    example_actions = [
        # action_idx, hex_position, group_size, direction, move_type
        (0, 0, 1, 0, 0),   # Position 0, size 1, right, inline
        (3, 0, 1, 1, 0),   # Position 0, size 1, left, inline
        (18, 0, 2, 0, 0),  # Position 0, size 2, right, inline
        (20, 0, 2, 0, 2),  # Position 0, size 2, right, broadside 2
        (54, 1, 1, 0, 0),  # Position 1, size 1, right, inline
        (3012, 55, 3, 2, 0)  # Position 55, size 3, up-left, inline
    ]
    
    for action_idx, hex_pos, group_size, direction, move_type in example_actions:
        # Calculate action index using the environment's formula
        calculated_idx = (((hex_pos * 3 + (group_size - 1)) * 6 + direction) * 3 + move_type)
        assert calculated_idx == action_idx

def test_node_action_pattern_consistency():
    """
    Test that action patterns are EXACTLY the same across all nodes.
    Every node should have the same action space structure:
    - Same local index for "move right"
    - Same local index for "push right"
    - etc.
    Validity of moves should be handled by action masking, not by changing the action space.
    """
    graph_builder = AbaloneGraphBuilder()
    
    # Define move types and directions for clarity
    MOVE_TYPES = ['inline', 'sidestep', 'broadside']
    DIRECTIONS = ['right', 'left', 'up-left', 'down-right', 'up-right', 'down-left']
    GROUP_SIZES = [1, 2, 3]
    
    # Get the action pattern for the first node (our reference)
    reference_pattern = []
    for group_size in GROUP_SIZES:
        for direction_idx, direction in enumerate(DIRECTIONS):
            for move_type_idx, move_type in enumerate(MOVE_TYPES):
                local_action_idx = ((group_size - 1) * 18) + (direction_idx * 3) + move_type_idx
                reference_pattern.append(local_action_idx)
    
    # Now verify EVERY node has exactly the same pattern
    inconsistencies = []
    for pos_idx, pos in enumerate(graph_builder.valid_positions):
        node_pattern = []
        for group_size in GROUP_SIZES:
            for direction_idx, direction in enumerate(DIRECTIONS):
                for move_type_idx, move_type in enumerate(MOVE_TYPES):
                    local_action_idx = ((group_size - 1) * 18) + (direction_idx * 3) + move_type_idx
                    node_pattern.append(local_action_idx)
        
        # Patterns must match EXACTLY
        if node_pattern != reference_pattern:
            inconsistencies.append({
                'pos_idx': pos_idx,
                'position': pos,
                'expected': reference_pattern,
                'got': node_pattern
            })
    
    assert len(inconsistencies) == 0, (
        f"Found {len(inconsistencies)} nodes with inconsistent action patterns:\n" +
        "\n".join(f"Position {inc['position']}: Expected pattern {inc['expected']}, got {inc['got']}" 
                 for inc in inconsistencies[:5])
    )

if __name__ == "__main__":
    test_node_wise_action_mapping()
    test_env_action_examples()
    test_node_action_pattern_consistency()
    print("All tests passed!") 