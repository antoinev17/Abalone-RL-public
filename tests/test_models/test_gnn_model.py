import numpy as np
import torch
import pytest
from models.gnn_model import GINConv, AbaloneGNN, AbaloneGNNAgent
from models.graph_builder import AbaloneGraphBuilder


def test_gin_conv_layer():
    """Test the GIN convolutional layer."""
    # Create a simple GIN layer
    input_dim = 8
    output_dim = 16
    gin_layer = GINConv(input_dim, output_dim)
    
    # Create a small test graph
    num_nodes = 5
    node_features = torch.randn(num_nodes, input_dim)
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3, 4], 
                               [1, 0, 2, 1, 3, 2, 3]], dtype=torch.long)
    
    # Forward pass
    output = gin_layer(node_features, edge_index)
    
    # Check output shape
    assert output.shape == (num_nodes, output_dim)
    
    # Check that output values are reasonable (not NaN or inf)
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()


def test_gnn_model_initialization():
    """Test that the GNN model initializes correctly."""
    # Create model
    model = AbaloneGNN(node_input_dim=8, hidden_dim=64, num_layers=3)
    
    # Check model structure
    assert len(model.gnn_layers) == 3
    assert len(model.layer_norms) == 3
    assert isinstance(model.policy_head, torch.nn.Sequential)
    assert isinstance(model.value_head, torch.nn.Sequential)


def test_gnn_forward_pass():
    """Test that the forward pass works with correct shapes."""
    # Create model
    model = AbaloneGNN(node_input_dim=8, hidden_dim=64, num_layers=3)
    
    # Create graph builder to get a realistic edge index
    graph_builder = AbaloneGraphBuilder()
    
    # Create dummy node features (batch_size=1)
    node_features = torch.randn(graph_builder.num_nodes, 8)
    edge_index = graph_builder.edge_index
    edge_attr = graph_builder.edge_features  # Add edge features
    
    # Forward pass
    action_probs, state_value = model(node_features, edge_index, edge_attr)  # Include edge_attr
    
    # Check output shapes
    assert action_probs.shape == (1, model.action_dim)
    assert state_value.shape == (1, 1)
    
    # Check action probabilities sum to 1 and are non-negative
    assert torch.isclose(action_probs.sum(), torch.tensor(1.0))
    assert torch.all(action_probs >= 0)


def test_gnn_with_batching():
    """Test that the GNN handles batched inputs correctly."""
    # Create model
    model = AbaloneGNN(node_input_dim=8, hidden_dim=64, num_layers=3)
    
    # Create graph builder
    graph_builder = AbaloneGraphBuilder()
    
    # Create two dummy states
    dummy_state1 = np.zeros((9, 61), dtype=np.float32)
    dummy_state2 = np.zeros((9, 61), dtype=np.float32)
    
    # Set some values to make the states different
    center_idx = graph_builder.board._coord_to_index((0, 0))
    neighbor_idx = graph_builder.board._coord_to_index((1, 0))
    
    dummy_state1[0, center_idx] = 1.0
    dummy_state2[1, center_idx] = 1.0
    
    # Set distance values for both states
    for state in [dummy_state1, dummy_state2]:
        for pos in graph_builder.valid_positions:
            idx = graph_builder.board._coord_to_index(pos)
            dist_to_center = (abs(pos[0]) + abs(pos[1]) + abs(-pos[0]-pos[1])) / 8.0
            dist_to_border = 1.0 - dist_to_center
            state[3, idx] = dist_to_center
            state[4, idx] = dist_to_border
    
    # Create batch
    batch_states = np.stack([dummy_state1, dummy_state2], axis=0)
    
    # Convert to batch graph (now returns 4 values including edge_attr)
    node_features, edge_index, edge_attr, batch = graph_builder.batch_state_to_graph(batch_states)
    
    # Forward pass
    action_probs, state_values = model(node_features, edge_index, edge_attr, batch)  # Include edge_attr
    
    # Check output shapes
    assert action_probs.shape == (2, model.action_dim)
    assert state_values.shape == (2, 1)
    
    # Check action probabilities
    assert torch.allclose(action_probs.sum(dim=1), torch.ones(2))
    assert torch.all(action_probs >= 0)


def test_gnn_with_action_masking():
    """Test that the GNN handles action masking correctly."""
    # Create model
    model = AbaloneGNN(node_input_dim=8, hidden_dim=64, num_layers=3, action_dim=100)
    
    # Create graph builder
    graph_builder = AbaloneGraphBuilder()
    
    # Create dummy node features
    node_features = torch.randn(graph_builder.num_nodes, 8)
    edge_index = graph_builder.edge_index
    edge_attr = graph_builder.edge_features  # Add edge features
    
    # Create action mask (only first 10 actions are valid)
    valid_actions = torch.zeros(1, 100, dtype=torch.bool)
    valid_actions[0, :10] = True
    
    # Forward pass with mask
    action_probs, _ = model(node_features, edge_index, edge_attr, valid_actions=valid_actions)  # Include edge_attr
    
    # Check that only valid actions have non-zero probabilities
    assert torch.all(action_probs[0, 10:] == 0)
    assert torch.all(action_probs[0, :10] > 0)
    assert torch.isclose(action_probs.sum(), torch.tensor(1.0))


def test_gnn_agent_creation():
    """Test that the GNN agent initializes correctly."""
    # Create agent
    agent = AbaloneGNNAgent()
    
    # Check agent properties
    assert hasattr(agent, 'gnn')
    assert hasattr(agent, 'graph_builder')
    assert agent.gnn.eval()  # Should be in evaluation mode


def test_gnn_agent_select_action():
    """Test that the GNN agent can select actions."""
    # Create agent
    agent = AbaloneGNNAgent()
    
    # Create dummy state
    dummy_state = np.zeros((9, 61), dtype=np.float32)
    
    # Set some state values
    graph_builder = agent.graph_builder
    center_idx = graph_builder.board._coord_to_index((0, 0))
    dummy_state[0, center_idx] = 1.0  # Black at center
    
    # Set distance values
    for pos in graph_builder.valid_positions:
        idx = graph_builder.board._coord_to_index(pos)
        dist_to_center = (abs(pos[0]) + abs(pos[1]) + abs(-pos[0]-pos[1])) / 8.0
        dist_to_border = 1.0 - dist_to_center
        dummy_state[3, idx] = dist_to_center
        dummy_state[4, idx] = dist_to_border
    
    # Get action
    action = agent.select_action(dummy_state)
    
    # Check that the action is an integer
    assert isinstance(action, int)
    assert 0 <= action < agent.gnn.action_dim


if __name__ == '__main__':
    pytest.main([__file__]) 