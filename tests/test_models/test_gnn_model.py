import numpy as np
import torch
import pytest
from models.gnn_model import GNNPolicyNetwork, GNNValueNetwork, create_gnn_networks
from models.graph_builder import AbaloneGraphBuilder, GINConvWithEdgeFeatures


def test_gnn_conv_layer():
    """Test the GIN convolutional layer with edge features."""
    # Create a simple GIN layer
    node_dim = 8
    edge_dim = 6
    output_dim = 16
    gin_layer = GINConvWithEdgeFeatures(node_dim, edge_dim, output_dim)
    
    # Create a small test graph
    num_nodes = 5
    node_features = torch.randn(num_nodes, node_dim)
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3, 4], 
                               [1, 0, 2, 1, 3, 2, 3]], dtype=torch.long)
    edge_attr = torch.randn(edge_index.size(1), edge_dim)
    
    # Forward pass
    output = gin_layer(node_features, edge_index, edge_attr)
    
    # Check output shape
    assert output.shape == (num_nodes, output_dim)
    
    # Check that output values are reasonable (not NaN or inf)
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()


def test_gnn_policy_initialization():
    """Test that the GNN policy network initializes correctly."""
    # Create model
    model = GNNPolicyNetwork(node_input_dim=8, hidden_dim=64, num_layers=3)
    
    # Check model structure
    assert len(model.gnn_layers) == 3
    assert len(model.layer_norms) == 3
    assert isinstance(model.policy_head, torch.nn.Sequential)


def test_gnn_value_initialization():
    """Test that the GNN value network initializes correctly."""
    # Create model
    model = GNNValueNetwork(node_input_dim=8, hidden_dim=64, num_layers=3)
    
    # Check model structure
    assert len(model.gnn_layers) == 3
    assert len(model.layer_norms) == 3
    assert isinstance(model.value_head, torch.nn.Sequential)


def test_gnn_policy_forward_pass():
    """Test that the policy forward pass works with correct shapes."""
    # Create model
    model = GNNPolicyNetwork(node_input_dim=8, hidden_dim=64, num_layers=3)
    model.setup_graph_components('cpu')
    
    # Create graph builder to get a realistic edge index
    graph_builder = AbaloneGraphBuilder()
    
    # Create dummy node features
    node_features = torch.randn(graph_builder.num_nodes, 8)
    
    # Use clone().detach() instead of torch.tensor() to avoid warnings
    edge_index = graph_builder.edge_index.clone().detach().to(dtype=torch.long)
    edge_attr = graph_builder.edge_features.clone().detach().to(dtype=torch.float)
    
    # Package graph data as a dictionary
    graph_data = {
        'node_features': node_features,
        'edge_index': edge_index,
        'edge_attr': edge_attr
    }
    
    # Forward pass
    action_probs = model(graph_data)
    
    # Check output shapes
    assert action_probs.shape == (1, model.action_dim)
    
    # Check action probabilities sum to 1 and are non-negative
    assert torch.isclose(action_probs.sum(), torch.tensor(1.0))
    assert torch.all(action_probs >= 0)


def test_gnn_value_forward_pass():
    """Test that the value forward pass works with correct shapes."""
    # Create model
    model = GNNValueNetwork(node_input_dim=8, hidden_dim=64, num_layers=3)
    model.setup_graph_components('cpu')
    
    # Create graph builder to get a realistic edge index
    graph_builder = AbaloneGraphBuilder()
    
    # Create dummy node features
    node_features = torch.randn(graph_builder.num_nodes, 8)
    
    # Use clone().detach() instead of torch.tensor() to avoid warnings
    edge_index = graph_builder.edge_index.clone().detach().to(dtype=torch.long)
    edge_attr = graph_builder.edge_features.clone().detach().to(dtype=torch.float)
    
    # Package graph data as a dictionary
    graph_data = {
        'node_features': node_features,
        'edge_index': edge_index,
        'edge_attr': edge_attr
    }
    
    # Forward pass
    state_value = model(graph_data)
    
    # Check output shapes
    assert state_value.shape == (1, 1)
    
    # Check that output values are reasonable (not NaN or inf)
    assert not torch.isnan(state_value).any()
    assert not torch.isinf(state_value).any()


def test_gnn_policy_with_batching():
    """Test that the GNN policy handles batched inputs correctly."""
    # Create model
    model = GNNPolicyNetwork(node_input_dim=8, hidden_dim=64, num_layers=3)
    model.setup_graph_components('cpu')
    
    # Create graph builder
    graph_builder = AbaloneGraphBuilder()
    
    # Create two dummy state dicts (mimicking environment output)
    node_features1 = torch.randn(graph_builder.num_nodes, 8)
    node_features2 = torch.randn(graph_builder.num_nodes, 8)
    
    # Create a batch
    batch_states = [
        {
            'node_features': node_features1,
            'edge_index': graph_builder.edge_index,
            'edge_attr': graph_builder.edge_features
        },
        {
            'node_features': node_features2,
            'edge_index': graph_builder.edge_index,
            'edge_attr': graph_builder.edge_features
        }
    ]
    
    # Forward pass using __call__ method to handle batching
    action_probs = model(batch_states)
    
    # Check output shapes
    assert action_probs.shape == (2, model.action_dim)
    
    # Check action probabilities
    assert torch.allclose(action_probs.sum(dim=1), torch.ones(2))
    assert torch.all(action_probs >= 0)


def test_gnn_with_action_masking():
    """Test that the GNN handles action masking correctly."""
    # Create model
    action_dim = 100
    model = GNNPolicyNetwork(node_input_dim=8, hidden_dim=64, num_layers=3, action_dim=action_dim)
    model.setup_graph_components('cpu')
    
    # Create graph builder
    graph_builder = AbaloneGraphBuilder()
    
    # Create dummy node features
    node_features = torch.randn(graph_builder.num_nodes, 8)
    
    # Use clone().detach() instead of torch.tensor() to avoid warnings
    edge_index = graph_builder.edge_index.clone().detach().to(dtype=torch.long)
    edge_attr = graph_builder.edge_features.clone().detach().to(dtype=torch.float)
    
    # Package graph data as a dictionary
    graph_data = {
        'node_features': node_features,
        'edge_index': edge_index,
        'edge_attr': edge_attr
    }
    
    # Create action mask (only first 10 actions are valid)
    valid_actions = torch.zeros(1, action_dim, dtype=torch.bool)
    valid_actions[0, :10] = True
    
    # Forward pass with mask
    action_probs = model(graph_data, valid_actions=valid_actions)
    
    # Check that only valid actions have non-zero probabilities
    assert torch.all(action_probs[0, 10:] == 0)
    assert torch.all(action_probs[0, :10] > 0)
    assert torch.isclose(action_probs.sum(), torch.tensor(1.0))


def test_create_gnn_networks():
    """Test the factory function for creating GNN networks."""
    # Create policy and value networks
    policy, value = create_gnn_networks(action_dim=100, hidden_dim=64, device='cpu')
    
    # Check types
    assert isinstance(policy, GNNPolicyNetwork)
    assert isinstance(value, GNNValueNetwork)
    
    # Check action dimension
    assert policy.action_dim == 100
    
    # Check device
    assert next(policy.parameters()).device.type == 'cpu'
    assert next(value.parameters()).device.type == 'cpu'


if __name__ == '__main__':
    pytest.main([__file__]) 