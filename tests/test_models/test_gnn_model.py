import numpy as np
import torch
import pytest
from models.gnn_model import GNNPolicyNetwork, GNNValueNetwork, create_gnn_networks
from models.graph_builder import AbaloneGraphBuilder, GINConvWithEdgeFeatures
from models.scalable_alphazero_gnn import (
    ScalableAlphaZeroGNN,
    create_scalable_alphazero_networks,
    ScalableAlphaZeroPolicyNet,
    ScalableAlphaZeroValueNet
)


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


def test_scalable_alphazero_initialization():
    """Test that ScalableAlphaZero GNN initializes correctly."""
    model = ScalableAlphaZeroGNN(
        node_feature_dim=5,
        hidden_dim=512,
        num_gin_layers=3,
        action_dim=2562,
        dropout=0.3,
        edge_feature_dim=6,
        mlp_layers=1
    )

    # Check structure
    assert len(model.gin_layers) == 3
    assert len(model.layer_norms) == 3
    assert model.hidden_dim == 512
    assert model.action_dim == 2562


def test_scalable_alphazero_forward_pass():
    """Test forward pass with ScalableAlphaZero GNN."""
    model = ScalableAlphaZeroGNN(
        node_feature_dim=5,
        hidden_dim=64,
        num_gin_layers=3,
        action_dim=2562,
        dropout=0.3,
        edge_feature_dim=6,
        mlp_layers=1
    )
    model.eval()

    # Create graph builder
    graph_builder = AbaloneGraphBuilder()

    # Create dummy node features (8 features, model will select first 5)
    node_features = torch.randn(graph_builder.num_nodes, 8)
    edge_index = graph_builder.edge_index.clone().detach().to(dtype=torch.long)
    edge_attr = graph_builder.edge_features.clone().detach().to(dtype=torch.float)

    graph_data = {
        'node_features': node_features,
        'edge_index': edge_index,
        'edge_attr': edge_attr
    }

    # Forward pass (policy only)
    with torch.no_grad():
        policy = model(graph_data, return_value=False)

    # Check output shape
    assert policy.shape == (1, 2562)

    # Check probabilities sum to 1
    assert torch.isclose(policy.sum(), torch.tensor(1.0), atol=1e-5)

    # Check all probabilities are non-negative
    assert torch.all(policy >= 0)


def test_scalable_alphazero_policy_and_value():
    """Test forward pass returning both policy and value."""
    model = ScalableAlphaZeroGNN(
        node_feature_dim=5,
        hidden_dim=64,
        num_gin_layers=3,
        action_dim=2562,
        edge_feature_dim=6,
        mlp_layers=1
    )
    model.eval()

    # Create graph builder
    graph_builder = AbaloneGraphBuilder()

    # Create dummy node features
    node_features = torch.randn(graph_builder.num_nodes, 8)
    edge_index = graph_builder.edge_index.clone().detach()
    edge_attr = graph_builder.edge_features.clone().detach()

    graph_data = {
        'node_features': node_features,
        'edge_index': edge_index,
        'edge_attr': edge_attr
    }

    # Forward pass (policy and value)
    with torch.no_grad():
        policy, value = model(graph_data, return_value=True)

    # Check shapes
    assert policy.shape == (1, 2562)
    assert value.shape == (1, 1)

    # Check policy is valid probability distribution
    assert torch.isclose(policy.sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.all(policy >= 0)

    # Check value is in range [-1, 1] (tanh output)
    assert -1 <= value.item() <= 1


def test_scalable_alphazero_action_masking():
    """Test that action masking works correctly."""
    model = ScalableAlphaZeroGNN(
        node_feature_dim=5,
        hidden_dim=64,
        num_gin_layers=3,
        action_dim=100,  # Smaller for easier testing
        edge_feature_dim=6,
        mlp_layers=1
    )
    model.eval()

    # Create simple graph
    num_nodes = 10
    node_features = torch.randn(num_nodes, 8)
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    edge_attr = torch.randn(4, 6)

    graph_data = {
        'node_features': node_features,
        'edge_index': edge_index,
        'edge_attr': edge_attr
    }

    # Create action mask (only first 10 actions valid)
    valid_actions = torch.zeros(1, 100, dtype=torch.float)
    valid_actions[0, :10] = 1.0

    # Forward pass with mask
    with torch.no_grad():
        policy = model(graph_data, valid_actions=valid_actions, return_value=False)

    # Check that invalid actions have zero probability
    assert torch.all(policy[0, 10:] == 0)

    # Check that valid actions have non-zero probability
    assert torch.all(policy[0, :10] > 0)

    # Check probabilities sum to 1
    assert torch.isclose(policy.sum(), torch.tensor(1.0), atol=1e-5)


def test_scalable_alphazero_scalability():
    """Test that the same network works with different board sizes."""
    model = ScalableAlphaZeroGNN(
        node_feature_dim=5,
        hidden_dim=64,
        num_gin_layers=3,
        action_dim=2562,
        edge_feature_dim=6,
        mlp_layers=1
    )
    model.eval()

    # Test with different board sizes
    board_sizes = [25, 37, 49, 61]

    with torch.no_grad():
        for num_nodes in board_sizes:
            # Create simple graph
            node_features = torch.randn(num_nodes, 8)
            # Ring topology
            edges = [[i, (i+1) % (num_nodes-1)] for i in range(num_nodes-1)]
            edges += [[(i+1) % (num_nodes-1), i] for i in range(num_nodes-1)]
            edge_index = torch.tensor(edges, dtype=torch.long).t()
            edge_attr = torch.randn(edge_index.size(1), 6)

            graph_data = {
                'node_features': node_features,
                'edge_index': edge_index,
                'edge_attr': edge_attr
            }

            # Forward pass
            policy, value = model(graph_data, return_value=True)

            # Check outputs
            assert policy.shape == (1, 2562)
            assert value.shape == (1, 1)
            assert torch.isclose(policy.sum(), torch.tensor(1.0), atol=1e-5)
            assert -1 <= value.item() <= 1


def test_scalable_alphazero_batching():
    """Test batched forward pass."""
    model = ScalableAlphaZeroGNN(
        node_feature_dim=5,
        hidden_dim=64,
        num_gin_layers=3,
        action_dim=2562,
        edge_feature_dim=6,
        mlp_layers=1
    )
    model.eval()

    # Create graph builder
    graph_builder = AbaloneGraphBuilder()

    # Create batch of 3 graphs
    batch_size = 3
    node_features = torch.randn(graph_builder.num_nodes * batch_size, 8)

    # Replicate edge structure for batch
    edge_index_list = []
    edge_attr_list = []
    batch_assignment = []

    for b in range(batch_size):
        offset = b * graph_builder.num_nodes
        batch_edge_index = graph_builder.edge_index.clone() + offset
        edge_index_list.append(batch_edge_index)
        edge_attr_list.append(graph_builder.edge_features.clone())
        batch_assignment.extend([b] * graph_builder.num_nodes)

    edge_index = torch.cat(edge_index_list, dim=1)
    edge_attr = torch.cat(edge_attr_list, dim=0)
    batch = torch.tensor(batch_assignment, dtype=torch.long)

    graph_data = {
        'node_features': node_features,
        'edge_index': edge_index,
        'edge_attr': edge_attr,
        'batch': batch
    }

    # Forward pass
    with torch.no_grad():
        policy, value = model(graph_data, return_value=True)

    # Check shapes
    assert policy.shape == (batch_size, 2562)
    assert value.shape == (batch_size, 1)

    # Check each policy sums to 1
    for b in range(batch_size):
        assert torch.isclose(policy[b].sum(), torch.tensor(1.0), atol=1e-5)


def test_create_scalable_alphazero_networks():
    """Test factory function for creating ScalableAlphaZero networks."""
    policy_net, value_net = create_scalable_alphazero_networks(
        state_dim=(9, 61),
        action_dim=2562,
        hidden_dim=512,
        num_layers=3,
        dropout=0.3,
        device='cpu',
        mlp_layers=1
    )

    # Check types
    assert isinstance(policy_net, ScalableAlphaZeroPolicyNet)
    assert isinstance(value_net, ScalableAlphaZeroValueNet)

    # Check shared backbone
    assert policy_net.shared_network is value_net.shared_network

    # Check device
    assert next(policy_net.parameters()).device.type == 'cpu'
    assert next(value_net.parameters()).device.type == 'cpu'

    # Test forward pass
    graph_builder = AbaloneGraphBuilder()
    node_features = torch.randn(graph_builder.num_nodes, 8)
    edge_index = graph_builder.edge_index.clone().detach()
    edge_attr = graph_builder.edge_features.clone().detach()

    graph_data = {
        'node_features': node_features,
        'edge_index': edge_index,
        'edge_attr': edge_attr
    }

    with torch.no_grad():
        policy = policy_net(graph_data)
        value = value_net(graph_data)

    assert policy.shape == (1, 2562)
    assert value.shape == (1, 1)


def test_scalable_alphazero_gradient_flow():
    """Test that gradients flow correctly through the network."""
    model = ScalableAlphaZeroGNN(
        node_feature_dim=5,
        hidden_dim=64,
        num_gin_layers=3,
        action_dim=2562,
        edge_feature_dim=6,
        mlp_layers=1
    )

    # Create graph builder
    graph_builder = AbaloneGraphBuilder()

    # Create dummy node features
    node_features = torch.randn(graph_builder.num_nodes, 8)
    edge_index = graph_builder.edge_index.clone().detach()
    edge_attr = graph_builder.edge_features.clone().detach()

    graph_data = {
        'node_features': node_features,
        'edge_index': edge_index,
        'edge_attr': edge_attr
    }

    # Forward pass
    policy, value = model(graph_data, return_value=True)

    # Compute dummy loss
    policy_loss = -torch.log(policy[0, 0])
    value_loss = (value[0, 0] - 0.5) ** 2
    loss = policy_loss + value_loss

    # Backward pass
    loss.backward()

    # Check that gradients exist for all parameters
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"


if __name__ == '__main__':
    pytest.main([__file__]) 