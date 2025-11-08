import numpy as np
import torch
import pytest
from environment.board import AbaloneBoard
from models.graph_builder import AbaloneGraphBuilder, GINConvWithEdgeFeatures


def test_graph_builder_initialization():
    """Test that the graph builder initializes correctly."""
    graph_builder = AbaloneGraphBuilder()
    
    # Check that the graph builder was created
    assert isinstance(graph_builder, AbaloneGraphBuilder)
    
    # Check that positions were initialized
    assert len(graph_builder.valid_positions) == 61  # Standard board has 61 positions
    
    # Check that the edge index was created with the right shape
    assert isinstance(graph_builder.edge_index, torch.Tensor)
    assert graph_builder.edge_index.shape[0] == 2  # Source and target indices
    
    # Each position has 6 directions, so should have 6*61 edges (minus some at borders)
    assert graph_builder.edge_index.shape[1] > 61 * 3  # At least 3 edges per node on average
    
    # Check that the edge features were created with the right shape
    assert isinstance(graph_builder.edge_features, torch.Tensor)
    assert graph_builder.edge_features.shape[0] == graph_builder.edge_index.shape[1]  # Same number of edges
    assert graph_builder.edge_features.shape[1] == 6  # 6 directions (one-hot encoded)


def test_build_edge_index_with_features():
    """Test that the edge index and features are correctly built."""
    graph_builder = AbaloneGraphBuilder()
    
    # Get the edge index and features
    edge_index, edge_features = graph_builder._build_edge_index_with_features()
    
    # Check that they have the right shape
    assert edge_index.shape[0] == 2  # Source and target indices
    assert edge_features.shape[0] == edge_index.shape[1]  # Same number of edges
    assert edge_features.shape[1] == 6  # 6 directions (one-hot encoded)
    
    # Check a specific edge direction encoding
    center_pos = (0, 0)
    right_neighbor = (1, 0)
    center_idx = graph_builder.position_to_index[center_pos]
    right_idx = graph_builder.position_to_index[right_neighbor]
    
    # Find the edge from center to right neighbor
    for i in range(edge_index.shape[1]):
        if edge_index[0, i] == center_idx and edge_index[1, i] == right_idx:
            # This should be the "right" direction, which has encoding [1, 0, 0, 0, 0, 0]
            assert torch.allclose(edge_features[i], torch.tensor([1., 0., 0., 0., 0., 0.]))
            break
    else:
        pytest.fail("Edge from center to right neighbor not found")


def test_build_edge_index():
    """Test that the edge index properly connects adjacent positions."""
    graph_builder = AbaloneGraphBuilder()
    
    # Get the edge index
    edge_index = graph_builder.edge_index
    
    # Check center position (0,0) is connected to its 6 neighbors
    center_pos = (0, 0)
    center_idx = graph_builder.position_to_index[center_pos]
    
    # Get all edges from center
    mask = (edge_index[0, :] == center_idx)
    center_edges = edge_index[:, mask]
    
    # Should have 6 neighbors
    assert center_edges.shape[1] == 6
    
    # Check edge connection for a specific neighbor
    right_neighbor = (1, 0)
    right_idx = graph_builder.position_to_index[right_neighbor]
    
    # Check that center is connected to right neighbor
    assert right_idx in center_edges[1, :]
    
    # Check that right neighbor is connected to center (bidirectional)
    neighbor_mask = (edge_index[0, :] == right_idx)
    neighbor_edges = edge_index[:, neighbor_mask]
    assert center_idx in neighbor_edges[1, :]


def test_state_to_graph_features():
    """Test conversion from state to graph features."""
    # Create graph builder
    graph_builder = AbaloneGraphBuilder()
    
    # Create a dummy state with known features
    dummy_state = np.zeros((9, 61), dtype=np.float32)
    
    # Get indices for test positions
    center_pos = (0, 0)
    center_idx = graph_builder.AbaloneBoard.hex_to_idx(center_pos)
    
    neighbor_pos = (1, 0)
    neighbor_idx = graph_builder.AbaloneBoard.hex_to_idx(neighbor_pos)
    
    # Set state values
    dummy_state[0, center_idx] = 1.0  # Black marble at center
    dummy_state[1, neighbor_idx] = 1.0  # White marble at neighbor
    
    # Set distance values
    for pos in graph_builder.valid_positions:
        idx = graph_builder.AbaloneBoard.hex_to_idx(pos)
        # Distance to center
        dist_to_center = (abs(pos[0]) + abs(pos[1]) + abs(-pos[0]-pos[1])) / 8.0
        # Distance to border
        dist_to_border = 1.0 - dist_to_center
        
        dummy_state[3, idx] = dist_to_center
        dummy_state[4, idx] = dist_to_border
    
    # Convert state to graph features
    features = graph_builder.state_to_graph_features(dummy_state)
    
    # Check shape
    assert features.shape == (graph_builder.num_nodes, 8)
    
    # Check center node features
    center_node_idx = graph_builder.position_to_index[center_pos]
    assert features[center_node_idx, 0] == 1.0  # Black marble
    assert features[center_node_idx, 1] == 0.0  # No white marble
    assert features[center_node_idx, 2] == 0.0  # Not empty
    assert features[center_node_idx, 3] == 0.0  # Not out of bounds
    assert features[center_node_idx, 4] == 0.0  # Distance from center is 0
    assert features[center_node_idx, 5] == 1.0  # Distance from border is 1.0
    assert features[center_node_idx, 6] == 0.0  # x coordinate is 0
    assert features[center_node_idx, 7] == 0.0  # y coordinate is 0
    
    # Check neighbor node features
    neighbor_node_idx = graph_builder.position_to_index[neighbor_pos]
    assert features[neighbor_node_idx, 0] == 0.0  # No black marble
    assert features[neighbor_node_idx, 1] == 1.0  # White marble
    assert features[neighbor_node_idx, 2] == 0.0  # Not empty
    assert features[neighbor_node_idx, 3] == 0.0  # Not out of bounds
    assert features[neighbor_node_idx, 4] > 0.0   # Distance from center > 0
    assert features[neighbor_node_idx, 5] < 1.0   # Distance from border < 1.0
    assert features[neighbor_node_idx, 6] == 1.0 / 4.0  # x coordinate is 1/4
    assert features[neighbor_node_idx, 7] == 0.0  # y coordinate is 0
    
    # Check out-of-bounds node features
    assert features[graph_builder.out_of_bounds_idx, 3] == 1.0  # Is out of bounds


def test_batch_state_to_graph():
    """Test conversion of batch of states to batch of graphs."""
    # Create graph builder
    graph_builder = AbaloneGraphBuilder()
    
    # Create two dummy states
    dummy_state1 = np.zeros((9, 61), dtype=np.float32)
    dummy_state2 = np.zeros((9, 61), dtype=np.float32)
    
    # Set some features to differentiate the states
    center_idx = graph_builder.AbaloneBoard.hex_to_idx((0, 0))
    neighbor_idx = graph_builder.AbaloneBoard.hex_to_idx((1, 0))
    
    # State 1: Black at center, White at neighbor
    dummy_state1[0, center_idx] = 1.0
    dummy_state1[1, neighbor_idx] = 1.0
    
    # State 2: White at center, Black at neighbor
    dummy_state2[1, center_idx] = 1.0
    dummy_state2[0, neighbor_idx] = 1.0
    
    # Set distance values for both states
    for state in [dummy_state1, dummy_state2]:
        for pos in graph_builder.valid_positions:
            idx = graph_builder.AbaloneBoard.hex_to_idx(pos)
            dist_to_center = (max(abs(pos[0]), abs(pos[1])) if pos[0] * pos[1] >= 0 else abs(pos[0]) + abs(pos[1])) /  4.0
            dist_to_border = 1.0 - dist_to_center
            state[3, idx] = dist_to_center
            state[4, idx] = dist_to_border
    
    # Create batch
    batch_states = np.stack([dummy_state1, dummy_state2], axis=0)
    
    # Convert to batch graph (now returns 4 values including edge features)
    node_features, edge_index, edge_attr, batch = graph_builder.batch_state_to_graph(batch_states)
    
    # Check shapes
    assert node_features.shape == (2 * graph_builder.num_nodes, 8)
    assert edge_index.shape[0] == 2
    assert edge_attr.shape[0] == edge_index.shape[1]  # Same number of edges as in edge_index
    assert edge_attr.shape[1] == 6  # 6 directions (one-hot encoded)
    assert batch.shape[0] == 2 * graph_builder.num_nodes
    
    # Check that nodes from different states are assigned to different batches
    assert torch.all(batch[:graph_builder.num_nodes] == 0)
    assert torch.all(batch[graph_builder.num_nodes:] == 1)
    
    # Check that features were copied correctly
    center_node_idx = graph_builder.position_to_index[(0, 0)]
    
    # First state: Black at center
    assert node_features[center_node_idx, 0] == 1.0
    assert node_features[center_node_idx, 1] == 0.0
    
    # Second state: White at center
    second_state_offset = graph_builder.num_nodes
    assert node_features[second_state_offset + center_node_idx, 0] == 0.0
    assert node_features[second_state_offset + center_node_idx, 1] == 1.0


def test_gin_conv_with_edge_features():
    """Test the GINConvWithEdgeFeatures layer."""
    # Create a simple GIN layer with edge features
    node_dim = 8
    edge_dim = 6
    output_dim = 16
    gin_layer = GINConvWithEdgeFeatures(node_dim, edge_dim, output_dim)
    
    # Create a small test graph
    num_nodes = 5
    node_features = torch.randn(num_nodes, node_dim)
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3, 4], 
                               [1, 0, 2, 1, 3, 2, 3]], dtype=torch.long)
    edge_attr = torch.zeros(edge_index.shape[1], edge_dim)
    # Set some edge features
    edge_attr[0, 0] = 1.0  # Direction right
    edge_attr[1, 1] = 1.0  # Direction left
    
    # Forward pass
    output = gin_layer(node_features, edge_index, edge_attr)
    
    # Check output shape
    assert output.shape == (num_nodes, output_dim)
    
    # Check that output values are reasonable (not NaN or inf)
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()


def test_gin_conv_different_aggregations():
    """Test GINConvWithEdgeFeatures with different aggregation methods."""
    # Create test data
    node_dim = 8
    edge_dim = 6
    output_dim = 16
    num_nodes = 5
    node_features = torch.randn(num_nodes, node_dim)
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3, 4], 
                               [1, 0, 2, 1, 3, 2, 3]], dtype=torch.long)
    edge_attr = torch.zeros(edge_index.shape[1], edge_dim)
    # Set some edge features
    edge_attr[0, 0] = 1.0
    edge_attr[1, 1] = 1.0
    
    # Test sum aggregation
    gin_sum = GINConvWithEdgeFeatures(node_dim, edge_dim, output_dim, aggregation='sum')
    output_sum = gin_sum(node_features, edge_index, edge_attr)
    assert output_sum.shape == (num_nodes, output_dim)
    
    # Test mean aggregation
    gin_mean = GINConvWithEdgeFeatures(node_dim, edge_dim, output_dim, aggregation='mean')
    output_mean = gin_mean(node_features, edge_index, edge_attr)
    assert output_mean.shape == (num_nodes, output_dim)
    
    # Test max aggregation
    gin_max = GINConvWithEdgeFeatures(node_dim, edge_dim, output_dim, aggregation='max')
    output_max = gin_max(node_features, edge_index, edge_attr)
    assert output_max.shape == (num_nodes, output_dim)
    
    # Sum and mean should be different
    assert not torch.allclose(output_sum, output_mean)
    
    # Sum and max should be different
    assert not torch.allclose(output_sum, output_max)
    
    # Mean and max should be different
    assert not torch.allclose(output_mean, output_max)


if __name__ == '__main__':
    pytest.main([__file__]) 