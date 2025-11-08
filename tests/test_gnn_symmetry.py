"""
Comprehensive symmetry validation framework for GNN models.

Tests whether the GNN architecture respects hexagonal symmetries:
- Node feature invariance
- Action probability equivariance
- Quantifies symmetry breaking
"""

import torch
import numpy as np
from models.gnn_model import (
    HierarchicalNodeWiseGNNPolicyNetwork,
    GlobalAwareHierarchicalGNNPolicyNetwork,
    state_to_graph
)
from environment.board import AbaloneBoard
from environment.symmetry_geometric import GeometricSymmetry
from environment.geometric_actions import encode_geometric_action
from typing import Dict, List, Tuple


class GNNSymmetryTester:
    """Framework for testing GNN symmetry properties."""

    def __init__(self, policy_network: torch.nn.Module, device='cpu'):
        """
        Initialize symmetry tester.

        Args:
            policy_network: The GNN policy network to test
            device: Device to run tests on
        """
        self.policy = policy_network
        self.device = torch.device(device)
        self.policy.to(self.device)
        self.policy.eval()  # Set to eval mode

        # Initialize components
        self.board = AbaloneBoard()
        self.symmetry = GeometricSymmetry()

    def board_state_to_gnn_input(self, board_state: np.ndarray) -> Dict[str, torch.Tensor]:
        """
        Convert a board state to GNN input format using the existing state_to_graph function.

        Args:
            board_state: Flat board array [61] with 0=empty, 1=black, 2=white

        Returns:
            Dictionary with node_features, edge_index, edge_attr
        """
        # Get full state from board
        self.board._board = board_state.copy()
        full_state = self.board.get_state(fast_mode=False)  # [9, 61]

        # Use the existing state_to_graph function
        graph_dict = state_to_graph(full_state)

        # Move to device
        return {
            'node_features': graph_dict['node_features'].to(self.device),
            'edge_index': graph_dict['edge_index'].to(self.device),
            'edge_attr': graph_dict['edge_attr'].to(self.device)
        }

    def get_action_probabilities(self, board_state: np.ndarray) -> np.ndarray:
        """
        Get action probabilities from the policy network.

        Args:
            board_state: Flat board array [61]

        Returns:
            Action probabilities [2562]
        """
        with torch.no_grad():
            gnn_input = self.board_state_to_gnn_input(board_state)
            probs = self.policy(gnn_input)  # Returns probabilities
            return probs.cpu().numpy().flatten()

    def test_rotation_equivariance(self, board_state: np.ndarray, rotation: int) -> Dict[str, float]:
        """
        Test equivariance under rotation.

        For a rotation R, we want: policy(R(state)) ≈ R(policy(state))

        Args:
            board_state: Original board state [61]
            rotation: Number of 60° rotations (0-5)

        Returns:
            Dictionary with metrics
        """
        # Get original action probabilities
        probs_original = self.get_action_probabilities(board_state)

        # Rotate the state
        state_rotated = self.symmetry.rotate_board_state(board_state, rotation)

        # Get probabilities on rotated state
        probs_on_rotated = self.get_action_probabilities(state_rotated)

        # Manually rotate the original probabilities
        probs_rotated = np.zeros_like(probs_original)
        for action in range(2562):
            rotated_action = self.symmetry.rotate_geometric_action(action, rotation)
            if rotated_action != -1:
                probs_rotated[rotated_action] = probs_original[action]

        # Compute metrics
        # L2 difference
        l2_diff = np.linalg.norm(probs_on_rotated - probs_rotated)

        # KL divergence (add small epsilon to avoid log(0))
        eps = 1e-10
        kl_div = np.sum(probs_on_rotated * np.log((probs_on_rotated + eps) / (probs_rotated + eps)))

        # Cosine similarity
        cosine_sim = np.dot(probs_on_rotated, probs_rotated) / (
            np.linalg.norm(probs_on_rotated) * np.linalg.norm(probs_rotated) + eps
        )

        # Top-5 action agreement
        top5_original = set(np.argsort(probs_rotated)[-5:])
        top5_rotated = set(np.argsort(probs_on_rotated)[-5:])
        top5_agreement = len(top5_original & top5_rotated) / 5.0

        return {
            'l2_distance': l2_diff,
            'kl_divergence': kl_div,
            'cosine_similarity': cosine_sim,
            'top5_agreement': top5_agreement
        }

    def test_reflection_equivariance(self, board_state: np.ndarray) -> Dict[str, float]:
        """
        Test equivariance under reflection.

        Args:
            board_state: Original board state [61]

        Returns:
            Dictionary with metrics
        """
        # Get original action probabilities
        probs_original = self.get_action_probabilities(board_state)

        # Reflect the state
        state_reflected = self.symmetry.reflect_board_state(board_state)

        # Get probabilities on reflected state
        probs_on_reflected = self.get_action_probabilities(state_reflected)

        # Manually reflect the original probabilities
        probs_reflected = np.zeros_like(probs_original)
        for action in range(2562):
            reflected_action = self.symmetry.reflect_geometric_action(action)
            if reflected_action != -1:
                probs_reflected[reflected_action] = probs_original[action]

        # Compute same metrics as rotation
        eps = 1e-10
        l2_diff = np.linalg.norm(probs_on_reflected - probs_reflected)
        kl_div = np.sum(probs_on_reflected * np.log((probs_on_reflected + eps) / (probs_reflected + eps)))
        cosine_sim = np.dot(probs_on_reflected, probs_reflected) / (
            np.linalg.norm(probs_on_reflected) * np.linalg.norm(probs_reflected) + eps
        )

        top5_original = set(np.argsort(probs_reflected)[-5:])
        top5_reflected = set(np.argsort(probs_on_reflected)[-5:])
        top5_agreement = len(top5_original & top5_reflected) / 5.0

        return {
            'l2_distance': l2_diff,
            'kl_divergence': kl_div,
            'cosine_similarity': cosine_sim,
            'top5_agreement': top5_agreement
        }

    def test_all_symmetries(self, board_state: np.ndarray) -> Dict[int, Dict[str, float]]:
        """
        Test all 12 symmetries.

        Args:
            board_state: Board state to test [61]

        Returns:
            Dictionary mapping symmetry_id to metrics
        """
        results = {}

        # Test 6 rotations
        for rotation in range(6):
            results[rotation] = self.test_rotation_equivariance(board_state, rotation)
            results[rotation]['type'] = f'rotation_{rotation * 60}°'

        # Test 6 reflections (reflection + rotation)
        for rotation in range(6):
            # Apply reflection
            state_reflected = self.symmetry.reflect_board_state(board_state)
            # Then rotation
            if rotation > 0:
                state_reflected = self.symmetry.rotate_board_state(state_reflected, rotation)

            # Test this transformed state
            probs_original = self.get_action_probabilities(board_state)
            probs_transformed = self.get_action_probabilities(state_reflected)

            # Transform probabilities manually
            probs_expected = np.zeros_like(probs_original)
            for action in range(2562):
                # First reflect the action
                reflected_action = self.symmetry.reflect_geometric_action(action)
                # Then rotate if needed
                if rotation > 0 and reflected_action != -1:
                    transformed_action = self.symmetry.rotate_geometric_action(reflected_action, rotation)
                else:
                    transformed_action = reflected_action

                if transformed_action != -1:
                    probs_expected[transformed_action] = probs_original[action]

            # Compute metrics
            eps = 1e-10
            l2_diff = np.linalg.norm(probs_transformed - probs_expected)
            kl_div = np.sum(probs_transformed * np.log((probs_transformed + eps) / (probs_expected + eps)))
            cosine_sim = np.dot(probs_transformed, probs_expected) / (
                np.linalg.norm(probs_transformed) * np.linalg.norm(probs_expected) + eps
            )

            top5_expected = set(np.argsort(probs_expected)[-5:])
            top5_transformed = set(np.argsort(probs_transformed)[-5:])
            top5_agreement = len(top5_expected & top5_transformed) / 5.0

            results[6 + rotation] = {
                'l2_distance': l2_diff,
                'kl_divergence': kl_div,
                'cosine_similarity': cosine_sim,
                'top5_agreement': top5_agreement,
                'type': f'reflection+rotation_{rotation * 60}°'
            }

        return results

    def compute_symmetry_breaking_score(self, board_states: List[np.ndarray]) -> Dict[str, float]:
        """
        Compute overall symmetry breaking score across multiple board states.

        Lower score = better symmetry preservation.

        Args:
            board_states: List of board states to test

        Returns:
            Dictionary with aggregated metrics
        """
        all_l2 = []
        all_kl = []
        all_cosine = []
        all_top5 = []

        for board_state in board_states:
            results = self.test_all_symmetries(board_state)

            for symmetry_id, metrics in results.items():
                if symmetry_id == 0:
                    continue  # Skip identity (should be perfect)

                all_l2.append(metrics['l2_distance'])
                all_kl.append(metrics['kl_divergence'])
                all_cosine.append(metrics['cosine_similarity'])
                all_top5.append(metrics['top5_agreement'])

        return {
            'mean_l2_distance': np.mean(all_l2),
            'std_l2_distance': np.std(all_l2),
            'mean_kl_divergence': np.mean(all_kl),
            'mean_cosine_similarity': np.mean(all_cosine),
            'mean_top5_agreement': np.mean(all_top5),
            'symmetry_breaking_score': np.mean(all_l2)  # Primary metric
        }


def run_comprehensive_symmetry_tests():
    """Run comprehensive symmetry tests on the GNN models."""
    print("="*80)
    print("GNN SYMMETRY VALIDATION FRAMEWORK")
    print("="*80)

    # Create policy network
    print("\nInitializing HierarchicalNodeWiseGNNPolicyNetwork...")
    policy = HierarchicalNodeWiseGNNPolicyNetwork(
        hidden_dim=16,
        num_layers=3,
        action_dim=2562
    )
    policy.setup_graph_components('cpu')

    # Create tester
    tester = GNNSymmetryTester(policy, device='cpu')

    # Generate test board states
    print("\nGenerating test board states...")
    board = AbaloneBoard()

    test_states = []

    # 1. Initial position
    board.initialize_board()
    test_states.append(board._board.copy())

    # 2. Slightly perturbed positions (move a few marbles)
    for _ in range(3):
        board.initialize_board()
        # Make a few random valid moves
        for _ in range(np.random.randint(1, 5)):
            valid_moves = board.get_valid_moves(1)
            valid_indices = np.argwhere(valid_moves)
            if len(valid_indices) > 0:
                idx = valid_indices[np.random.randint(len(valid_indices))]
                board.make_move(idx[0], idx[1], idx[2])
        test_states.append(board._board.copy())

    print(f"Generated {len(test_states)} test states")

    # Test first state in detail
    print("\n" + "="*80)
    print("DETAILED TEST: Initial Board Position")
    print("="*80)

    state = test_states[0]
    print("\n1. Testing 6 rotations...")
    for rotation in range(1, 6):  # Skip 0 (identity)
        metrics = tester.test_rotation_equivariance(state, rotation)
        print(f"\n   Rotation {rotation * 60}°:")
        print(f"     L2 distance:       {metrics['l2_distance']:.6f}")
        print(f"     KL divergence:     {metrics['kl_divergence']:.6f}")
        print(f"     Cosine similarity: {metrics['cosine_similarity']:.6f}")
        print(f"     Top-5 agreement:   {metrics['top5_agreement']:.2%}")

    print("\n2. Testing reflection...")
    metrics = tester.test_reflection_equivariance(state)
    print(f"     L2 distance:       {metrics['l2_distance']:.6f}")
    print(f"     KL divergence:     {metrics['kl_divergence']:.6f}")
    print(f"     Cosine similarity: {metrics['cosine_similarity']:.6f}")
    print(f"     Top-5 agreement:   {metrics['top5_agreement']:.2%}")

    # Compute overall symmetry breaking score
    print("\n" + "="*80)
    print("OVERALL SYMMETRY BREAKING SCORE")
    print("="*80)

    scores = tester.compute_symmetry_breaking_score(test_states)
    print(f"\nMean L2 distance:       {scores['mean_l2_distance']:.6f} ± {scores['std_l2_distance']:.6f}")
    print(f"Mean KL divergence:     {scores['mean_kl_divergence']:.6f}")
    print(f"Mean cosine similarity: {scores['mean_cosine_similarity']:.6f}")
    print(f"Mean top-5 agreement:   {scores['mean_top5_agreement']:.2%}")
    print(f"\n→ Symmetry Breaking Score: {scores['symmetry_breaking_score']:.6f}")

    print("\n" + "="*80)
    print("INTERPRETATION")
    print("="*80)

    if scores['symmetry_breaking_score'] < 0.01:
        print("✓ EXCELLENT: Network respects symmetries well (nearly equivariant)")
    elif scores['symmetry_breaking_score'] < 0.1:
        print("⚠ MODERATE: Network partially respects symmetries (some breaking)")
    else:
        print("✗ POOR: Network significantly breaks symmetries")

    print("\nExpected causes of symmetry breaking:")
    print("  1. Absolute position coordinates in node features")
    print("  2. Non-equivariant message passing")
    print("  3. Shared action head without direction-specific structure")

    print("\n" + "="*80)


if __name__ == "__main__":
    run_comprehensive_symmetry_tests()
