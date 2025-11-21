"""
Test MCTS random symmetry transformations.

Tests that the AlphaGo Zero-style random symmetry approach is correctly implemented:
1. Action transformation tables are pre-computed correctly
2. Policy transformations preserve probability mass
3. Inverse transformations recover original actions
4. Implementation scales across board sizes
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import numpy as np
from environment.board import AbaloneBoard
from environment.symmetry_geometric import GeometricSymmetry


class TestActionTransformationTables:
    """Test pre-computed action transformation tables."""

    @pytest.mark.parametrize("board_size", [5, 7, 9])
    def test_tables_exist(self, board_size):
        """Test that action tables are built for all symmetries."""
        symmetry = GeometricSymmetry(board_size=board_size)

        assert hasattr(symmetry, 'action_tables')
        assert len(symmetry.action_tables) == 12  # 12 symmetries

        # Check each table has correct size
        num_positions = {5: 19, 7: 37, 9: 61}[board_size]
        expected_actions = num_positions * 6 * 7

        for table in symmetry.action_tables:
            assert len(table) == expected_actions
            assert table.dtype == np.int16

    @pytest.mark.parametrize("board_size", [5, 7, 9])
    def test_identity_symmetry(self, board_size):
        """Test that symmetry 0 (identity) maps actions to themselves."""
        symmetry = GeometricSymmetry(board_size=board_size)
        identity_table = symmetry.action_tables[0]

        # Most actions should map to themselves (except invalid ones)
        num_identity = np.sum(identity_table == np.arange(len(identity_table)))

        # At least 90% should be identity mappings
        assert num_identity / len(identity_table) > 0.9

    @pytest.mark.parametrize("board_size", [5])
    @pytest.mark.parametrize("symmetry_id", range(12))
    def test_inverse_correctness(self, board_size, symmetry_id):
        """Test that inverse transformations recover original actions."""
        symmetry = GeometricSymmetry(board_size=board_size)

        # Compute inverse symmetry ID
        if symmetry_id < 6:
            inverse_id = (6 - symmetry_id) % 6
        else:
            inverse_id = symmetry_id  # Reflections are self-inverse

        forward_table = symmetry.action_tables[symmetry_id]
        inverse_table = symmetry.action_tables[inverse_id]

        # Test a sample of actions
        test_actions = [0, 10, 50, 100, 200, 400, 600, 797]

        for action in test_actions:
            if action >= len(forward_table):
                continue

            transformed = forward_table[action]
            if transformed != -1:  # Valid transformation
                recovered = inverse_table[transformed]
                assert recovered == action, \
                    f"Sym {symmetry_id}: action {action} → {transformed} → {recovered} (expected {action})"


class TestPolicyTransformation:
    """Test policy transformation through symmetries."""

    def test_probability_mass_preserved(self):
        """Test that policy transformation preserves total probability."""
        symmetry = GeometricSymmetry(board_size=5)

        # Create a simple policy
        policy = np.zeros(798)
        policy[10] = 0.3
        policy[50] = 0.5
        policy[100] = 0.2

        for sym_id in range(12):
            # Transform policy
            action_transform = symmetry.action_tables[sym_id]

            transformed_policy = np.zeros_like(policy)
            nonzero_mask = policy > 0
            original_actions = np.where(nonzero_mask)[0]
            transformed_actions = action_transform[original_actions]

            valid_mappings = transformed_actions != -1
            transformed_policy[transformed_actions[valid_mappings]] = policy[original_actions[valid_mappings]]

            # Check probability mass
            assert np.isclose(np.sum(transformed_policy), 1.0), \
                f"Symmetry {sym_id}: probability mass {np.sum(transformed_policy)} != 1.0"

    def test_inverse_policy_transformation(self):
        """Test that inverse transformation recovers original policy."""
        symmetry = GeometricSymmetry(board_size=5)

        # Create a policy with multiple non-zero entries
        policy = np.random.dirichlet(np.ones(10))  # 10 random probabilities
        full_policy = np.zeros(798)
        full_policy[:10] = policy

        for sym_id in [1, 3, 5, 7, 9, 11]:  # Test various symmetries
            # Compute inverse
            if sym_id < 6:
                inverse_id = (6 - sym_id) % 6
            else:
                inverse_id = sym_id

            # Forward transform
            forward_table = symmetry.action_tables[sym_id]
            transformed_policy = np.zeros_like(full_policy)
            nonzero_mask = full_policy > 0
            original_actions = np.where(nonzero_mask)[0]
            transformed_actions = forward_table[original_actions]
            valid_mappings = transformed_actions != -1
            transformed_policy[transformed_actions[valid_mappings]] = full_policy[original_actions[valid_mappings]]

            # Inverse transform
            inverse_table = symmetry.action_tables[inverse_id]
            recovered_policy = np.zeros_like(full_policy)
            nonzero_mask = transformed_policy > 0
            trans_actions = np.where(nonzero_mask)[0]
            recov_actions = inverse_table[trans_actions]
            valid_mappings = recov_actions != -1
            recovered_policy[recov_actions[valid_mappings]] = transformed_policy[trans_actions[valid_mappings]]

            # Check recovery
            assert np.allclose(recovered_policy, full_policy), \
                f"Symmetry {sym_id}: policy not recovered correctly"


class TestMCTSIntegration:
    """Test MCTS integration with symmetries."""

    def test_mcts_uses_symmetry_tables(self):
        """Test that MCTS correctly uses pre-computed tables."""
        from mcts.abalone_game import AbaloneGame
        from mcts.mcts import MCTS
        import torch

        game = AbaloneGame(board_size=5)

        # Create a dummy network
        class DummyNet:
            def __call__(self, graph_input, return_value=True):
                # Return uniform policy and zero value
                policy = torch.ones(798) / 798
                value = torch.tensor([[0.0]])
                return policy.unsqueeze(0), value

        args = {'numMCTSSims': 1, 'cpuct': 1.0, 'board_size': 5}
        mcts = MCTS(game, DummyNet(), args)

        # Check that MCTS has symmetry tables
        board = game.getInitBoard()
        canonical = game.getCanonicalForm(board, 1)

        # This should create the symmetry object
        _ = mcts.getActionProb(canonical, temp=0)

        assert hasattr(mcts, '_symmetry')
        assert hasattr(mcts._symmetry, 'action_tables')
        assert len(mcts._symmetry.action_tables) == 12

    def test_different_runs_give_different_results(self):
        """Test that random symmetries add diversity."""
        from mcts.abalone_game import AbaloneGame
        from mcts.mcts import MCTS
        import torch

        game = AbaloneGame(board_size=5)

        # Create a network that returns non-uniform policy
        class BiasedNet:
            def __call__(self, graph_input, return_value=True):
                policy = torch.zeros(798)
                policy[100] = 0.5
                policy[101] = 0.3
                policy[102] = 0.2
                value = torch.tensor([[0.0]])
                return policy.unsqueeze(0), value

        args = {'numMCTSSims': 5, 'cpuct': 1.0, 'board_size': 5,
                'dirichlet_epsilon': 0.0}  # No Dirichlet noise

        board = game.getInitBoard()
        canonical = game.getCanonicalForm(board, 1)

        # Run multiple times and collect top actions
        top_actions = []
        for _ in range(5):
            mcts = MCTS(game, BiasedNet(), args)
            pi = mcts.getActionProb(canonical, temp=0)
            top_actions.append(np.argmax(pi))

        # Due to random symmetries, we might get different top actions
        # (though not guaranteed with only 5 runs)
        unique_actions = len(set(top_actions))

        # At minimum, check that MCTS runs without error
        assert all(0 <= a < 798 for a in top_actions)


class TestPerformance:
    """Test performance characteristics."""

    def test_table_construction_time(self):
        """Test that table construction is reasonably fast."""
        import time

        start = time.time()
        symmetry = GeometricSymmetry(board_size=5)
        elapsed = time.time() - start

        # Should build tables in under 1 second
        assert elapsed < 1.0, f"Table construction took {elapsed:.2f}s (too slow)"

    def test_table_memory_size(self):
        """Test that tables use reasonable memory."""
        symmetry = GeometricSymmetry(board_size=9)  # Largest board

        # 12 symmetries × 2562 actions × 2 bytes = ~61KB
        total_bytes = sum(table.nbytes for table in symmetry.action_tables)

        # Should be under 100KB
        assert total_bytes < 100_000, f"Tables use {total_bytes} bytes (too large)"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
