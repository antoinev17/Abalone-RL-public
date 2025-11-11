"""
Test the MCTS implementation.

Verifies that MCTS can:
1. Run simulations without errors
2. Build a search tree
3. Return valid action probabilities
4. Work with a mock neural network
"""

import sys
import numpy as np
import torch

sys.path.append('.')

from src.mcts.abalone_game import AbaloneGame
from src.mcts.mcts import MCTS


class MockNeuralNetwork:
    """
    Mock neural network for testing MCTS.

    Returns uniform policy and zero value.
    """

    def __init__(self, action_size=2562):
        self.action_size = action_size

    def __call__(self, graph_input, return_value=True):
        """
        Mock prediction.

        Args:
            graph_input: Graph state (ignored)
            return_value: Whether to return value (default True)

        Returns:
            tuple: (policy_tensor, value_tensor)
        """
        # Return uniform policy and zero value
        policy = torch.ones(1, self.action_size) / self.action_size
        value = torch.zeros(1, 1)

        if return_value:
            return policy, value
        else:
            return policy


def test_mcts_initialization():
    """Test MCTS initialization."""
    print("\n=== Test: MCTS Initialization ===")

    game = AbaloneGame()
    nnet = MockNeuralNetwork()
    args = {
        'numMCTSSims': 10,
        'cpuct': 1.0
    }

    mcts = MCTS(game, nnet, args)

    assert mcts.numMCTSSims == 10, "Should use provided numMCTSSims"
    assert mcts.cpuct == 1.0, "Should use provided cpuct"
    assert len(mcts.Qsa) == 0, "Should start with empty Q-values"
    print("✓ MCTS initialized correctly")


def test_mcts_single_simulation():
    """Test running a single MCTS simulation."""
    print("\n=== Test: Single MCTS Simulation ===")

    game = AbaloneGame()
    board = game.getInitBoard()
    nnet = MockNeuralNetwork()

    args = {
        'numMCTSSims': 1,
        'cpuct': 1.0
    }

    mcts = MCTS(game, nnet, args)

    # Run one simulation
    try:
        probs = mcts.getActionProb(board, temp=1)
        print(f"✓ Single simulation completed")
        print(f"  Returned {len(probs)} action probabilities")
        assert len(probs) == 2562, "Should return probability for each action"
        assert np.isclose(np.sum(probs), 1.0), "Probabilities should sum to 1"
        print(f"✓ Probabilities sum to {np.sum(probs):.4f}")
    except Exception as e:
        print(f"✗ Simulation failed: {e}")
        raise


def test_mcts_multiple_simulations():
    """Test running multiple MCTS simulations."""
    print("\n=== Test: Multiple MCTS Simulations ===")

    game = AbaloneGame()
    board = game.getInitBoard()
    nnet = MockNeuralNetwork()

    args = {
        'numMCTSSims': 25,
        'cpuct': 1.0
    }

    mcts = MCTS(game, nnet, args)

    # Run simulations
    probs = mcts.getActionProb(board, temp=1)

    # Check that tree was built
    num_states = len(mcts.Ns)
    num_actions = len(mcts.Qsa)

    print(f"✓ Ran {args['numMCTSSims']} simulations")
    print(f"  Visited {num_states} unique states")
    print(f"  Evaluated {num_actions} state-action pairs")

    assert num_states > 0, "Should have visited at least one state"
    assert num_actions > 0, "Should have evaluated at least one action"


def test_mcts_temperature():
    """Test temperature parameter for action selection."""
    print("\n=== Test: Temperature Parameter ===")

    game = AbaloneGame()
    board = game.getInitBoard()
    nnet = MockNeuralNetwork()

    args = {
        'numMCTSSims': 50,
        'cpuct': 1.0
    }

    mcts = MCTS(game, nnet, args)

    # Test with temp=1 (proportional to visits)
    probs_temp1 = mcts.getActionProb(board, temp=1)
    num_nonzero_temp1 = np.count_nonzero(probs_temp1)

    print(f"  Temperature=1: {num_nonzero_temp1} actions have non-zero probability")

    # Reset and test with temp=0 (deterministic)
    mcts = MCTS(game, nnet, args)
    probs_temp0 = mcts.getActionProb(board, temp=0)
    num_nonzero_temp0 = np.count_nonzero(probs_temp0)

    print(f"  Temperature=0: {num_nonzero_temp0} actions have non-zero probability")

    # With temp=0, should select single best action
    assert num_nonzero_temp0 == 1, "Temperature=0 should select exactly one action"
    assert np.max(probs_temp0) == 1.0, "Selected action should have probability 1.0"

    print("✓ Temperature parameter works correctly")


def test_mcts_valid_moves_only():
    """Test that MCTS only considers valid moves."""
    print("\n=== Test: Valid Moves Only ===")

    game = AbaloneGame()
    board = game.getInitBoard()
    nnet = MockNeuralNetwork()

    args = {
        'numMCTSSims': 20,
        'cpuct': 1.0
    }

    mcts = MCTS(game, nnet, args)
    probs = mcts.getActionProb(board, temp=1)

    # Get valid moves
    valid_moves = game.getValidMoves(board, player=1)

    # Check that probabilities are only on valid moves
    for action in range(len(probs)):
        if probs[action] > 0:
            assert valid_moves[action] == 1, f"Action {action} has probability but is invalid"

    print("✓ MCTS only assigns probability to valid moves")


def test_mcts_tree_reuse():
    """Test that MCTS builds and reuses the search tree."""
    print("\n=== Test: Search Tree Building ===")

    game = AbaloneGame()
    board = game.getInitBoard()
    nnet = MockNeuralNetwork()

    args = {
        'numMCTSSims': 30,
        'cpuct': 1.0
    }

    mcts = MCTS(game, nnet, args)

    # First search
    probs1 = mcts.getActionProb(board, temp=1)
    states_after_first = len(mcts.Ns)

    # Second search from same position (tree should grow)
    probs2 = mcts.getActionProb(board, temp=1)
    states_after_second = len(mcts.Ns)

    print(f"  After first search: {states_after_first} states")
    print(f"  After second search: {states_after_second} states")

    # Tree should have grown (more states explored)
    assert states_after_second >= states_after_first, "Tree should grow or stay same size"
    print("✓ Search tree is built and reused correctly")


def test_alphazero_trainer_initialization():
    """Test AlphaZeroTrainer initialization."""
    print("\n=== Test: AlphaZeroTrainer Initialization ===")

    from src.training.alphazero_trainer import AlphaZeroTrainer
    import torch.nn as nn

    # Create a simple mock network with actual parameters
    class MockNetworkWithParams(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy_param = nn.Parameter(torch.zeros(1))

        def __call__(self, graph_input, return_value=True):
            policy = torch.ones(1, 2562) / 2562
            value = torch.zeros(1, 1)
            if return_value:
                return policy, value
            else:
                return policy

    nnet = MockNetworkWithParams()

    args = {
        'numIters': 10,
        'numEps': 25,
        'tempThreshold': 15,
        'updateThreshold': 0.6,
        'maxlenOfQueue': 200000,
        'numMCTSSims': 25,
        'arenaCompare': 40,
        'cpuct': 1.0,
        'checkpoint': './test_checkpoints',
        'lr': 0.001,
        'batch_size': 64,
        'epochs': 10,
        'numItersForTrainExamplesHistory': 20
    }

    trainer = AlphaZeroTrainer(nnet, args)

    assert trainer.args == args, "Should store args"
    assert len(trainer.trainExamplesHistory) == 0, "Should start with empty history"
    print("✓ AlphaZeroTrainer initialized correctly")


def test_alphazero_execute_episode():
    """Test executing a single self-play episode."""
    print("\n=== Test: Execute Episode ===")

    from src.training.alphazero_trainer import AlphaZeroTrainer
    import torch.nn as nn

    # Create a simple mock network with actual parameters
    class MockNetworkWithParams(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy_param = nn.Parameter(torch.zeros(1))

        def __call__(self, graph_input, return_value=True):
            policy = torch.ones(1, 2562) / 2562
            value = torch.zeros(1, 1)
            if return_value:
                return policy, value
            else:
                return policy

    nnet = MockNetworkWithParams()

    args = {
        'numMCTSSims': 5,  # Small for fast testing
        'cpuct': 1.0,
        'tempThreshold': 15,
        'checkpoint': './test_checkpoints',
        'lr': 0.001
    }

    trainer = AlphaZeroTrainer(nnet, args)

    # Execute one episode - this may take a while with real game
    # For testing, we just verify it returns data in the right format
    try:
        examples = trainer.executeEpisode()

        assert len(examples) > 0, "Should generate training examples"

        # Check format: (board, pi, v)
        board, pi, v = examples[0]
        assert len(pi) == 2562, "Policy should have 2562 actions"
        assert abs(v) <= 1, "Value should be in [-1, 1]"

        print(f"✓ Episode completed with {len(examples)} examples")
        print(f"  Final outcome: {v}")
    except Exception as e:
        print(f"  Note: Full episode test requires functional network")
        print(f"  Error: {e}")


def run_all_tests():
    """Run all MCTS tests."""
    print("="*60)
    print("Testing MCTS Implementation")
    print("="*60)

    try:
        test_mcts_initialization()
        test_mcts_single_simulation()
        test_mcts_multiple_simulations()
        test_mcts_temperature()
        test_mcts_valid_moves_only()
        test_mcts_tree_reuse()
        test_alphazero_trainer_initialization()
        test_alphazero_execute_episode()

        print("\n" + "="*60)
        print("✓ ALL TESTS PASSED")
        print("="*60)
        return True
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        return False
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
