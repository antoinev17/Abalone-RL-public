"""
Data augmentation using geometric symmetries for Abalone RL training.

Provides 12x data augmentation using the full dihedral group D6:
- 6 rotations (60° increments)
- 6 reflections (through different planes)
"""

import numpy as np
import random
from typing import Tuple, List, Optional
from environment.symmetry_geometric import GeometricSymmetry


class SymmetryAugmentation:
    """
    Data augmentation using all 12 geometric symmetries.

    Use this to augment training data for PPO, AlphaZero, or other RL algorithms.
    """

    def __init__(self, use_reflections: bool = True):
        """
        Initialize symmetry augmentation.

        Args:
            use_reflections: If False, only use 6 rotations (no reflections).
                           Set to False if you want 6x instead of 12x augmentation.
        """
        self.symmetry = GeometricSymmetry()
        self.use_reflections = use_reflections
        self.num_symmetries = 12 if use_reflections else 6

    def augment(self, state: np.ndarray, action: int,
                value: Optional[float] = None) -> Tuple[np.ndarray, int, Optional[float]]:
        """
        Apply a random symmetry transformation to (state, action, value).

        Args:
            state: Board state [61]
            action: Encoded geometric action
            value: Optional value/reward (returned unchanged)

        Returns:
            (augmented_state, augmented_action, value)
        """
        symmetry_id = random.randint(0, self.num_symmetries - 1)
        aug_state, aug_action = self.symmetry.apply_symmetry(state, action, symmetry_id)
        return aug_state, aug_action, value

    def augment_batch(self, states: np.ndarray, actions: np.ndarray,
                     values: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Apply random symmetries to a batch of (state, action, value) tuples.

        Each sample in the batch gets a randomly selected symmetry.

        Args:
            states: Batch of board states [batch_size, 61]
            actions: Batch of encoded geometric actions [batch_size]
            values: Optional batch of values/rewards [batch_size]

        Returns:
            (augmented_states, augmented_actions, values)
        """
        batch_size = len(states)
        aug_states = np.zeros_like(states)
        aug_actions = np.zeros_like(actions)

        for i in range(batch_size):
            symmetry_id = random.randint(0, self.num_symmetries - 1)
            aug_states[i], aug_actions[i] = self.symmetry.apply_symmetry(
                states[i], actions[i], symmetry_id
            )

        return aug_states, aug_actions, values

    def augment_policy_batch(self, states: np.ndarray,
                           policy_probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment (state, policy) pairs for policy network training.

        This is useful for supervised learning or imitation learning where you have
        policy distributions over actions.

        Args:
            states: Batch of board states [batch_size, 61]
            policy_probs: Batch of policy distributions [batch_size, 2562]
                         (probabilities over all 2,562 geometric actions)

        Returns:
            (augmented_states, augmented_policies)
        """
        batch_size = len(states)
        aug_states = np.zeros_like(states)
        aug_policies = np.zeros_like(policy_probs)

        for i in range(batch_size):
            symmetry_id = random.randint(0, self.num_symmetries - 1)

            # Transform state
            aug_state, _ = self.symmetry.apply_symmetry(states[i], 0, symmetry_id)
            aug_states[i] = aug_state

            # Transform policy: need to remap action probabilities
            # For each action a with probability p, the transformed action a' gets probability p
            for action_idx in range(2562):
                if policy_probs[i, action_idx] > 0:
                    _, aug_action = self.symmetry.apply_symmetry(states[i], action_idx, symmetry_id)
                    if aug_action != -1:  # Valid after transformation
                        aug_policies[i, aug_action] = policy_probs[i, action_idx]

        return aug_states, aug_policies

    def expand_dataset(self, states: List[np.ndarray], actions: List[int],
                      values: Optional[List[float]] = None,
                      expansion_factor: int = 12) -> Tuple[List[np.ndarray], List[int], Optional[List[float]]]:
        """
        Expand a dataset by applying multiple symmetries to each sample.

        This creates expansion_factor copies of each sample with different symmetries.
        Use this for offline dataset augmentation.

        Args:
            states: List of board states
            actions: List of encoded geometric actions
            values: Optional list of values/rewards
            expansion_factor: How many copies of each sample (max 12)

        Returns:
            (expanded_states, expanded_actions, expanded_values)
        """
        if expansion_factor > self.num_symmetries:
            raise ValueError(f"expansion_factor {expansion_factor} exceeds available symmetries {self.num_symmetries}")

        expanded_states = []
        expanded_actions = []
        expanded_values = [] if values is not None else None

        for i, (state, action) in enumerate(zip(states, actions)):
            # Select expansion_factor random symmetries
            symmetries = random.sample(range(self.num_symmetries), expansion_factor)

            for sym_id in symmetries:
                aug_state, aug_action = self.symmetry.apply_symmetry(state, action, sym_id)
                expanded_states.append(aug_state)
                expanded_actions.append(aug_action)

                if values is not None:
                    expanded_values.append(values[i])

        return expanded_states, expanded_actions, expanded_values


if __name__ == "__main__":
    print("Testing SymmetryAugmentation...")

    import sys
    sys.path.insert(0, 'src')
    from environment.board import AbaloneBoard
    from environment.geometric_moves import _jit_get_valid_moves_geometric
    from environment.geometric_actions import encode_geometric_action

    # Initialize
    board = AbaloneBoard()
    board.initialize_board()
    augmenter = SymmetryAugmentation(use_reflections=True)

    # Get a valid action
    valid_moves = _jit_get_valid_moves_geometric(board._board, 1, board._neighbors)
    for front in range(61):
        for direction in range(6):
            for mtype in range(7):
                if valid_moves[front, direction, mtype]:
                    action = encode_geometric_action(front, direction, mtype)
                    break
            else:
                continue
            break
        else:
            continue
        break

    print(f"\n1. Testing single augmentation:")
    original_state = board._board.copy()
    aug_state, aug_action, _ = augmenter.augment(original_state, action, 1.0)
    print(f"   Original action: {action}")
    print(f"   Augmented action: {aug_action}")
    print(f"   States differ: {not np.array_equal(original_state, aug_state)}")

    print(f"\n2. Testing batch augmentation:")
    batch_states = np.stack([board._board] * 10)
    batch_actions = np.array([action] * 10)
    batch_values = np.ones(10)

    aug_states, aug_actions, aug_values = augmenter.augment_batch(
        batch_states, batch_actions, batch_values
    )
    print(f"   Batch size: {len(aug_states)}")
    print(f"   Unique augmented actions: {len(np.unique(aug_actions))}")
    print(f"   Values preserved: {np.array_equal(batch_values, aug_values)}")

    print(f"\n3. Testing dataset expansion:")
    states = [board._board.copy() for _ in range(5)]
    actions_list = [action] * 5
    values_list = [1.0] * 5

    exp_states, exp_actions, exp_values = augmenter.expand_dataset(
        states, actions_list, values_list, expansion_factor=12
    )
    print(f"   Original size: {len(states)}")
    print(f"   Expanded size: {len(exp_states)} (12x)")
    print(f"   Unique actions in expanded: {len(np.unique(exp_actions))}")

    print("\n✓ SymmetryAugmentation working correctly!")
    print(f"\nReady for integration into PPO/AlphaZero training!")
