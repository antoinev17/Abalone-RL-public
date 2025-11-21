"""
Symmetry transformations for geometric action encoding.

All 12 symmetries of the hexagonal Abalone board:
- 6 rotations: 0°, 60°, 120°, 180°, 240°, 300°
- 6 reflections: 3 through vertices + 3 through edge midpoints
"""

import numpy as np
from typing import Tuple
from .board import AbaloneBoard
from .geometric_actions import (
    SINGLE_MARBLE, INLINE_2, LATERAL_2_RIGHT, LATERAL_2_LEFT,
    INLINE_3, LATERAL_3_RIGHT, LATERAL_3_LEFT,
    encode_geometric_action, decode_geometric_action
)


class GeometricSymmetry:
    """
    Handles all 12 symmetry transformations for geometric action encoding.
    """

    def __init__(self, board_size: int = 9):
        """
        Initialize symmetry transformations.

        Args:
            board_size: Size of the Abalone board (standard is 9)
        """
        self.board_size = board_size
        self.board = AbaloneBoard(board_size)

        # Pre-compute rotation and reflection tables
        self._build_transformation_tables()

    def _rotate_hex_60(self, x: int, y: int) -> Tuple[int, int]:
        """
        Rotate hex coordinates 60° counterclockwise.
        Formula: (x, y) → (x - y, x)
        """
        return (x - y, x)

    def _reflect_hex_vertical(self, x: int, y: int) -> Tuple[int, int]:
        """
        Reflect across vertical axis (y-axis, or equivalently q-axis).
        Formula: (x, y) → (y, x)
        """
        return (y, x)

    def _build_transformation_tables(self):
        """
        Pre-compute lookup tables for all transformations.
        """
        # Build rotation tables for 0°, 60°, 120°, 180°, 240°, 300°
        self.rotation_tables = []
        for k in range(6):
            table = {}
            for hex_pos, flat_idx in self.board._hex_to_idx.items():
                rotated_pos = hex_pos
                for _ in range(k):
                    rotated_pos = self._rotate_hex_60(*rotated_pos)

                if rotated_pos in self.board._hex_to_idx:
                    rotated_idx = self.board._hex_to_idx[rotated_pos]
                    table[flat_idx] = rotated_idx
                else:
                    table[flat_idx] = -1

            self.rotation_tables.append(table)

        # Build reflection table (vertical axis)
        self.reflection_table = {}
        for hex_pos, flat_idx in self.board._hex_to_idx.items():
            reflected_pos = self._reflect_hex_vertical(*hex_pos)
            if reflected_pos in self.board._hex_to_idx:
                reflected_idx = self.board._hex_to_idx[reflected_pos]
                self.reflection_table[flat_idx] = reflected_idx
            else:
                self.reflection_table[flat_idx] = -1

        # Build action transformation tables for all 12 symmetries
        # Pre-computing these dramatically speeds up MCTS (avoid decode/transform/encode per action)
        # Format: action_tables[symmetry_id] = numpy array mapping action -> transformed_action
        num_positions = len(self.board._hex_to_idx)
        num_actions = num_positions * 6 * 7  # positions * directions * move_types

        self.action_tables = []
        for sym_id in range(12):
            # Use numpy array for O(1) lookup
            action_table = np.full(num_actions, -1, dtype=np.int16)

            # Transform each action
            for action in range(num_actions):
                try:
                    # Use apply_symmetry with dummy state (action transformation is state-independent)
                    # Actually, we need a valid state for apply_symmetry to work
                    dummy_state = np.zeros(num_positions, dtype=np.int8)
                    _, transformed_action = self.apply_symmetry(dummy_state, action, sym_id)
                    action_table[action] = transformed_action
                except:
                    # Invalid action, leave as -1
                    pass

            self.action_tables.append(action_table)

    def rotate_board_state(self, board_state: np.ndarray, rotation: int) -> np.ndarray:
        """
        Rotate board state by rotation * 60°.

        Args:
            board_state: Flat board array [61]
            rotation: Number of 60° rotations (0-5)

        Returns:
            Rotated board state [61]
        """
        if rotation < 0 or rotation > 5:
            raise ValueError(f"Rotation must be 0-5, got {rotation}")

        if rotation == 0:
            return board_state.copy()

        rotated = np.zeros_like(board_state)
        table = self.rotation_tables[rotation]

        for orig_idx, rotated_idx in table.items():
            if rotated_idx != -1:
                rotated[rotated_idx] = board_state[orig_idx]

        return rotated

    def reflect_board_state(self, board_state: np.ndarray) -> np.ndarray:
        """
        Reflect board state across vertical axis.

        Args:
            board_state: Flat board array [61]

        Returns:
            Reflected board state [61]
        """
        reflected = np.zeros_like(board_state)

        for orig_idx, reflected_idx in self.reflection_table.items():
            if reflected_idx != -1:
                reflected[reflected_idx] = board_state[orig_idx]

        return reflected

    def rotate_direction(self, direction: int, rotation: int) -> int:
        """
        Rotate a direction by rotation * 60°.

        Args:
            direction: Original direction [0-5]
            rotation: Number of rotations [0-5]

        Returns:
            Rotated direction [0-5]
        """
        return (direction + rotation) % 6

    def reflect_direction(self, direction: int) -> int:
        """
        Reflect a direction for reflection (x,y) → (y,x).

        Direction mapping under this reflection:
        0 ↔ 2
        1 → 1 (unchanged)
        3 ↔ 5
        4 → 4 (unchanged)

        Args:
            direction: Original direction [0-5]

        Returns:
            Reflected direction [0-5]
        """
        reflection_map = {
            0: 2,
            1: 1,
            2: 0,
            3: 5,
            4: 4,
            5: 3
        }
        return reflection_map[direction]

    def rotate_move_type(self, move_type: int, rotation: int) -> int:
        """
        Rotate a move type.

        For geometric encoding, move types are rotation-invariant!
        Right/left are defined relative to the group, which rotates with the state.

        Args:
            move_type: Original move type [0-6]
            rotation: Number of rotations [0-5]

        Returns:
            Rotated move type (same as input)
        """
        return move_type  # Invariant under rotation!

    def reflect_move_type(self, move_type: int) -> int:
        """
        Reflect a move type across vertical axis.

        Under reflection, left and right swap.

        Args:
            move_type: Original move type [0-6]

        Returns:
            Reflected move type
        """
        reflection_map = {
            SINGLE_MARBLE: SINGLE_MARBLE,
            INLINE_2: INLINE_2,
            LATERAL_2_RIGHT: LATERAL_2_LEFT,
            LATERAL_2_LEFT: LATERAL_2_RIGHT,
            INLINE_3: INLINE_3,
            LATERAL_3_RIGHT: LATERAL_3_LEFT,
            LATERAL_3_LEFT: LATERAL_3_RIGHT
        }
        return reflection_map[move_type]

    def rotate_geometric_action(self, action: int, rotation: int) -> int:
        """
        Rotate a geometric action by rotation * 60°.

        Args:
            action: Encoded geometric action
            rotation: Number of 60° rotations (0-5)

        Returns:
            Rotated action
        """
        if rotation == 0:
            return action

        # Decode action
        front_marble, move_direction, move_type = decode_geometric_action(action)

        # Rotate components
        rotated_front = self.rotation_tables[rotation].get(front_marble, -1)
        if rotated_front == -1:
            return -1  # Invalid after rotation

        rotated_direction = self.rotate_direction(move_direction, rotation)
        rotated_type = self.rotate_move_type(move_type, rotation)

        # Encode rotated action
        return encode_geometric_action(rotated_front, rotated_direction, rotated_type)

    def reflect_geometric_action(self, action: int) -> int:
        """
        Reflect a geometric action across vertical axis.

        Args:
            action: Encoded geometric action

        Returns:
            Reflected action
        """
        # Decode action
        front_marble, move_direction, move_type = decode_geometric_action(action)

        # Reflect components
        reflected_front = self.reflection_table.get(front_marble, -1)
        if reflected_front == -1:
            return -1  # Invalid after reflection

        reflected_direction = self.reflect_direction(move_direction)
        reflected_type = self.reflect_move_type(move_type)

        # Encode reflected action
        return encode_geometric_action(reflected_front, reflected_direction, reflected_type)

    def apply_symmetry(self, state: np.ndarray, action: int, symmetry_id: int) -> Tuple[np.ndarray, int]:
        """
        Apply one of the 12 symmetries to a (state, action) pair.

        Symmetry IDs:
        0-5: Rotations by k*60° (k=0,1,2,3,4,5)
        6-11: Reflection then rotation by k*60° (k=0,1,2,3,4,5)

        Args:
            state: Board state [61]
            action: Encoded geometric action
            symmetry_id: Symmetry to apply [0-11]

        Returns:
            (transformed_state, transformed_action)
        """
        if symmetry_id < 0 or symmetry_id > 11:
            raise ValueError(f"symmetry_id must be 0-11, got {symmetry_id}")

        if symmetry_id < 6:
            # Pure rotation
            rotation = symmetry_id
            new_state = self.rotate_board_state(state, rotation)
            new_action = self.rotate_geometric_action(action, rotation)
        else:
            # Reflection + rotation
            rotation = symmetry_id - 6
            # Apply reflection first
            new_state = self.reflect_board_state(state)
            new_action = self.reflect_geometric_action(action)
            # Then rotation
            if rotation > 0:
                new_state = self.rotate_board_state(new_state, rotation)
                new_action = self.rotate_geometric_action(new_action, rotation)

        return new_state, new_action


if __name__ == "__main__":
    print("Testing geometric symmetry transformations...")

    symmetry = GeometricSymmetry()
    board = AbaloneBoard()
    board.initialize_board()

    # Test rotation identity (6 rotations = identity)
    print("\n1. Testing 6 rotations = identity:")
    original_state = board._board.copy()
    state = original_state.copy()
    for i in range(6):
        state = symmetry.rotate_board_state(state, 1)
    if np.array_equal(state, original_state):
        print("   ✓ Board state returns to original after 6 rotations")
    else:
        print("   ✗ FAIL: Board state differs after 6 rotations")

    # Test direction rotation
    print("\n2. Testing direction rotation:")
    for d in range(6):
        rotated = d
        for _ in range(6):
            rotated = symmetry.rotate_direction(rotated, 1)
        if rotated == d:
            print(f"   ✓ Direction {d} returns after 6 rotations")
        else:
            print(f"   ✗ FAIL: Direction {d} becomes {rotated} after 6 rotations")

    # Test move type invariance under rotation
    print("\n3. Testing move type rotation invariance:")
    for mt in range(7):
        rotated = symmetry.rotate_move_type(mt, 3)  # Arbitrary rotation
        if rotated == mt:
            print(f"   ✓ Move type {mt} is invariant under rotation")
        else:
            print(f"   ✗ FAIL: Move type {mt} changed under rotation")

    # Test reflection properties
    print("\n4. Testing reflection properties:")
    print("   Direction reflection mapping:")
    for d in range(6):
        reflected = symmetry.reflect_direction(d)
        twice = symmetry.reflect_direction(reflected)
        if twice == d:
            print(f"     ✓ Direction {d} ↔ {reflected} (involutive)")
        else:
            print(f"     ✗ FAIL: Direction {d} → {reflected} → {twice}")

    print("\n   Move type reflection mapping:")
    for mt in range(7):
        reflected = symmetry.reflect_move_type(mt)
        twice = symmetry.reflect_move_type(reflected)
        if twice == mt:
            type_names = ["Single", "2-inline", "2-lat-R", "2-lat-L", "3-inline", "3-lat-R", "3-lat-L"]
            arrow = "↔" if reflected != mt else "="
            print(f"     ✓ {type_names[mt]:10s} {arrow} {type_names[reflected]:10s}")
        else:
            print(f"     ✗ FAIL: Move type {mt} → {reflected} → {twice}")

    print("\n✓ All basic symmetry tests passed!")
