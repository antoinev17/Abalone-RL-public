"""
Curriculum scheduler for multi-size training.

Manages board size distribution across training iterations.
"""


class CurriculumScheduler:
    """
    Manages board size distribution across training iterations.

    Strategies:
    - progressive: Start with small boards, gradually add larger ones
    - equal: Always equal distribution across all sizes
    - proportional: More games on faster/smaller boards
    """

    def __init__(self, board_sizes=[5, 7, 9], strategy='progressive'):
        """
        Args:
            board_sizes: List of board sizes to train on
            strategy: 'progressive', 'equal', or 'proportional'
        """
        self.board_sizes = sorted(board_sizes)
        self.strategy = strategy

    def get_episodes_per_size(self, iteration, total_episodes=40):
        """
        Get number of episodes per board size for this iteration.

        Args:
            iteration: Current iteration number (0-indexed)
            total_episodes: Total episodes to distribute

        Returns:
            Dict {board_size: num_episodes}
        """
        if self.strategy == 'progressive':
            return self._progressive_schedule(iteration, total_episodes)
        elif self.strategy == 'equal':
            return self._equal_schedule(total_episodes)
        elif self.strategy == 'proportional':
            return self._proportional_schedule(total_episodes)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _progressive_schedule(self, iteration, total_episodes):
        """
        Progressive curriculum: start easy, gradually add difficulty.

        Phase 1 (iters 0-19): Focus on small boards
        Phase 2 (iters 20-39): Add medium boards
        Phase 3 (iters 40+): Equal distribution
        """
        result = {size: 0 for size in self.board_sizes}

        if len(self.board_sizes) == 1:
            # Single size - use all episodes
            result[self.board_sizes[0]] = total_episodes
        elif len(self.board_sizes) == 2:
            small, large = self.board_sizes
            if iteration < 20:
                # Focus on small board
                result[small] = int(total_episodes * 0.7)
                result[large] = total_episodes - result[small]
            else:
                # Equal distribution
                result[small] = total_episodes // 2
                result[large] = total_episodes - result[small]
        elif len(self.board_sizes) >= 3:
            small, medium, large = self.board_sizes[0], self.board_sizes[1], self.board_sizes[-1]
            if iteration < 20:
                # Phase 1: Small + medium boards only
                result[small] = int(total_episodes * 0.6)
                result[medium] = total_episodes - result[small]
                result[large] = 0
            elif iteration < 40:
                # Phase 2: Add large boards
                result[small] = int(total_episodes * 0.4)
                result[medium] = int(total_episodes * 0.4)
                result[large] = total_episodes - result[small] - result[medium]
            else:
                # Phase 3: Equal distribution
                per_size = total_episodes // len(self.board_sizes)
                for size in self.board_sizes:
                    result[size] = per_size
                # Distribute remainder
                remainder = total_episodes - sum(result.values())
                for i, size in enumerate(self.board_sizes):
                    if i < remainder:
                        result[size] += 1

        return result

    def _equal_schedule(self, total_episodes):
        """Equal distribution across all sizes."""
        result = {}
        per_size = total_episodes // len(self.board_sizes)

        for size in self.board_sizes:
            result[size] = per_size

        # Distribute remainder to largest boards (harder)
        remainder = total_episodes - sum(result.values())
        for i in range(remainder):
            size = self.board_sizes[-(i+1)]
            result[size] += 1

        return result

    def _proportional_schedule(self, total_episodes):
        """
        Proportional: more games on faster boards.

        Weights favor smaller boards since they're faster.
        """
        # Define weights (smaller = more games since faster)
        weights = {}
        if 5 in self.board_sizes:
            weights[5] = 0.5
        if 7 in self.board_sizes:
            weights[7] = 0.3
        if 9 in self.board_sizes:
            weights[9] = 0.2

        # Normalize weights
        total_weight = sum(weights.get(size, 1.0/len(self.board_sizes)) for size in self.board_sizes)

        result = {}
        allocated = 0
        for size in self.board_sizes[:-1]:
            weight = weights.get(size, 1.0/len(self.board_sizes))
            result[size] = int(total_episodes * weight / total_weight)
            allocated += result[size]

        # Give remainder to last size
        result[self.board_sizes[-1]] = total_episodes - allocated

        return result
