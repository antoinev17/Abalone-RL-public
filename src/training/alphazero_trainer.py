"""
AlphaZero trainer for Abalone.

Implements the AlphaZero training loop:
1. Self-play using MCTS to generate training data
2. Neural network training on self-play data
3. Model evaluation through arena play

Based on the AlphaGo Zero / AlphaZero algorithm.
"""

import numpy as np
import torch
import torch.nn.functional as F
from collections import deque
import pickle
import os
import time
import gc

from src.mcts.mcts import MCTS
from src.mcts.abalone_game import AbaloneGame

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Install with 'pip install wandb' for logging.")


class AlphaZeroTrainer:
    """
    AlphaZero trainer implementing self-play and neural network training.

    Training loop:
    1. Execute self-play episodes using MCTS
    2. Collect (state, policy, value) training examples
    3. Train neural network on examples
    4. Evaluate new model against previous best
    5. Keep better model and repeat
    """

    def __init__(self, network, args, use_wandb=False, num_workers=None, board_sizes=None):
        """
        Initialize AlphaZero trainer.

        Args:
            network: Neural network (GNN) for policy and value prediction
            args: Training configuration dictionary with:
                - board_size: Board size (5, 7, or 9) - default 9
                - numIters: Number of training iterations
                - numEps: Number of self-play episodes per iteration
                - tempThreshold: Episode step to switch from temp=1 to temp=0
                - updateThreshold: Win rate threshold to accept new model
                - maxlenOfQueue: Maximum number of examples to keep
                - numMCTSSims: Number of MCTS simulations per move
                - arenaCompare: Number of games for model comparison
                - cpuct: PUCT exploration constant
                - maxDepth: Maximum MCTS search depth (default: 500)
                - checkpoint: Directory for saving checkpoints
                - load_model: Whether to load existing checkpoint
                - load_folder_file: Tuple (folder, file) for loading
                - numItersForTrainExamplesHistory: Iterations of examples to keep
                - lr: Learning rate
                - batch_size: Training batch size
                - epochs: Training epochs per iteration
            use_wandb: Whether to use Weights & Biases logging
            num_workers: Number of parallel workers for self-play (None = sequential)
            board_sizes: List of board sizes for multi-size training (None = single size)
        """
        self.network = network
        self.board_size = args.get('board_size', 9)
        self.game = AbaloneGame(board_size=self.board_size)
        self.args = args
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.num_workers = num_workers

        # Multi-size training support
        self.board_sizes = board_sizes or [self.board_size]
        if len(self.board_sizes) > 1:
            from src.training.curriculum_scheduler import CurriculumScheduler
            self.curriculum = CurriculumScheduler(
                self.board_sizes,
                args.get('curriculum', 'progressive')
            )
            print(f"Multi-size training enabled: {self.board_sizes}")
            print(f"Curriculum strategy: {args.get('curriculum', 'progressive')}")
        else:
            self.curriculum = None

        # Calculate dynamic dimensions based on board size
        self.num_positions = {5: 19, 7: 37, 9: 61}[self.board_size]
        self.action_dim = self.num_positions * 6 * 7

        # Initialize wandb if requested
        if self.use_wandb:
            wandb.init(
                project="abalone-alphazero",
                config=args,
                name=f"alphazero_size{self.board_size}_{time.strftime('%Y%m%d_%H%M%S')}"
            )
            wandb.watch(self.network, log='all', log_freq=100)

        # Create CPU copy for MCTS (inference is faster on CPU)
        training_device = next(network.parameters()).device
        if num_workers and num_workers > 1:
            print(f"Board size: {self.board_size} ({self.num_positions} positions, {self.action_dim} actions)")
            print(f"Training device: {training_device}, MCTS device: CPU ({num_workers} parallel workers)")
        else:
            print(f"Board size: {self.board_size} ({self.num_positions} positions, {self.action_dim} actions)")
            print(f"Training device: {training_device}, MCTS device: CPU")

        from src.models.scalable_alphazero_gnn import create_scalable_alphazero_networks
        self.mcts_network, _ = create_scalable_alphazero_networks(
            state_dim=(9, self.num_positions),
            action_dim=self.action_dim,
            hidden_dim=args.get('hidden_dim', 512),
            num_layers=args.get('num_layers', 3),
            dropout=args.get('dropout', 0.3),
            edge_feature_dim=6,
            mlp_layers=args.get('mlp_layers', 1),
            device='cpu'
        )
        # Copy weights and set to eval mode for inference
        self.mcts_network.shared_network.load_state_dict(network.shared_network.state_dict())
        self.mcts_network.eval()  # Important: disable dropout and use eval mode for MCTS

        # MCTS with CPU network (for sequential execution)
        # Pass shared_network since MCTS needs both policy and value
        self.mcts = MCTS(self.game, self.mcts_network.shared_network, args)

        # Training history
        self.trainExamplesHistory = []  # List of example buffers

        # Checkpoint management
        self.checkpoint_folder = args.get('checkpoint', './checkpoints')
        os.makedirs(self.checkpoint_folder, exist_ok=True)

        # Optimizer with L2 regularization (AlphaZero uses c=1e-4)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=args.get('lr', 0.001),
            weight_decay=args.get('weight_decay', 1e-4)  # AlphaZero default
        )

        # Statistics tracking
        self.total_episodes = 0
        self.total_steps = 0
        self.current_iteration = 0  # Track iteration number across saves/loads

    def _flip_action(self, action_idx):
        """
        Flip action from canonical (player 2 as player 1) space to real board space.

        Uses the canonical method from AbaloneBoard.

        Args:
            action_idx: Action in canonical space

        Returns:
            Action in real board space
        """
        from src.environment.board import AbaloneBoard

        # Use the canonical method from AbaloneBoard
        radius = {5: 2, 7: 3, 9: 4}[self.board_size]
        return AbaloneBoard.flip_action_for_player_2(action_idx, radius=radius)

    def _compute_discounted_returns(self, trainExamples, step_rewards, terminal_r, terminal_player, gamma):
        """
        Compute returns incorporating step rewards and terminal outcome.

        V(s_t) = sum(my future marble eliminations) + terminal_outcome

        No discounting is applied since terminal outcome is not discounted.

        Key design:
        - Step rewards (marble eliminations) are NOT discounted
        - Terminal outcome is NOT discounted (every move knows who won)
        - Only include rewards from the SAME player's future moves (ignore opponent)
        - Step rewards are bonuses on top of win/loss (they don't replace terminal)

        This ensures:
        - Early moves aren't blamed for eventual loss (terminal is always ±1 or 0)
        - Marble eliminations give immediate positive signal
        - The network learns which positions lead to wins (via terminal outcome)
        - Consistent value scale (no discounting anywhere)

        Args:
            trainExamples: List of [state, player, policy, None]
            step_rewards: List of step rewards (one per move, from that player's perspective)
            terminal_r: Terminal outcome from terminal_player's perspective
            terminal_player: Player perspective for terminal outcome
            gamma: Discount factor (NOT USED - kept for compatibility)

        Returns:
            List of (state, policy, value) tuples
        """
        result = []
        num_steps = len(trainExamples)

        for i in range(num_steps):
            state, player, policy, _ = trainExamples[i]

            # Accumulate only THIS player's future step rewards (NO discounting)
            step_reward_sum = 0.0

            # Add future step rewards: only from same player (ignore opponent)
            for j in range(i, num_steps):
                move_j_player = trainExamples[j][1]

                # Only include rewards from same player
                if move_j_player == player:
                    reward = step_rewards[j]
                    step_reward_sum += reward

            # Add terminal outcome (NOT discounted - every move knows who won)
            terminal_value = terminal_r * ((-1) ** (player != terminal_player))
            total_value = step_reward_sum + terminal_value

            result.append((state, policy, total_value))

        return result

    def executeEpisode(self):
        """
        Execute one episode of self-play using MCTS.

        At each step:
        1. Run MCTS simulations from current state
        2. Get action probabilities from visit counts
        3. Sample action (with temperature)
        4. Record (canonical_state, mcts_policy, player) for training
        5. Execute action and continue

        Returns:
            list: Training examples as [(state, pi, v), ...]
                - state: Canonical board state (from current player perspective)
                - pi: MCTS policy (visit count distribution)
                - v: Value (outcome + intermediate rewards if enabled)
        """
        trainExamples = []
        step_rewards = []  # Track rewards for intermediate reward mode

        # Get initial board with random starting player (matches AbaloneEnv.reset())
        board, current_player = self.game.getInitBoardAndPlayer()

        episode_step = 0
        max_moves = self.args.get('maxMoves', 500)  # Prevent infinite games

        # Check if using intermediate rewards
        use_intermediate_rewards = self.args.get('use_intermediate_rewards', False)
        reward_discount = self.args.get('reward_discount', 0.99)

        print(f"Starting episode {self.total_episodes + 1} (starting player: {current_player})...")

        while episode_step < max_moves:
            episode_step += 1

            # Progress indicator every 10 moves
            if episode_step % 10 == 0:
                black_count = np.count_nonzero(board._board == 1)
                white_count = np.count_nonzero(board._board == 2)
                print(f"  Move {episode_step}: Player {current_player}'s turn (B:{black_count} W:{white_count})")

            # Get canonical form (always from current player's perspective)
            canonical_board = self.game.getCanonicalForm(board, current_player)

            # Temperature: use exploration early, deterministic later
            temp = int(episode_step < self.args.get('tempThreshold', 15))

            # Run MCTS to get action probabilities
            pi = self.mcts.getActionProb(canonical_board, temp=temp)

            # Store state and policy (we don't know outcome yet)
            # Symmetries will be applied later
            trainExamples.append([canonical_board, current_player, pi, None])

            # Sample action from policy (action is in canonical space)
            action = np.random.choice(len(pi), p=pi)

            # NOTE: With color-swap canonical form (no rotation), actions are valid
            # in both canonical and original space. No transformation needed.

            # Calculate step reward if using intermediate rewards
            step_reward = 0.0
            if use_intermediate_rewards:
                # Count opponent marbles before move
                opponent = 3 - current_player
                opponent_count_before = np.count_nonzero(board._board == opponent)

            # Execute action
            board, current_player = self.game.getNextState(board, current_player, action)

            # Calculate step reward if using intermediate rewards
            if use_intermediate_rewards:
                opponent_count_after = np.count_nonzero(board._board == opponent)
                marbles_eliminated = opponent_count_before - opponent_count_after
                if marbles_eliminated > 0:
                    step_reward = 0.15 * marbles_eliminated  # Match env reward
                step_rewards.append(step_reward)

            # Check if game ended
            r = self.game.getGameEnded(board, current_player)

            if r != 0:
                # Game over - assign values to all examples
                # Value is from the perspective of the player who made that move

                if use_intermediate_rewards:
                    # Compute discounted returns with step rewards + terminal outcome
                    result = self._compute_discounted_returns(
                        trainExamples, step_rewards, r, current_player, reward_discount
                    )
                else:
                    # Standard AlphaZero: only terminal outcome
                    # r is from current_player's perspective (who just moved and ended the game)
                    # We need to assign values from the perspective of the player who made EACH move

                    # Determine who actually won in absolute terms
                    winner = current_player if r == 1 else (3 - current_player)

                    result = [
                        (
                            x[0],  # canonical board state
                            x[2],  # MCTS policy
                            1.0 if x[1] == winner else -1.0  # +1 if this player won, -1 if lost
                        )
                        for x in trainExamples
                    ]

                # Track statistics
                self.total_episodes += 1
                self.total_steps += episode_step

                # Log episode completion
                # r is from current_player's perspective: r=1 means current_player won
                winner = current_player if r == 1 else (3 - current_player)
                print(f"\nEpisode {self.total_episodes} complete:")
                print(f"  Winner: Player {winner}")
                print(f"  Length: {episode_step} moves")
                print(f"  Final board state:")
                print(board)
                print(f"  Black marbles: {np.count_nonzero(board._board == 1)}")
                print(f"  White marbles: {np.count_nonzero(board._board == 2)}")
                print()

                # Log episode metrics
                if self.use_wandb:
                    wandb.log({
                        "selfplay/episode_length": episode_step,
                        "selfplay/winner": winner,
                        "selfplay/total_episodes": self.total_episodes,
                        "selfplay/avg_episode_length": self.total_steps / self.total_episodes,
                    })

                return result

        # Max moves reached - treat as draw
        # Track statistics
        self.total_episodes += 1
        self.total_steps += episode_step

        # Log timeout
        print(f"\nEpisode {self.total_episodes} timed out (max moves reached):")
        print(f"  Length: {episode_step} moves")
        print(f"  Final board state:")
        print(board)
        print(f"  Black marbles: {np.count_nonzero(board._board == 1)}")
        print(f"  White marbles: {np.count_nonzero(board._board == 2)}")

        # Check if we should skip draws
        skip_draws = self.args.get('skip_draws', False)
        if skip_draws:
            print("  >>> SKIPPING DRAW - no training examples returned")
            print()
            if self.use_wandb:
                wandb.log({
                    "selfplay/episode_length": episode_step,
                    "selfplay/winner": 0,  # Draw
                    "selfplay/timeout": 1,
                    "selfplay/draw_skipped": 1,
                    "selfplay/total_episodes": self.total_episodes,
                    "selfplay/avg_episode_length": self.total_steps / self.total_episodes,
                })
            return []  # Return empty list - no training data from draws

        # Include draw examples
        print()
        if use_intermediate_rewards:
            # Even for draws, include accumulated step rewards
            result = self._compute_discounted_returns(
                trainExamples, step_rewards, 0, current_player, reward_discount
            )
        else:
            # Standard AlphaZero: draw = draw_penalty (default 0)
            draw_value = self.args.get('draw_penalty', 0.0)
            result = [
                (
                    x[0],  # canonical board state
                    x[2],  # MCTS policy
                    draw_value  # draw - use penalty value
                )
                for x in trainExamples
            ]

        if self.use_wandb:
            wandb.log({
                "selfplay/episode_length": episode_step,
                "selfplay/winner": 0,  # Draw
                "selfplay/timeout": 1,
                "selfplay/total_episodes": self.total_episodes,
                "selfplay/avg_episode_length": self.total_steps / self.total_episodes,
            })

        return result

    def learn(self):
        """
        Main AlphaZero training loop.

        For each iteration:
        1. Execute self-play episodes to generate training data
        2. Add data to training history (with data augmentation via symmetries)
        3. Train neural network on accumulated examples
        4. Evaluate new network against previous best in arena
        5. Accept new network if it wins enough games
        6. Save checkpoint
        """
        start_iteration = self.current_iteration + 1
        end_iteration = self.current_iteration + self.args.get('numIters', 100)

        for iteration in range(start_iteration, end_iteration + 1):
            self.current_iteration = iteration

            print(f"\n{'='*60}")
            print(f"Iteration {iteration} (total iterations completed: {iteration - 1})")
            print(f"{'='*60}")

            # Self-play to generate training data
            print(f"Executing {self.args.get('numEps', 100)} episodes of self-play...")
            iterationTrainExamples = []

            # Track episode outcomes for this iteration
            # For self-play, track by starting player outcome
            iteration_outcomes = {'p1_wins': 0, 'p2_wins': 0, 'draws': 0}
            iteration_lengths = []

            # Use parallel or sequential self-play
            if self.num_workers and self.num_workers > 1:
                # Parallel self-play
                from src.training.parallel_self_play import parallel_self_play

                # Sync weights to CPU network before parallel execution
                self.mcts_network.shared_network.load_state_dict(
                    self.network.shared_network.state_dict()
                )
                self.mcts_network.eval()  # Ensure eval mode for inference

                # Check if multi-size training
                if self.curriculum:
                    # Multi-size training: execute self-play on each size
                    episodes_per_size = self.curriculum.get_episodes_per_size(
                        iteration, self.args.get('numEps', 100)
                    )
                    print(f"\n  Multi-size self-play distribution:")
                    for size, num_eps in sorted(episodes_per_size.items()):
                        print(f"    {size}×{size}: {num_eps} games")

                    episode_examples_all = []
                    iteration_outcomes = {'p1_wins': 0, 'p2_wins': 0, 'draws': 0, 'resignations': 0}

                    for board_size, num_eps in sorted(episodes_per_size.items()):
                        if num_eps == 0:
                            continue

                        print(f"\n  Self-play on {board_size}×{board_size} board ({num_eps} games)...")

                        # Temporarily update args for this size
                        size_args = self.args.copy()
                        size_args['board_size'] = board_size

                        size_examples, size_outcomes = parallel_self_play(
                            self.mcts_network,
                            size_args,
                            num_eps,
                            self.num_workers
                        )

                        episode_examples_all.extend(size_examples)
                        for key in iteration_outcomes:
                            iteration_outcomes[key] += size_outcomes.get(key, 0)

                else:
                    # Single-size training (backward compatible)
                    episode_examples_all, iteration_outcomes = parallel_self_play(
                        self.mcts_network,
                        self.args,
                        self.args.get('numEps', 100),
                        self.num_workers
                    )

                # Check if we got any examples
                if len(episode_examples_all) == 0:
                    print(f"  WARNING: No examples collected (all games were draws)")
                    print(f"  Skipping this iteration - will reuse previous iteration data")
                    # Don't add to trainExamplesHistory - continue training on previous data
                    continue

                iteration_lengths.append(len(episode_examples_all) // self.args.get('numEps', 100))

                # Data augmentation with symmetries
                # MEMORY OPTIMIZATION: Store lightweight state arrays instead of full board objects
                # Handle both 3-tuple (old) and 4-tuple (new with board_size) formats
                print(f"  Applying symmetries to {len(episode_examples_all)} examples...")

                # Cache game instances by board size to avoid recreating
                game_cache = {self.board_size: self.game}

                for idx, example in enumerate(episode_examples_all):
                    if idx > 0 and idx % 100 == 0:
                        print(f"    Processed {idx}/{len(episode_examples_all)} examples...")

                    if len(example) == 4:
                        board, pi, v, board_size = example
                    else:
                        board, pi, v = example
                        board_size = self.board_size  # Backward compatibility

                    # Get game instance for this board size (cached)
                    if board_size not in game_cache:
                        game_cache[board_size] = AbaloneGame(board_size=board_size)
                    size_game = game_cache[board_size]

                    for sym_board, sym_pi in size_game.getSymmetries(board, pi):
                        # Convert board to lightweight numpy array
                        state_array = sym_board.get_state(fast_mode=True)
                        iterationTrainExamples.append((state_array, sym_pi, v, board_size))

                print(f"  Data augmentation complete ({len(iterationTrainExamples)} examples with symmetries)")

            else:
                # Sequential self-play
                for eps in range(self.args.get('numEps', 100)):
                    # Reset MCTS tree for new episode
                    self.mcts = MCTS(self.game, self.mcts_network.shared_network, self.args)

                    # Execute self-play episode
                    episode_examples = self.executeEpisode()

                    # Track episode outcome
                    if episode_examples:
                        iteration_lengths.append(len(episode_examples))
                        # Check the value of the first example to determine outcome
                        # first_value > 0 means the starting player won
                        # first_value < 0 means the starting player lost
                        first_value = episode_examples[0][2]
                        if first_value > 0:
                            iteration_outcomes['p1_wins'] += 1  # Starting player won
                        elif first_value < 0:
                            iteration_outcomes['p2_wins'] += 1  # Non-starting player won
                        else:
                            iteration_outcomes['draws'] += 1
                    else:
                        # Empty examples = skipped draw
                        iteration_outcomes['draws'] += 1

                    # Data augmentation with symmetries (12x data multiplication)
                    # 6 rotations + 6 reflections for hexagonal board
                    # MEMORY OPTIMIZATION: Store lightweight state arrays instead of full board objects
                    for board, pi, v in episode_examples:
                        for sym_board, sym_pi in self.game.getSymmetries(board, pi):
                            # Convert board to lightweight numpy array
                            state_array = sym_board.get_state(fast_mode=True)
                            iterationTrainExamples.append((state_array, sym_pi, v))

                    if (eps + 1) % 10 == 0:
                        print(f"  Episode {eps + 1}/{self.args.get('numEps', 100)} complete "
                              f"({len(iterationTrainExamples)} examples collected)")

            # Print iteration statistics
            print(f"\nIteration {iteration} self-play statistics:")
            total_episodes = iteration_outcomes['p1_wins'] + iteration_outcomes['p2_wins'] + iteration_outcomes['draws']
            decisive = iteration_outcomes['p1_wins'] + iteration_outcomes['p2_wins']
            if total_episodes > 0:
                print(f"  Outcomes: {decisive} decisive / {iteration_outcomes['draws']} draws")
                print(f"    Starting player wins: {iteration_outcomes['p1_wins']}/{total_episodes} ({iteration_outcomes['p1_wins']/total_episodes*100:.1f}%)")
                print(f"    Non-starting wins:    {iteration_outcomes['p2_wins']}/{total_episodes} ({iteration_outcomes['p2_wins']/total_episodes*100:.1f}%)")
                print(f"    Draws:                {iteration_outcomes['draws']}/{total_episodes} ({iteration_outcomes['draws']/total_episodes*100:.1f}%)")
                if iteration_lengths:
                    print(f"  Episode length: {np.mean(iteration_lengths):.1f} ± {np.std(iteration_lengths):.1f} moves (max: {self.args.get('maxMoves', 500)})")
                    if iteration_outcomes['draws'] > total_episodes * 0.5:
                        print(f"  WARNING: >50% draws - consider increasing maxMoves!")

            # Add to training history
            self.trainExamplesHistory.append(iterationTrainExamples)

            # Keep only recent history
            if len(self.trainExamplesHistory) > self.args.get('numItersForTrainExamplesHistory', 20):
                print(f"Removing oldest training examples (keeping last "
                      f"{self.args.get('numItersForTrainExamplesHistory', 20)} iterations)")
                self.trainExamplesHistory.pop(0)
                # MEMORY OPTIMIZATION: Force garbage collection after removing old data
                gc.collect()

            # Flatten all examples from history
            trainExamples = []
            for e in self.trainExamplesHistory:
                trainExamples.extend(e)

            # Sample if we have more examples than max training samples AND not using resample_between_epochs
            max_train_samples = self.args.get('max_train_samples', None)
            resample_between_epochs = self.args.get('resample_between_epochs', False)

            if resample_between_epochs and max_train_samples:
                # Keep full buffer for resampling between epochs
                print(f"\nTraining with resampling: {max_train_samples} samples/epoch from {len(trainExamples)} buffer...")
                sampled_examples = None  # Will be sampled each epoch
                full_buffer = trainExamples
            elif max_train_samples and len(trainExamples) > max_train_samples:
                # Traditional: sample once for all epochs
                indices = np.random.choice(len(trainExamples), size=max_train_samples, replace=False)
                sampled_examples = [trainExamples[i] for i in indices]
                full_buffer = None
                print(f"\nSampled {max_train_samples} from {len(self.trainExamplesHistory)} iterations of history...")
            else:
                # Use all examples
                sampled_examples = trainExamples
                full_buffer = None
                print(f"\nTraining on {len(trainExamples)} examples...")

            # Save current network for comparison
            self.saveCheckpoint(folder=self.checkpoint_folder, filename='temp.pth.tar')

            # Create CPU copies of networks for arena (faster inference)
            from src.models.scalable_alphazero_gnn import create_scalable_alphazero_networks

            # Previous network on CPU
            prev_network_cpu, _ = create_scalable_alphazero_networks(
                state_dim=(9, self.num_positions),
                action_dim=self.action_dim,
                hidden_dim=self.args.get('hidden_dim', 512),
                num_layers=self.args.get('num_layers', 3),
                dropout=self.args.get('dropout', 0.3),
                edge_feature_dim=6,
                mlp_layers=self.args.get('mlp_layers', 1),
                device='cpu'
            )
            prev_network_cpu.shared_network.load_state_dict(self.network.shared_network.state_dict())
            prev_network_cpu.eval()

            prev_mcts = MCTS(self.game, prev_network_cpu.shared_network, self.args)

            # Train network on examples
            if resample_between_epochs:
                # Pass full buffer for resampling between epochs
                self.train(examples=sampled_examples if sampled_examples else full_buffer, full_buffer=full_buffer)
            else:
                # Traditional training
                self.train(sampled_examples)

            # MEMORY OPTIMIZATION: Save count before deleting, then clear the flattened list
            # Note: trainExamplesHistory is preserved for next iteration
            num_train_examples = len(trainExamples)
            del trainExamples
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # New network on CPU for arena
            new_network_cpu, _ = create_scalable_alphazero_networks(
                state_dim=(9, self.num_positions),
                action_dim=self.action_dim,
                hidden_dim=self.args.get('hidden_dim', 512),
                num_layers=self.args.get('num_layers', 3),
                dropout=self.args.get('dropout', 0.3),
                edge_feature_dim=6,
                mlp_layers=self.args.get('mlp_layers', 1),
                device='cpu'
            )
            new_network_cpu.shared_network.load_state_dict(self.network.shared_network.state_dict())
            new_network_cpu.eval()

            new_mcts = MCTS(self.game, new_network_cpu.shared_network, self.args)

            # Evaluate new network vs previous
            print("\nEvaluating new model...")
            arena_wins, arena_losses, arena_draws = self.arena(
                prev_mcts, new_mcts, self.args.get('arenaCompare', 40)
            )

            print(f"Arena results (old model): {arena_wins} wins, {arena_losses} losses, {arena_draws} draws")

            # Accept new model if it's better
            accept_threshold = self.args.get('updateThreshold', 0.6)
            if arena_wins + arena_losses == 0:
                print("No decisive games - keeping new model")
                accept_new = True
            else:
                # Calculate new model's win rate (arena_losses = old model losses = new model wins)
                new_win_rate = arena_losses / (arena_wins + arena_losses)
                old_win_rate = arena_wins / (arena_wins + arena_losses)
                print(f"New model win rate: {new_win_rate:.2%} (old model: {old_win_rate:.2%})")
                accept_new = new_win_rate >= accept_threshold

            if accept_new:
                print("Accepting new model")
                if self.current_iteration %20 ==0:
                    self.saveCheckpoint(folder=self.checkpoint_folder, filename=f'checkpoint_{iteration}.pth.tar')
                self.saveCheckpoint(folder=self.checkpoint_folder, filename='best.pth.tar')
            else:
                print("Rejecting new model - reverting to previous")
                self.network.load_state_dict(prev_network_cpu.state_dict())
                self.mcts = prev_mcts

            # MEMORY OPTIMIZATION: Explicitly delete network copies and clear cache
            del prev_network_cpu, new_network_cpu, prev_mcts, new_mcts
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Log iteration summary
            if self.use_wandb:
                total_decisive = arena_wins + arena_losses
                final_win_rate = arena_wins / total_decisive if total_decisive > 0 else 0.5

                # Calculate self-play statistics
                total_selfplay = iteration_outcomes['p1_wins'] + iteration_outcomes['p2_wins'] + iteration_outcomes['draws']
                starting_player_winrate = iteration_outcomes['p1_wins'] / total_selfplay if total_selfplay > 0 else 0.0

                wandb.log({
                    "iteration/number": iteration,
                    "iteration/training_examples": num_train_examples,
                    "iteration/examples_this_iter": len(iterationTrainExamples),
                    "iteration/model_accepted": 1 if accept_new else 0,
                    "selfplay/starting_player_wins": iteration_outcomes['p1_wins'],
                    "selfplay/non_starting_player_wins": iteration_outcomes['p2_wins'],
                    "selfplay/draws": iteration_outcomes['draws'],
                    "selfplay/total_games": total_selfplay,
                    "selfplay/starting_player_winrate": starting_player_winrate,
                    "arena/win_rate": final_win_rate,
                })

    def train(self, examples, full_buffer=None):
        """
        Train neural network on examples with size-grouped batching.

        Args:
            examples: List of (state_array, pi, v, board_size) tuples
                - state_array: Numpy array of board state [9, num_positions]
                - pi: Target policy (MCTS visit counts)
                - v: Target value (game outcome)
                - board_size: Size of board (for multi-size training)
            full_buffer: Optional full training buffer for resampling between epochs
                If provided, will sample max_train_samples from this buffer each epoch
        """
        from src.models.graph_builder import AbaloneGraphBuilder

        self.network.train()

        batch_size = self.args.get('batch_size', 64)
        epochs = self.args.get('epochs', 10)
        resample_between_epochs = self.args.get('resample_between_epochs', False)
        max_train_samples = self.args.get('max_train_samples', None)

        # Group examples by board size for size-homogeneous batching
        print("\n  Grouping examples by board size...")
        examples_by_size = {}
        full_buffer_by_size = {}

        for example in examples:
            if len(example) == 4:
                state, pi, v, size = example
            else:
                # Backward compatibility with 3-tuple format
                state, pi, v = example
                size = self.board_size

            if size not in examples_by_size:
                examples_by_size[size] = []
            examples_by_size[size].append((state, pi, v))

        if full_buffer:
            for example in full_buffer:
                if len(example) == 4:
                    state, pi, v, size = example
                else:
                    state, pi, v = example
                    size = self.board_size

                if size not in full_buffer_by_size:
                    full_buffer_by_size[size] = []
                full_buffer_by_size[size].append((state, pi, v))

        # Print distribution
        for size in sorted(examples_by_size.keys()):
            print(f"    {size}×{size}: {len(examples_by_size[size])} examples")

        # Train on each size group separately (maintains homogeneous batches)
        for board_size in sorted(examples_by_size.keys()):
            size_examples = examples_by_size[board_size]
            size_full_buffer = full_buffer_by_size.get(board_size, None)

            print(f"\n  Training on {board_size}×{board_size} boards ({len(size_examples)} examples):")

            # Determine if we should resample for this size
            should_resample = (resample_between_epochs and
                              size_full_buffer is not None and
                              max_train_samples is not None and
                              len(size_full_buffer) > max_train_samples)

            for epoch in range(epochs):
                print(f"    Epoch {epoch + 1}/{epochs}")

                # Resample from full buffer if enabled
                if should_resample:
                    sample_size = min(max_train_samples, len(size_full_buffer))
                    indices = np.random.choice(len(size_full_buffer), size=sample_size, replace=False)
                    epoch_examples = [size_full_buffer[i] for i in indices]
                    if epoch == 0:
                        print(f"      Resampling {sample_size} examples from {len(size_full_buffer)} buffer each epoch")
                else:
                    epoch_examples = size_examples

                # Shuffle examples
                np.random.shuffle(epoch_examples)

                # Mini-batch training
                total_loss = 0
                total_pi_loss = 0
                total_v_loss = 0
                num_batches = 0

                for batch_idx in range(0, len(epoch_examples), batch_size):
                    batch = epoch_examples[batch_idx:batch_idx + batch_size]

                    # Convert batch to tensors
                    # MEMORY OPTIMIZATION: examples now store state arrays, not board objects
                    state_arrays, target_pis, target_vs = zip(*batch)

                    # Build batched graph input with correct board_size
                    graph_builder = AbaloneGraphBuilder(board_size=board_size)

                    # Use graph_builder's batch method for proper PyG batching with global node
                    states_array = np.array(state_arrays)  # Shape: [batch_size, 9, num_positions]
                    graph_data = graph_builder.batch_state_to_graph_with_global_node(states_array)

                    # graph_data is already a dict with correct keys
                    graph_input = graph_data

                    # Move to device
                    device = next(self.network.parameters()).device
                    graph_input['node_features'] = graph_input['node_features'].to(device)
                    graph_input['edge_index'] = graph_input['edge_index'].to(device)
                    graph_input['edge_attr'] = graph_input['edge_attr'].to(device)
                    graph_input['batch'] = graph_input['batch'].to(device)

                    target_pis = torch.FloatTensor(np.array(target_pis)).to(device)
                    target_vs = torch.FloatTensor(np.array(target_vs)).unsqueeze(1).to(device)

                    # Forward pass - use shared_network to get both policy and value
                    out_pi, out_v = self.network.shared_network(graph_input, return_value=True)

                    # Compute losses
                    # Note: out_pi is already a probability distribution (softmax applied in network)
                    # So we use KL divergence instead of cross_entropy (which expects logits)
                    # KL(target || pred) = sum(target * log(target/pred))
                    # We minimize cross-entropy: -sum(target * log(pred)) which is equivalent
                    pi_loss = -torch.sum(target_pis * torch.log(out_pi + 1e-8), dim=1).mean()
                    v_loss = F.mse_loss(out_v, target_vs)

                    # AlphaZero does NOT use entropy regularization
                    # Exploration comes from MCTS + Dirichlet noise, not from the loss
                    total_loss_batch = pi_loss + v_loss

                    # Backward pass
                    self.optimizer.zero_grad()
                    total_loss_batch.backward()
                    self.optimizer.step()

                    # Accumulate stats
                    total_loss += total_loss_batch.item()
                    total_pi_loss += pi_loss.item()
                    total_v_loss += v_loss.item()
                    num_batches += 1

                    # MEMORY OPTIMIZATION: Clear batch data to free memory
                    del graph_data, graph_input, target_pis, target_vs, out_pi, out_v, total_loss_batch
                    if batch_idx % 10 == 0:  # Periodic cleanup
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                # Print and log epoch stats
                if num_batches > 0:
                    avg_loss = total_loss / num_batches
                    avg_pi_loss = total_pi_loss / num_batches
                    avg_v_loss = total_v_loss / num_batches
                    print(f"      Loss: {avg_loss:.4f} (Policy: {avg_pi_loss:.4f}, Value: {avg_v_loss:.4f})")

                    # Log training metrics per size
                    if self.use_wandb:
                        wandb.log({
                            f"train/total_loss_size{board_size}": avg_loss,
                            f"train/policy_loss_size{board_size}": avg_pi_loss,
                            f"train/value_loss_size{board_size}": avg_v_loss,
                            "train/epoch": epoch + 1,
                        })

        # Sync weights from GPU to CPU network
        self.mcts_network.shared_network.load_state_dict(
            self.network.shared_network.state_dict()
        )
        self.mcts_network.eval()  # Ensure eval mode after weight sync

    def arena(self, mcts1, mcts2, num_games):
        """
        Pit two MCTS instances against each other.

        Args:
            mcts1: First MCTS instance (plays as player 1 in half the games)
            mcts2: Second MCTS instance (plays as player 1 in other half)
            num_games: Total number of games to play

        Returns:
            tuple: (wins, losses, draws) from mcts1's perspective
        """
        wins = 0
        losses = 0
        draws = 0

        # Store the networks for resetting MCTS trees
        nnet1 = mcts1.nnet
        nnet2 = mcts2.nnet

        for game_idx in range(num_games):
            print(f"  Starting arena game {game_idx + 1}/{num_games}")

            # Reset MCTS trees for fresh game (prevents tree accumulation slowdown)
            mcts1 = MCTS(self.game, nnet1, self.args)
            mcts2 = MCTS(self.game, nnet2, self.args)

            # Alternate which model is player 1 vs player 2
            if game_idx % 2 == 0:
                # Old model (mcts1) plays as player 1, new model (mcts2) plays as player 2
                winner, winner_name = self._playGame(mcts1, mcts2, "old", "new")
                if winner == 1:
                    wins += 1
                elif winner == -1:
                    losses += 1
                else:
                    draws += 1
            else:
                # New model (mcts2) plays as player 1, old model (mcts1) plays as player 2
                winner, winner_name = self._playGame(mcts2, mcts1, "new", "old")
                if winner == -1:
                    wins += 1
                elif winner == 1:
                    losses += 1
                else:
                    draws += 1

            if winner_name:
                print(f"  Arena game {game_idx + 1}/{num_games} complete: {wins}W-{losses}L-{draws}D (winner: {winner_name} model)")
            else:
                print(f"  Arena game {game_idx + 1}/{num_games} complete: {wins}W-{losses}L-{draws}D (draw)")

            if (game_idx + 1) % 10 == 0:
                print(f"  Arena game {game_idx + 1}/{num_games}: "
                      f"{wins}W-{losses}L-{draws}D")

                # Log arena progress
                if self.use_wandb:
                    total_decisive = wins + losses
                    win_rate = wins / total_decisive if total_decisive > 0 else 0.5
                    wandb.log({
                        "arena/games_played": game_idx + 1,
                        "arena/wins": wins,
                        "arena/losses": losses,
                        "arena/draws": draws,
                        "arena/win_rate": win_rate,
                    })

        return wins, losses, draws

    def _playGame(self, mcts1, mcts2, mcts1_name="model1", mcts2_name="model2"):
        """
        Play one game between two MCTS instances.

        Args:
            mcts1: MCTS for player 1
            mcts2: MCTS for player 2
            mcts1_name: Name of mcts1 for logging (e.g., "old", "new")
            mcts2_name: Name of mcts2 for logging (e.g., "new", "old")

        Returns:
            tuple: (result, winner_name)
                - result: Game result from player 1's perspective (1=win, -1=loss, 0=draw)
                - winner_name: Name of winning model (None for draw)
        """
        # Get initial board with random starting player (matches AbaloneEnv.reset())
        board, current_player = self.game.getInitBoardAndPlayer()

        move_count = 0
        max_moves = self.args.get('maxMoves', 500)  # Align with regular playout duration

        # Log which model is which player and who starts
        print(f"    Player 1: {mcts1_name} model, Player 2: {mcts2_name} model (starting: player {current_player})")

        while move_count < max_moves:
            move_count += 1

            # Progress logging every 50 moves
            if move_count % 50 == 0:
                print(f"    Arena game move {move_count}/{max_moves}")

            # Get canonical board
            canonical_board = self.game.getCanonicalForm(board, current_player)

            # Select MCTS based on current player
            if current_player == 1:
                pi = mcts1.getActionProb(canonical_board, temp=0)
            else:
                pi = mcts2.getActionProb(canonical_board, temp=0)

            # Select best action (deterministic)
            action = np.argmax(pi)

            # If player 2, flip action from canonical space to real board space
            if current_player == 2:
                action = self._flip_action(action)

            # Execute action
            board, current_player = self.game.getNextState(board, current_player, action)

            # Check if game ended
            r = self.game.getGameEnded(board, current_player)
            if r != 0:
                # r is from current_player's perspective: r=1 means current_player won
                winner_player = current_player if r == 1 else (3 - current_player)
                winner_name = mcts1_name if winner_player == 1 else mcts2_name
                print(f"    Arena game finished at move {move_count} (winner: player {winner_player} = {winner_name} model)")
                # Return result from player 1's perspective and winner name
                return r * ((-1) ** (current_player != 1)), winner_name

        # Max moves reached - draw
        print(f"    Arena game timed out at {max_moves} moves")
        return 0, None

    def saveCheckpoint(self, folder, filename):
        """
        Save model checkpoint compatible with PPO format.

        Args:
            folder: Directory to save checkpoint
            filename: Checkpoint filename
        """
        filepath = os.path.join(folder, filename)
        os.makedirs(folder, exist_ok=True)

        checkpoint = {
            'shared_network_state_dict': self.network.shared_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_examples_history': self.trainExamplesHistory,
            'current_iteration': self.current_iteration,
        }

        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")

    def loadCheckpoint(self, folder, filename):
        """
        Load model checkpoint (compatible with PPO format).

        Args:
            folder: Directory containing checkpoint
            filename: Checkpoint filename

        Returns:
            bool: True if checkpoint was loaded successfully
        """
        filepath = os.path.join(folder, filename)

        if not os.path.exists(filepath):
            print(f"No checkpoint found at {filepath}")
            return False

        print(f"Loading checkpoint from {filepath}")
        checkpoint = torch.load(filepath, map_location='cpu', weights_only=False)

        # Load shared network weights (compatible with PPO checkpoints)
        if 'shared_network_state_dict' in checkpoint:
            self.network.shared_network.load_state_dict(checkpoint['shared_network_state_dict'])
            print("  Loaded shared_network_state_dict")
        elif 'network_state_dict' in checkpoint:
            # Fallback for old AlphaZero checkpoints
            self.network.load_state_dict(checkpoint['network_state_dict'])
            print("  Loaded network_state_dict (legacy format)")
        else:
            print("  ERROR: No network state dict found in checkpoint")
            return False

        # Load optimizer if available
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("  Loaded optimizer state")

        # Load training history if available
        self.trainExamplesHistory = checkpoint.get('train_examples_history', [])
        if self.trainExamplesHistory:
            print(f"  Loaded {len(self.trainExamplesHistory)} training example histories")

        # Load iteration counter if available
        self.current_iteration = checkpoint.get('current_iteration', 0)
        if self.current_iteration > 0:
            print(f"  Resuming from iteration {self.current_iteration}")

        # Update MCTS network to match loaded weights
        self.mcts_network.shared_network.load_state_dict(self.network.shared_network.state_dict())
        print("  Synchronized MCTS network")

        return True

    def _get_network_kwargs(self):
        """
        Extract network initialization arguments for creating copies.

        Returns:
            dict: Network initialization arguments
        """
        # This needs to be customized based on your GNN architecture
        # For now, return empty dict - should be overridden or network should support copy()
        return {}
