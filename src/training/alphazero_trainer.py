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
from src.agents.negamax_agent import NegaMaxAgent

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

        # Learning rate scheduler (AlphaZero-style step decay)
        # Default: reduce LR by 10x at 25%, 50%, 75% of total iterations
        self.use_lr_scheduler = args.get('use_lr_scheduler', True)
        if self.use_lr_scheduler:
            lr_decay_milestones = args.get('lr_decay_milestones', None)
            if lr_decay_milestones is None:
                # Auto-calculate milestones based on total iterations
                total_iters = args.get('numIters', 100)
                lr_decay_milestones = [
                    int(total_iters * 0.25),
                    int(total_iters * 0.5),
                    int(total_iters * 0.75)
                ]
            lr_decay_factor = args.get('lr_decay_factor', 0.1)  # 10x reduction (AlphaZero default)

            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=lr_decay_milestones,
                gamma=lr_decay_factor
            )
            print(f"Learning rate scheduler enabled:")
            print(f"  Milestones (iterations): {lr_decay_milestones}")
            print(f"  Decay factor: {lr_decay_factor}")
        else:
            self.scheduler = None
            print("Learning rate scheduler disabled (constant LR)")

        # Statistics tracking
        self.total_episodes = 0
        self.total_steps = 0  # Self-play steps (moves in games)
        self.total_training_steps = 0  # Training steps (mini-batch gradient updates)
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

            # Execute action
            board, current_player = self.game.getNextState(board, current_player, action)

            # Check if game ended
            r = self.game.getGameEnded(board, current_player)

            if r != 0:
                # Game over - assign values to all examples
                # Value is from the perspective of the player who made that move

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
        training_start_time = time.time()  # Track total training time

        for iteration in range(start_iteration, end_iteration + 1):
            iteration_start_time = time.time()  # Track iteration time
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
                from src.training.parallel_self_play import parallel_self_play, parallel_multi_size_self_play

                # Sync weights to CPU network before parallel execution
                self.mcts_network.shared_network.load_state_dict(
                    self.network.shared_network.state_dict()
                )
                self.mcts_network.eval()  # Ensure eval mode for inference

                # Check if multi-size training
                if self.curriculum:
                    # Multi-size training: execute self-play on ALL sizes simultaneously
                    episodes_per_size = self.curriculum.get_episodes_per_size(
                        iteration, self.args.get('numEps', 100)
                    )

                    # Use new parallel multi-size function that launches workers for all sizes at once
                    episode_examples_all, iteration_outcomes = parallel_multi_size_self_play(
                        self.mcts_network,
                        self.args,
                        episodes_per_size,
                        self.num_workers
                    )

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
                    print(f"  Training will continue using history from previous iterations")
                    # Don't add to trainExamplesHistory, but continue with training
                    skip_history_update = True
                else:
                    skip_history_update = False
                    iteration_lengths.append(len(episode_examples_all) // self.args.get('numEps', 100))

                # Data augmentation with symmetries (only if we have new examples)
                # MEMORY OPTIMIZATION: Store lightweight state arrays instead of full board objects
                # Handle both 3-tuple (old) and 4-tuple (new with board_size) formats
                if not skip_history_update:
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
                skip_history_update = False  # Sequential mode always has examples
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

            # Add to training history (only if we have new examples)
            if not skip_history_update:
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


            # Filter to only active sizes if using curriculum
            if self.curriculum:
                episodes_per_size = self.curriculum.get_episodes_per_size(
                    iteration, self.args.get('numEps', 100)
                )
                active_sizes = [size for size, num_eps in episodes_per_size.items() if num_eps > 0]

                print(f"\nFiltering training examples to active sizes: {active_sizes}")
                original_count = len(trainExamples)
                trainExamples = [ex for ex in trainExamples
                                if (len(ex) == 4 and ex[3] in active_sizes) or
                                   (len(ex) == 3 and self.board_size in active_sizes)]
                print(f"  Kept {len(trainExamples)}/{original_count} examples from active sizes")

            # Train network on examples (train() handles memory-efficient partitioning internally)
            print(f"\nTraining on {len(trainExamples)} examples...")
            self.train(trainExamples)

            # MEMORY OPTIMIZATION: Save count before deleting, then clear the flattened list
            # Note: trainExamplesHistory is preserved for next iteration
            num_train_examples = len(trainExamples)
            del trainExamples
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Save checkpoint and evaluate vs NegaMax at specified frequency
            eval_frequency = self.args.get('eval_frequency', 10)
            negamax_results = None

            if iteration % eval_frequency == 0:
                # Save numbered checkpoint
                self.saveCheckpoint(folder=self.checkpoint_folder, filename=f'checkpoint_{iteration}.pth.tar')

                # Evaluate vs NegaMax
                negamax_results = self.evaluate_vs_negamax(
                    num_games=self.args.get('negamax_eval_games', 20),
                    board_size=9,  # Always evaluate on full-size board
                    negamax_depth=self.args.get('negamax_depth', 3)
                )

            # Always save latest model
            self.saveCheckpoint(folder=self.checkpoint_folder, filename='best.pth.tar')

            # Step learning rate scheduler
            if self.scheduler is not None:
                old_lr = self.optimizer.param_groups[0]['lr']
                self.scheduler.step()
                new_lr = self.optimizer.param_groups[0]['lr']
                if old_lr != new_lr:
                    print(f"\n*** Learning rate reduced: {old_lr:.6f} → {new_lr:.6f} ***\n")

            # Log iteration summary (using training steps as x-axis)
            if self.use_wandb:
                # Calculate timing metrics
                iteration_time = time.time() - iteration_start_time
                total_elapsed = time.time() - training_start_time

                # Calculate self-play statistics
                total_selfplay = iteration_outcomes['p1_wins'] + iteration_outcomes['p2_wins'] + iteration_outcomes['draws']
                starting_player_winrate = iteration_outcomes['p1_wins'] / total_selfplay if total_selfplay > 0 else 0.0

                log_dict = {
                    "iteration/number": iteration,
                    "timing/iteration_time_seconds": iteration_time,
                    "timing/total_elapsed_seconds": total_elapsed,
                    "timing/total_elapsed_hours": total_elapsed / 3600,
                    "timing/steps_per_hour": self.total_training_steps / (total_elapsed / 3600) if total_elapsed > 0 else 0,
                    "iteration/training_examples": num_train_examples,
                    "iteration/examples_this_iter": len(iterationTrainExamples),
                    "iteration/learning_rate": self.optimizer.param_groups[0]['lr'],
                    "selfplay/starting_player_wins": iteration_outcomes['p1_wins'],
                    "selfplay/non_starting_player_wins": iteration_outcomes['p2_wins'],
                    "selfplay/draws": iteration_outcomes['draws'],
                    "selfplay/total_games": total_selfplay,
                    "selfplay/starting_player_winrate": starting_player_winrate,
                }

                # Add NegaMax evaluation results if available
                if negamax_results:
                    total_negamax = negamax_results['alphazero_wins'] + negamax_results['negamax_wins']
                    negamax_winrate = negamax_results['alphazero_wins'] / total_negamax if total_negamax > 0 else 0.5
                    log_dict.update({
                        "eval_negamax/alphazero_wins": negamax_results['alphazero_wins'],
                        "eval_negamax/negamax_wins": negamax_results['negamax_wins'],
                        "eval_negamax/draws": negamax_results['draws'],
                        "eval_negamax/alphazero_winrate": negamax_winrate,
                    })

                # Log iteration summary at current training step
                wandb.log(log_dict, step=self.total_training_steps)

    def _create_batch_generator(self, size_examples, board_size, batch_size, max_train_samples):
        """
        Generator that yields batches for a single board size.

        Handles epoch/chunk logic internally, yielding one batch at a time.
        Memory-efficient: only materializes one batch at a time using index slicing.

        Args:
            size_examples: List of (state, pi, v) tuples for this size
            board_size: Board size (5, 7, or 9)
            batch_size: Number of examples per batch
            max_train_samples: Max samples per epoch (for memory efficiency)

        Yields:
            tuple: (batch, board_size) where batch is list of (state, pi, v)
        """
        buffer_size = len(size_examples)
        if buffer_size == 0:
            return

        min_coverage_ratio = self.args.get('min_coverage_ratio', 1.0)
        base_epochs = self.args.get('epochs', 10)

        if max_train_samples and buffer_size > max_train_samples:
            # Memory constrained: partition buffer into chunks
            min_epochs_for_coverage = int(np.ceil(buffer_size * min_coverage_ratio / max_train_samples))
            actual_epochs = max(base_epochs, min_epochs_for_coverage)
            chunk_size = max_train_samples
        else:
            # No memory constraint: use all examples
            actual_epochs = base_epochs
            chunk_size = buffer_size

        # Shuffle indices once
        indices = np.arange(buffer_size)
        np.random.shuffle(indices)

        for epoch in range(actual_epochs):
            # Get chunk indices for this epoch (non-overlapping partitions)
            start = epoch * chunk_size
            end = min(start + chunk_size, buffer_size)

            # Handle wrap-around if we need more coverage
            if start >= buffer_size:
                # Reshuffle for additional passes
                np.random.shuffle(indices)
                start = 0
                end = min(chunk_size, buffer_size)

            chunk_indices = indices[start:end]

            # Yield batches one at a time (memory efficient - don't materialize full chunk)
            for batch_start in range(0, len(chunk_indices), batch_size):
                batch_end = min(batch_start + batch_size, len(chunk_indices))
                batch_indices = chunk_indices[batch_start:batch_end]
                # Only materialize this single batch
                batch = [size_examples[i] for i in batch_indices]
                yield batch, board_size

    def train(self, examples):
        """
        Train neural network on examples with round-robin batching across board sizes.

        Uses round-robin scheduling to alternate batches between different board sizes,
        preventing overfitting to any single size. This reduces loss oscillation when
        training on multiple board sizes with limited samples.

        Logs training metrics per mini-batch step (aligned with AlphaZero paper).

        Args:
            examples: List of (state_array, pi, v, board_size) tuples
                - state_array: Numpy array of board state [9, num_positions]
                - pi: Target policy (MCTS visit counts)
                - v: Target value (game outcome)
                - board_size: Size of board (for multi-size training)
        """
        from src.models.graph_builder import AbaloneGraphBuilder

        self.network.train()

        batch_size = self.args.get('batch_size', 64)
        max_train_samples = self.args.get('max_train_samples', None)

        # Group examples by board size for size-homogeneous batching
        print("\n  Grouping examples by board size...")
        examples_by_size = {}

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

        # Print distribution and calculate total batches per size
        total_batches_by_size = {}
        for size in sorted(examples_by_size.keys()):
            num_examples = len(examples_by_size[size])
            base_epochs = self.args.get('epochs', 10)

            # Calculate effective epochs (same logic as _create_batch_generator)
            if max_train_samples and num_examples > max_train_samples:
                min_coverage_ratio = self.args.get('min_coverage_ratio', 1.0)
                min_epochs = int(np.ceil(num_examples * min_coverage_ratio / max_train_samples))
                actual_epochs = max(base_epochs, min_epochs)
                samples_per_epoch = max_train_samples
            else:
                actual_epochs = base_epochs
                samples_per_epoch = num_examples

            total_samples = actual_epochs * samples_per_epoch
            num_batches = (total_samples + batch_size - 1) // batch_size
            total_batches_by_size[size] = num_batches

            print(f"    {size}×{size}: {num_examples} examples, {actual_epochs} epochs, ~{num_batches} batches")

        # Create batch generators for each size
        print("\n  Round-robin training across sizes...")
        batch_generators = {}
        for board_size in sorted(examples_by_size.keys()):
            batch_generators[board_size] = self._create_batch_generator(
                examples_by_size[board_size],
                board_size,
                batch_size,
                max_train_samples
            )

        # Precompute graph builders (one per size, reused)
        graph_builders = {size: AbaloneGraphBuilder(board_size=size) for size in examples_by_size.keys()}

        # Training stats per size
        stats_by_size = {size: {'loss': 0, 'pi_loss': 0, 'v_loss': 0, 'batches': 0}
                        for size in examples_by_size.keys()}

        # Aggregated logging for reduced wandb traffic
        batch_log_frequency = self.args.get('batch_log_frequency', 50)
        accum_stats = {size: {'loss': 0, 'pi_loss': 0, 'v_loss': 0, 'count': 0}
                      for size in examples_by_size.keys()}

        # Round-robin until all generators exhausted
        active_sizes = list(batch_generators.keys())
        total_batches = 0
        round_num = 0

        while active_sizes:
            round_num += 1
            sizes_to_remove = []

            for board_size in active_sizes:
                try:
                    batch, _ = next(batch_generators[board_size])
                except StopIteration:
                    sizes_to_remove.append(board_size)
                    continue

                # Process this batch
                state_arrays, target_pis, target_vs = zip(*batch)

                # Build batched graph input
                graph_builder = graph_builders[board_size]
                states_array = np.array(state_arrays)
                graph_data = graph_builder.batch_state_to_graph_with_global_node(states_array)
                graph_input = graph_data

                # Move to device
                device = next(self.network.parameters()).device
                graph_input['node_features'] = graph_input['node_features'].to(device)
                graph_input['edge_index'] = graph_input['edge_index'].to(device)
                graph_input['edge_attr'] = graph_input['edge_attr'].to(device)
                graph_input['batch'] = graph_input['batch'].to(device)

                target_pis_t = torch.FloatTensor(np.array(target_pis)).to(device)
                target_vs_t = torch.FloatTensor(np.array(target_vs)).unsqueeze(1).to(device)

                # Forward pass
                out_pi, out_v = self.network.shared_network(graph_input, return_value=True)

                # Compute losses
                pi_loss = -torch.sum(target_pis_t * torch.log(out_pi + 1e-8), dim=1).mean()
                v_loss = F.mse_loss(out_v, target_vs_t)
                total_loss_batch = pi_loss + v_loss

                # Backward pass
                self.optimizer.zero_grad()
                total_loss_batch.backward()
                self.optimizer.step()

                # Increment training step counter
                self.total_training_steps += 1
                total_batches += 1

                # Accumulate stats
                loss_val = total_loss_batch.item()
                pi_val = pi_loss.item()
                v_val = v_loss.item()

                stats_by_size[board_size]['loss'] += loss_val
                stats_by_size[board_size]['pi_loss'] += pi_val
                stats_by_size[board_size]['v_loss'] += v_val
                stats_by_size[board_size]['batches'] += 1

                accum_stats[board_size]['loss'] += loss_val
                accum_stats[board_size]['pi_loss'] += pi_val
                accum_stats[board_size]['v_loss'] += v_val
                accum_stats[board_size]['count'] += 1

                # Log at intervals
                if self.use_wandb and accum_stats[board_size]['count'] >= batch_log_frequency:
                    count = accum_stats[board_size]['count']
                    wandb.log({
                        f"train/total_loss_size{board_size}": accum_stats[board_size]['loss'] / count,
                        f"train/policy_loss_size{board_size}": accum_stats[board_size]['pi_loss'] / count,
                        f"train/value_loss_size{board_size}": accum_stats[board_size]['v_loss'] / count,
                        "train/training_step": self.total_training_steps,
                    }, step=self.total_training_steps)

                    # Reset accumulators for this size
                    accum_stats[board_size] = {'loss': 0, 'pi_loss': 0, 'v_loss': 0, 'count': 0}

                # Memory cleanup
                del graph_data, graph_input, target_pis_t, target_vs_t, out_pi, out_v, total_loss_batch

            # Remove exhausted sizes and flush their accumulated stats
            for size in sizes_to_remove:
                active_sizes.remove(size)
                # Flush remaining accumulated stats for this size to wandb
                if self.use_wandb and accum_stats[size]['count'] > 0:
                    count = accum_stats[size]['count']
                    wandb.log({
                        f"train/total_loss_size{size}": accum_stats[size]['loss'] / count,
                        f"train/policy_loss_size{size}": accum_stats[size]['pi_loss'] / count,
                        f"train/value_loss_size{size}": accum_stats[size]['v_loss'] / count,
                        "train/training_step": self.total_training_steps,
                    }, step=self.total_training_steps)
                    accum_stats[size] = {'loss': 0, 'pi_loss': 0, 'v_loss': 0, 'count': 0}
                print(f"    Size {size}×{size} complete: {stats_by_size[size]['batches']} batches")

            # Periodic memory cleanup
            if round_num % 10 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Final logging for any remaining accumulated stats
        if self.use_wandb:
            for board_size in examples_by_size.keys():
                if accum_stats[board_size]['count'] > 0:
                    count = accum_stats[board_size]['count']
                    wandb.log({
                        f"train/total_loss_size{board_size}": accum_stats[board_size]['loss'] / count,
                        f"train/policy_loss_size{board_size}": accum_stats[board_size]['pi_loss'] / count,
                        f"train/value_loss_size{board_size}": accum_stats[board_size]['v_loss'] / count,
                        "train/training_step": self.total_training_steps,
                    }, step=self.total_training_steps)

        # Print summary
        print(f"\n  Training complete: {total_batches} batches, {self.total_training_steps:,} total steps")
        for size in sorted(stats_by_size.keys()):
            s = stats_by_size[size]
            if s['batches'] > 0:
                avg_loss = s['loss'] / s['batches']
                avg_pi = s['pi_loss'] / s['batches']
                avg_v = s['v_loss'] / s['batches']
                print(f"    {size}×{size}: {s['batches']} batches, avg loss: {avg_loss:.4f} (pi: {avg_pi:.4f}, v: {avg_v:.4f})")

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

    def evaluate_vs_negamax(self, num_games=20, board_size=9, negamax_depth=3):
        """
        Evaluate AlphaZero agent against NegaMax baseline.

        Uses parallel evaluation when num_workers > 1 for faster execution.

        Args:
            num_games: Number of games to play (default: 20)
            board_size: Board size to use (default: 9)
            negamax_depth: Search depth for NegaMax agent (default: 3)

        Returns:
            dict: Results with keys 'alphazero_wins', 'negamax_wins', 'draws'
        """
        # Use parallel evaluation if workers are available
        if self.num_workers and self.num_workers > 1:
            from src.training.parallel_self_play import parallel_negamax_eval

            # Get CPU state dict for workers
            cpu_state_dict = {k: v.cpu() for k, v in self.network.shared_network.state_dict().items()}

            # Build args dict for workers
            eval_args = self.args.copy()
            eval_args['board_size'] = board_size

            return parallel_negamax_eval(
                cpu_state_dict,
                eval_args,
                num_games=num_games,
                negamax_depth=negamax_depth,
                num_workers=self.num_workers
            )

        # Sequential evaluation (original code path)
        print(f"\n{'='*60}")
        print(f"Evaluating vs NegaMax (depth={negamax_depth}, board_size={board_size})")
        print(f"{'='*60}")

        # Create game instance for evaluation
        eval_game = AbaloneGame(board_size=board_size)

        # Create NegaMax agents for both players
        negamax_p1 = NegaMaxAgent(player=1, board_size=board_size, search_depth=negamax_depth)
        negamax_p2 = NegaMaxAgent(player=2, board_size=board_size, search_depth=negamax_depth)

        # Create CPU network for AlphaZero evaluation
        from src.models.scalable_alphazero_gnn import create_scalable_alphazero_networks
        num_positions = {5: 19, 7: 37, 9: 61}[board_size]
        action_dim = num_positions * 6 * 7

        alphazero_net, _ = create_scalable_alphazero_networks(
            state_dim=(9, num_positions),
            action_dim=action_dim,
            hidden_dim=self.args.get('hidden_dim', 512),
            num_layers=self.args.get('num_layers', 3),
            dropout=self.args.get('dropout', 0.3),
            edge_feature_dim=6,
            mlp_layers=self.args.get('mlp_layers', 1),
            device='cpu'
        )
        alphazero_net.shared_network.load_state_dict(self.network.shared_network.state_dict())
        alphazero_net.eval()

        # Create MCTS for AlphaZero
        alphazero_mcts = MCTS(eval_game, alphazero_net.shared_network, self.args)

        results = {'alphazero_wins': 0, 'negamax_wins': 0, 'draws': 0}

        for game_idx in range(num_games):
            # Alternate who plays as player 1
            if game_idx % 2 == 0:
                # AlphaZero is player 1, NegaMax is player 2
                winner = self._play_vs_negamax(
                    alphazero_mcts, negamax_p2, eval_game,
                    alphazero_player=1
                )
                if winner == 1:
                    results['alphazero_wins'] += 1
                elif winner == -1:
                    results['negamax_wins'] += 1
                else:
                    results['draws'] += 1
            else:
                # NegaMax is player 1, AlphaZero is player 2
                winner = self._play_vs_negamax(
                    alphazero_mcts, negamax_p1, eval_game,
                    alphazero_player=2
                )
                if winner == -1:
                    results['alphazero_wins'] += 1
                elif winner == 1:
                    results['negamax_wins'] += 1
                else:
                    results['draws'] += 1

            print(f"  Game {game_idx + 1}/{num_games}: "
                  f"AlphaZero {results['alphazero_wins']}W - "
                  f"NegaMax {results['negamax_wins']}W - "
                  f"{results['draws']}D")

        # Print final results
        print(f"\n{'='*60}")
        print(f"Evaluation vs NegaMax Complete")
        print(f"{'='*60}")
        print(f"  AlphaZero: {results['alphazero_wins']} wins")
        print(f"  NegaMax:   {results['negamax_wins']} wins")
        print(f"  Draws:     {results['draws']}")
        total_decisive = results['alphazero_wins'] + results['negamax_wins']
        if total_decisive > 0:
            win_rate = results['alphazero_wins'] / total_decisive
            print(f"  AlphaZero win rate: {win_rate:.1%}")
        print(f"{'='*60}\n")

        # Cleanup
        del alphazero_net, alphazero_mcts
        gc.collect()

        return results

    def _play_vs_negamax(self, alphazero_mcts, negamax_agent, game, alphazero_player):
        """
        Play one game between AlphaZero and NegaMax.

        Args:
            alphazero_mcts: MCTS instance for AlphaZero
            negamax_agent: NegaMaxAgent instance
            game: AbaloneGame instance
            alphazero_player: Which player AlphaZero is (1 or 2)

        Returns:
            int: Game result (1 if player 1 wins, -1 if player 2 wins, 0 for draw)
        """
        # Get initial board with random starting player
        board, current_player = game.getInitBoardAndPlayer()

        move_count = 0
        max_moves = self.args.get('maxMoves', 500)

        while move_count < max_moves:
            move_count += 1

            # Get valid moves
            valids = game.getValidMoves(game.getCanonicalForm(board, current_player), 1)

            # Check if game is over
            if valids.sum() == 0 or game.getGameEnded(board, current_player) != 0:
                break

            # Select action based on which agent's turn it is
            if current_player == alphazero_player:
                # AlphaZero's turn
                canonical_board = game.getCanonicalForm(board, current_player)
                pi = alphazero_mcts.getActionProb(canonical_board, temp=0)
                action = np.argmax(pi)
            else:
                # NegaMax's turn
                action = negamax_agent.select_action(board)
                if action is None:
                    # No valid moves - game over
                    break

            # Execute move
            board, current_player = game.getNextState(board, current_player, action)

        # Get game result
        result = game.getGameEnded(board, 1)

        return result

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
            'total_training_steps': self.total_training_steps,
            'args': self.args,  # Save training args for reproducibility
        }

        # Save scheduler state if using scheduler
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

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

        # Load scheduler if available
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"  Loaded scheduler state (current LR: {current_lr:.6f})")

        # Load training history if available
        self.trainExamplesHistory = checkpoint.get('train_examples_history', [])
        if self.trainExamplesHistory:
            print(f"  Loaded {len(self.trainExamplesHistory)} training example histories")

        # Load iteration counter if available
        self.current_iteration = checkpoint.get('current_iteration', 0)
        if self.current_iteration > 0:
            print(f"  Resuming from iteration {self.current_iteration}")

        # Load training steps counter if available
        self.total_training_steps = checkpoint.get('total_training_steps', 0)
        if self.total_training_steps > 0:
            print(f"  Resuming from training step {self.total_training_steps}")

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
