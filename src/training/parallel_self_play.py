"""
Proper parallel self-play using torch.multiprocessing with shared memory.

This approach shares the model weights across processes using shared memory,
avoiding the need to copy the entire model to each worker.
"""

import torch
import torch.multiprocessing as mp
import numpy as np
from pathlib import Path


def _compute_discounted_returns_worker(trainExamples, step_rewards, terminal_r, terminal_player, gamma, board_size):
    """
    Compute returns incorporating step rewards and terminal outcome (same logic as trainer).

    V(s_t) = sum(my future marble eliminations) + terminal_outcome

    No discounting is applied since terminal outcome is not discounted.

    Key design:
    - Step rewards (marble eliminations) are NOT discounted
    - Terminal outcome is NOT discounted (every move knows who won)
    - Only include rewards from the SAME player's future moves (ignore opponent)
    - Step rewards are bonuses on top of win/loss (they don't replace terminal)

    Args:
        trainExamples: List of [state, player, policy, None]
        step_rewards: List of step rewards (one per move, from that player's perspective)
        terminal_r: Terminal outcome
        terminal_player: Player perspective for terminal outcome
        gamma: Discount factor (NOT USED - kept for compatibility)
        board_size: Size of the board (for multi-size training)

    Returns:
        List of (state, policy, value, board_size) tuples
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

        result.append((state, policy, total_value, board_size))

    return result


def self_play_worker(worker_id, model_state_dict, args, num_episodes, result_queue):
    """
    Worker function for parallel self-play.

    Args:
        worker_id: ID of this worker
        model_state_dict: Shared model weights (in CPU memory)
        args: MCTS and training arguments
        num_episodes: Number of episodes this worker should play
        result_queue: Queue to send results back
    """
    import sys
    import traceback
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))

    try:
        import random

        # Limit PyTorch threads to avoid contention between workers
        torch.set_num_threads(1)

        from src.mcts.mcts import MCTS
        from src.mcts.abalone_game import AbaloneGame
        from src.models.scalable_alphazero_gnn import create_scalable_alphazero_networks
        from src.models.graph_builder import AbaloneGraphBuilder
        from src.environment.board import AbaloneBoard

        # Set worker-specific seed for reproducibility
        base_seed = args.get('seed', None)
        if base_seed is not None:
            worker_seed = base_seed + worker_id
            torch.manual_seed(worker_seed)
            np.random.seed(worker_seed)
            random.seed(worker_seed)
            print(f"Worker {worker_id}: Starting {num_episodes} episodes (seed={worker_seed})")
        else:
            print(f"Worker {worker_id}: Starting {num_episodes} episodes")
    except Exception as e:
        print(f"Worker {worker_id}: Failed to import modules: {e}")
        traceback.print_exc()
        result_queue.put({
            'worker_id': worker_id,
            'examples': [],
            'num_episodes': 0,
            'error': str(e)
        })
        return

    try:
        # Get board configuration
        board_size = args.get('board_size', 9)
        num_positions = {5: 19, 7: 37, 9: 61}[board_size]
        action_dim = num_positions * 6 * 7
        radius = {5: 2, 7: 3, 9: 4}[board_size]

        # Create CPU model for this worker
        print(f"Worker {worker_id}: Creating network (board_size={board_size})...")
        policy_net, _ = create_scalable_alphazero_networks(
            state_dim=(9, num_positions),
            action_dim=action_dim,
            hidden_dim=args['hidden_dim'],
            num_layers=args['num_layers'],
            dropout=args.get('dropout', 0.3),
            edge_feature_dim=6,
            mlp_layers=args.get('mlp_layers', 1),
            device='cpu'
        )

        # Load shared weights
        print(f"Worker {worker_id}: Loading model weights...")
        policy_net.shared_network.load_state_dict(model_state_dict)
        policy_net.eval()

        print(f"Worker {worker_id}: Initializing game and MCTS...")
        game = AbaloneGame(board_size=board_size)
        mcts = MCTS(game, policy_net.shared_network, args)

        all_examples = []
        outcomes = {'p1_wins': 0, 'p2_wins': 0, 'draws': 0, 'resignations': 0}
        print(f"Worker {worker_id}: Ready to start self-play")
    except Exception as e:
        print(f"Worker {worker_id}: Failed during setup: {e}")
        traceback.print_exc()
        result_queue.put({
            'worker_id': worker_id,
            'examples': [],
            'num_episodes': 0,
            'error': f"Setup failed: {str(e)}"
        })
        return

    try:
        # Check if using intermediate rewards
        use_intermediate_rewards = args.get('use_intermediate_rewards', False)
        reward_discount = args.get('reward_discount', 0.99)

        # Resignation threshold - if enabled, resign when value prediction is very negative
        resignation_enabled = args.get('resignation_enabled', False)
        resignation_threshold = args.get('resignation_threshold', -0.99)

        import gc
        for ep_idx in range(num_episodes):
            # Reset MCTS tree for new episode
            # Clear previous MCTS to free memory
            if ep_idx > 0:
                del mcts
                gc.collect()  # Force garbage collection
            mcts = MCTS(game, policy_net.shared_network, args)

            # Execute one episode
            print(f"Worker {worker_id}: Starting episode {ep_idx+1}/{num_episodes}")
            trainExamples = []
            step_rewards = []  # Track rewards for intermediate reward mode

            # Get initial board with random starting player
            board, current_player = game.getInitBoardAndPlayer()
            episode_step = 0
            max_moves = args.get('maxMoves', 500)

            while episode_step < max_moves:
                episode_step += 1

                # Reduce print frequency to avoid I/O contention
                if episode_step % 100 == 0:
                    print(f"Worker {worker_id}: Episode {ep_idx+1}, move {episode_step}/{max_moves}")

                # Get canonical form
                canonical_board = game.getCanonicalForm(board, current_player)
                temp = int(episode_step < args.get('tempThreshold', 15))
                pi = mcts.getActionProb(canonical_board, temp=temp)

                # Check resignation if enabled (after a few moves to avoid early resignations)
                if resignation_enabled and episode_step > 100:
                    # Get value prediction from network
                    graph_builder = AbaloneGraphBuilder(board_size=board_size)
                    state_array = canonical_board.get_state()
                    graph_data = graph_builder.state_to_graph_with_global_node(state_array)

                    with torch.no_grad():
                        graph_input = {
                            'node_features': graph_data['node_features'].to('cpu'),
                            'edge_index': graph_data['edge_index'].to('cpu'),
                            'edge_attr': graph_data['edge_attr'].to('cpu'),
                            'batch': torch.zeros(graph_data['node_features'].shape[0], dtype=torch.long).to('cpu')
                        }
                        _, value = policy_net.shared_network(graph_input, return_value=True)
                        value_pred = value.item()

                    # If value prediction is very negative, resign (current player loses)
                    if value_pred < resignation_threshold:
                        # Current player resigns, opponent wins
                        r = -1  # Current player loses

                        # Assign values to all examples
                        if use_intermediate_rewards:
                            result = _compute_discounted_returns_worker(
                                trainExamples, step_rewards, r, current_player, reward_discount, board_size
                            )
                        else:
                            result = [
                                (x[0], x[2], r * ((-1) ** (x[1] != current_player)), board_size)
                                for x in trainExamples
                            ]
                        all_examples.extend(result)

                        # Track outcome
                        outcomes['resignations'] += 1
                        winner = 3 - current_player  # Opponent wins
                        starting_player = trainExamples[0][1]
                        if winner == starting_player:
                            outcomes['p1_wins'] += 1
                        else:
                            outcomes['p2_wins'] += 1

                        print(f"Worker {worker_id}: Episode {ep_idx+1}/{num_episodes} - Player {current_player} "
                              f"RESIGNED at move {episode_step} (value={value_pred:.3f})")
                        break  # End episode

                # Store training example (MUST be inside loop!)
                trainExamples.append([canonical_board, current_player, pi, None])

                # Sample action
                action = np.random.choice(len(pi), p=pi)

                # Calculate step reward if using intermediate rewards
                step_reward = 0.0
                if use_intermediate_rewards:
                    # Count opponent marbles before move
                    opponent = 3 - current_player
                    opponent_count_before = np.count_nonzero(board._board == opponent)

                # NOTE: With color-swap canonical form (no rotation), actions are valid
                # in both canonical and original space. No transformation needed.

                # Execute action
                board, current_player = game.getNextState(board, current_player, action)

                # Calculate step reward if using intermediate rewards
                if use_intermediate_rewards:
                    opponent_count_after = np.count_nonzero(board._board == opponent)
                    marbles_eliminated = opponent_count_before - opponent_count_after
                    if marbles_eliminated > 0:
                        step_reward = 0.15 * marbles_eliminated  # Match env reward
                    step_rewards.append(step_reward)

                # Check if game ended
                r = game.getGameEnded(board, current_player)

                if r != 0:
                    # Game ended - assign values to all examples
                    if use_intermediate_rewards:
                        # Compute discounted returns
                        result = _compute_discounted_returns_worker(
                            trainExamples, step_rewards, r, current_player, reward_discount, board_size
                        )
                    else:
                        # Standard AlphaZero: only terminal outcome
                        result = [
                            (x[0], x[2], r * ((-1) ** (x[1] != current_player)), board_size)
                            for x in trainExamples
                        ]
                    all_examples.extend(result)
                    # r is from current_player's perspective: r=1 means current_player won
                    winner = current_player if r == 1 else (3 - current_player)
                    # Track outcome - check if starting player won
                    # trainExamples[0][1] is the starting player
                    starting_player = trainExamples[0][1]
                    if winner == starting_player:
                        outcomes['p1_wins'] += 1
                    else:
                        outcomes['p2_wins'] += 1
                    print(f"Worker {worker_id}: Episode {ep_idx+1}/{num_episodes} complete "
                          f"(Player {winner} won, {episode_step} moves)")
                    break
            else:
                # Max moves reached - timeout (draw)
                outcomes['draws'] += 1
                skip_draws = args.get('skip_draws', False)
                if skip_draws:
                    print(f"Worker {worker_id}: Episode {ep_idx+1}/{num_episodes} timeout ({episode_step} moves) - SKIPPING")
                    # Don't add any examples from draws
                else:
                    if use_intermediate_rewards:
                        result = _compute_discounted_returns_worker(
                            trainExamples, step_rewards, 0, current_player, reward_discount, board_size
                        )
                    else:
                        result = [(x[0], x[2], 0, board_size) for x in trainExamples]
                    all_examples.extend(result)
                    print(f"Worker {worker_id}: Episode {ep_idx+1}/{num_episodes} timeout ({episode_step} moves)")

    except Exception as e:
        print(f"Worker {worker_id}: Error during self-play: {e}")
        traceback.print_exc()
        result_queue.put({
            'worker_id': worker_id,
            'examples': all_examples,  # Return what we have so far
            'num_episodes': ep_idx,  # Actual episodes completed
            'error': f"Episode {ep_idx+1} failed: {str(e)}"
        })
        return

    # Send results back
    print(f"Worker {worker_id}: Sending {len(all_examples)} examples to queue")
    result_queue.put({
        'worker_id': worker_id,
        'examples': all_examples,
        'num_episodes': num_episodes,
        'outcomes': outcomes
    })

    print(f"Worker {worker_id}: Finished successfully")


def parallel_self_play(network, args, num_episodes, num_workers=4):
    """
    Execute self-play episodes in parallel.

    Args:
        network: Neural network (will be copied to CPU and shared)
        args: Training arguments
        num_episodes: Total number of episodes to run
        num_workers: Number of parallel workers

    Returns:
        List of training examples
    """
    import time
    import os

    # Check CPU count
    cpu_count = os.cpu_count() or 1

    print(f"\n{'='*60}")
    print(f"Parallel Self-Play: {num_workers} workers, {num_episodes} episodes")
    print(f"Available CPUs: {cpu_count}")
    if num_workers > cpu_count:
        print(f"WARNING: More workers ({num_workers}) than CPUs ({cpu_count}) - expect slowdown!")
    print(f"{'='*60}")

    # Move network to CPU and get state dict for sharing
    cpu_network = network.to('cpu')
    model_state_dict = cpu_network.shared_network.state_dict()

    # Share the state dict across processes
    for key in model_state_dict:
        model_state_dict[key] = model_state_dict[key].share_memory_()

    # Calculate episodes per worker
    episodes_per_worker = num_episodes // num_workers
    extra_episodes = num_episodes % num_workers

    print(f"\nDistribution:")
    for worker_id in range(num_workers):
        worker_episodes = episodes_per_worker + (1 if worker_id < extra_episodes else 0)
        print(f"  Worker {worker_id}: {worker_episodes} episodes")

    # Create result queue
    mp.set_start_method('spawn', force=True)
    result_queue = mp.Queue()

    # Create worker processes
    print(f"\nStarting workers...")
    start_time = time.time()
    processes = []
    for worker_id in range(num_workers):
        worker_episodes = episodes_per_worker + (1 if worker_id < extra_episodes else 0)

        p = mp.Process(
            target=self_play_worker,
            args=(worker_id, model_state_dict, args, worker_episodes, result_queue)
        )
        p.start()
        processes.append(p)
        print(f"  Worker {worker_id} started (PID: {p.pid})")

    # Collect results with progress tracking
    print(f"\nCollecting results...")
    all_examples = []
    all_outcomes = {'p1_wins': 0, 'p2_wins': 0, 'draws': 0, 'resignations': 0}
    completed_workers = 0
    errors = []

    for _ in range(num_workers):
        try:
            # Add timeout to detect hung workers (30 minutes per worker)
            result = result_queue.get(timeout=2700)
            completed_workers += 1
            all_examples.extend(result['examples'])
            # Aggregate outcomes
            if 'outcomes' in result:
                for key in all_outcomes:
                    all_outcomes[key] += result['outcomes'].get(key, 0)
            elapsed = time.time() - start_time

            if 'error' in result:
                error_msg = result['error']
                errors.append(f"Worker {result['worker_id']}: {error_msg}")
                print(f"  [{completed_workers}/{num_workers}] Worker {result['worker_id']} FAILED: {error_msg}")
            else:
                print(f"  [{completed_workers}/{num_workers}] Worker {result['worker_id']} completed "
                      f"({len(result['examples'])} examples, {elapsed:.1f}s elapsed)")
        except Exception as e:
            print(f"  ERROR: Failed to get result from worker: {e}")
            errors.append(f"Queue timeout or error: {str(e)}")
            # Try to terminate hung workers
            for p in processes:
                if p.is_alive():
                    print(f"  Terminating hung worker (PID: {p.pid})...")
                    p.terminate()
            break

    # Wait for all processes to finish (with timeout)
    print("\nWaiting for all processes to finish...")
    for p in processes:
        p.join(timeout=10)
        if p.is_alive():
            print(f"  Force killing worker (PID: {p.pid})...")
            p.kill()
            p.join()

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    if errors:
        print(f"Parallel self-play completed WITH ERRORS:")
        for error in errors:
            print(f"  - {error}")
    else:
        print(f"Parallel self-play complete!")
    print(f"  Total time: {total_time:.1f}s")
    if len(all_examples) > 0:
        print(f"  Total examples: {len(all_examples)}")
        print(f"  Avg time per example: {total_time/len(all_examples):.2f}s")
    else:
        print(f"  WARNING: No examples collected (all games were draws and skip_draws=True)")
        print(f"  Returning empty list - trainer will reuse previous iteration data")
    print(f"{'='*60}\n")

    return all_examples, all_outcomes
