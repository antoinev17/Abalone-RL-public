"""
Proper parallel self-play using torch.multiprocessing with shared memory.

This approach shares the model weights across processes using shared memory,
avoiding the need to copy the entire model to each worker.
"""

import queue
import torch
import torch.multiprocessing as mp
import numpy as np
from pathlib import Path

def self_play_worker(worker_id, model_state_dict, args, num_episodes, result_queue, timeout_counter=None):
    """
    Worker function for parallel self-play.

    Args:
        worker_id: ID of this worker
        model_state_dict: Shared model weights (in CPU memory)
        args: MCTS and training arguments
        num_episodes: Number of episodes this worker should play
        result_queue: Queue to send results back
        timeout_counter: Shared counter for early termination (optional)
            When provided, workers increment this on timeout and check it
            periodically. If counter >= threshold, workers terminate early.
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
        # print(f"Worker {worker_id}: Loading model weights...")
        policy_net.shared_network.load_state_dict(model_state_dict)
        policy_net.eval()

        #print(f"Worker {worker_id}: Initializing game and MCTS...")
        game = AbaloneGame(board_size=board_size)
        mcts = MCTS(game, policy_net.shared_network, args)

        all_examples = []
        outcomes = {'p1_wins': 0, 'p2_wins': 0, 'draws': 0, 'resignations': 0}
        #print(f"Worker {worker_id}: Ready to start self-play")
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

        # Early termination threshold - stop all workers after N timeouts
        early_termination_threshold = args.get('early_termination_threshold', 2)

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

                # Check for early termination (every 20 moves)
                if timeout_counter is not None and episode_step % 20 == 0:
                    with timeout_counter.get_lock():
                        if timeout_counter.value >= early_termination_threshold:
                            # Other workers have timed out, terminate early
                            outcomes['draws'] += 1
                            print(f"Worker {worker_id}: Episode {ep_idx+1} EARLY TERMINATION "
                                  f"({timeout_counter.value} timeouts reached, move {episode_step})")
                            # Treat as draw - don't add examples from incomplete game
                            break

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

                # Increment shared timeout counter for early termination
                if timeout_counter is not None:
                    with timeout_counter.get_lock():
                        timeout_counter.value += 1
                        print(f"Worker {worker_id}: Episode {ep_idx+1}/{num_episodes} timeout ({episode_step} moves) "
                              f"[timeout_count={timeout_counter.value}]")

                skip_draws = args.get('skip_draws', False)
                if skip_draws:
                    print(f"Worker {worker_id}: Episode {ep_idx+1}/{num_episodes} timeout ({episode_step} moves) - SKIPPING")
                    # Don't add any examples from draws
                else:
                    result = [(x[0], x[2], 0, board_size) for x in trainExamples]
                    all_examples.extend(result)
                    if timeout_counter is None:  # Only print if not already printed above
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
    print(f"Parallel Self-Play: {num_episodes} episodes")
    print(f"Available CPUs: {cpu_count}")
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

    # Calculate distribution and identify active workers
    worker_distribution = []
    for worker_id in range(num_workers):
        worker_episodes = episodes_per_worker + (1 if worker_id < extra_episodes else 0)
        if worker_episodes > 0:
            worker_distribution.append((worker_id, worker_episodes))

    # Adjust num_workers to actual number needed
    active_workers = len(worker_distribution)

    print(f"\nDistribution:")
    print(f"  Total workers available: {num_workers}")
    print(f"  Active workers needed: {active_workers}")
    for worker_id, worker_episodes in worker_distribution:
        print(f"  Worker {worker_id}: {worker_episodes} episodes")

    if active_workers < num_workers:
        print(f"  Skipping {num_workers - active_workers} workers with 0 episodes")

    # Create result queue
    mp.set_start_method('spawn', force=True)
    result_queue = mp.Queue()

    # Create shared timeout counter for early termination
    # Only use when each worker has exactly 1 episode (workers >= episodes)
    use_early_termination = (active_workers >= num_episodes)
    timeout_counter = None
    if use_early_termination:
        timeout_counter = mp.Value('i', 0)  # Shared integer counter
        early_threshold = args.get('early_termination_threshold', 2)
        print(f"\n  Early termination ENABLED: will stop after {early_threshold} timeouts")
    else:
        print(f"\n  Early termination disabled (workers < episodes)")

    # Create worker processes (only for workers with episodes)
    print(f"\nStarting {active_workers} workers...")
    start_time = time.time()
    processes = []
    for worker_id, worker_episodes in worker_distribution:
        p = mp.Process(
            target=self_play_worker,
            args=(worker_id, model_state_dict, args, worker_episodes, result_queue, timeout_counter)
        )
        p.start()
        processes.append(p)
        #print(f"  Worker {worker_id} started (PID: {p.pid})")

    # Collect results with progress tracking
    print(f"\nCollecting results...")
    all_examples = []
    all_outcomes = {'p1_wins': 0, 'p2_wins': 0, 'draws': 0, 'resignations': 0}
    completed_workers = 0
    errors = []

    for _ in range(active_workers):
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
                print(f"  [{completed_workers}/{active_workers}] Worker {result['worker_id']} FAILED: {error_msg}")
            else:
                print(f"  [{completed_workers}/{active_workers}] Worker {result['worker_id']} completed "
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


def parallel_multi_size_self_play(network, base_args, episodes_per_size, num_workers=4):
    """
    Execute self-play episodes in parallel across multiple board sizes simultaneously.

    This function launches workers for ALL board sizes at once, maximizing CPU utilization.
    Instead of sequentially processing each size, workers are distributed across all sizes
    and launched together.

    Args:
        network: Neural network (will be copied to CPU and shared)
        base_args: Base training arguments (board_size will be overridden per worker)
        episodes_per_size: Dict mapping board_size -> num_episodes (e.g., {5: 12, 7: 24})
        num_workers: Total number of parallel workers to use across all sizes

    Returns:
        tuple: (all_examples, all_outcomes)
            - all_examples: List of training examples from all sizes
            - all_outcomes: Dict of aggregated outcomes across all sizes
    """
    import time
    import os

    # Check CPU count
    cpu_count = os.cpu_count() or 1

    print(f"\n{'='*60}")
    print(f"Parallel Multi-Size Self-Play")
    print(f"Available CPUs: {cpu_count}")
    print(f"Total workers: {num_workers}")
    print(f"{'='*60}")

    # Calculate total episodes
    total_episodes = sum(episodes_per_size.values())
    if total_episodes == 0:
        print("No episodes to run!")
        return [], {'p1_wins': 0, 'p2_wins': 0, 'draws': 0, 'resignations': 0}

    print(f"\nEpisode distribution by size:")
    for size in sorted(episodes_per_size.keys()):
        num_eps = episodes_per_size[size]
        percentage = 100 * num_eps / total_episodes
        print(f"  {size}×{size}: {num_eps} episodes ({percentage:.1f}%)")
    print(f"  Total: {total_episodes} episodes")

    # Move network to CPU and get state dict for sharing
    cpu_network = network.to('cpu')
    model_state_dict = cpu_network.shared_network.state_dict()

    # Share the state dict across processes
    for key in model_state_dict:
        model_state_dict[key] = model_state_dict[key].share_memory_()

    # Distribute workers across sizes
    # When workers < total_episodes: prioritize smaller boards (faster)
    # Fixed allocation: 1 worker for size 5, 2 for size 7, rest for size 9
    worker_assignments = []  # List of (worker_id, board_size, num_episodes)
    worker_id = 0

    if num_workers < total_episodes:
        # Fixed allocation: prioritize smaller boards which are faster
        fixed_allocation = {5: 1, 7: 2}  # 1 worker for board 5, 2 for board 7
        remaining_workers = num_workers

        for board_size in sorted(episodes_per_size.keys()):
            num_eps = episodes_per_size.get(board_size, 0)
            if num_eps == 0:
                continue

            if board_size in fixed_allocation:
                # Use fixed allocation for smaller boards
                size_workers = min(fixed_allocation[board_size], remaining_workers, num_eps)
            else:
                # Board 9 (or other larger sizes) gets all remaining workers
                size_workers = max(1, remaining_workers) if remaining_workers > 0 else 0

            if size_workers == 0:
                continue

            remaining_workers -= size_workers

            # Distribute episodes among workers for this size
            episodes_per_worker = num_eps // size_workers
            extra_episodes = num_eps % size_workers

            for i in range(size_workers):
                worker_episodes = episodes_per_worker + (1 if i < extra_episodes else 0)
                if worker_episodes > 0:
                    worker_assignments.append((worker_id, board_size, worker_episodes))
                    worker_id += 1
    else:
        # Proportional distribution when workers >= episodes
        for board_size in sorted(episodes_per_size.keys()):
            num_eps = episodes_per_size[board_size]
            if num_eps == 0:
                continue

            # Calculate workers for this size (proportional to episodes)
            size_worker_fraction = num_eps / total_episodes
            size_workers = max(1, int(num_workers * size_worker_fraction))

            # Distribute episodes among workers for this size
            episodes_per_worker = num_eps // size_workers
            extra_episodes = num_eps % size_workers

            for i in range(size_workers):
                worker_episodes = episodes_per_worker + (1 if i < extra_episodes else 0)
                if worker_episodes > 0:
                    worker_assignments.append((worker_id, board_size, worker_episodes))
                    worker_id += 1

        # If we have unused workers, distribute them to sizes with most episodes
        while worker_id < num_workers:
            # Find size with most episodes per worker
            size_loads = {}  # board_size -> episodes per worker
            for board_size in episodes_per_size.keys():
                size_workers_count = sum(1 for _, bs, _ in worker_assignments if bs == board_size)
                if size_workers_count > 0:
                    size_episodes = sum(eps for _, bs, eps in worker_assignments if bs == board_size)
                    size_loads[board_size] = size_episodes / size_workers_count

            if not size_loads:
                break

            # Add worker to most loaded size
            max_load_size = max(size_loads.keys(), key=lambda s: size_loads[s])

            # Take one episode from existing workers of this size and give to new worker
            stolen_episodes = 0
            for i, (wid, bs, eps) in enumerate(worker_assignments):
                if bs == max_load_size and eps > 1:
                    worker_assignments[i] = (wid, bs, eps - 1)
                    stolen_episodes += 1
                    if stolen_episodes >= 1:
                        break

            if stolen_episodes > 0:
                worker_assignments.append((worker_id, max_load_size, stolen_episodes))
                worker_id += 1
            else:
                # Can't redistribute further
                break

    active_workers = len(worker_assignments)

    print(f"\nWorker distribution:")
    print(f"  Active workers: {active_workers}")
    size_worker_counts = {}
    for worker_id, board_size, num_eps in worker_assignments:
        if board_size not in size_worker_counts:
            size_worker_counts[board_size] = []
        size_worker_counts[board_size].append((worker_id, num_eps))

    for board_size in sorted(size_worker_counts.keys()):
        workers = size_worker_counts[board_size]
        total_eps = sum(eps for _, eps in workers)
        print(f"  {board_size}×{board_size}: {len(workers)} workers, {total_eps} episodes")

    # Create result queue
    mp.set_start_method('spawn', force=True)
    result_queue = mp.Queue()

    # Create shared timeout counter for early termination
    # Only use when each worker has exactly 1 episode (workers >= total episodes)
    use_early_termination = (active_workers >= total_episodes)
    timeout_counter = None
    if use_early_termination:
        timeout_counter = mp.Value('i', 0)  # Shared integer counter
        early_threshold = base_args.get('early_termination_threshold', 2)
        print(f"\n  Early termination ENABLED: will stop after {early_threshold} timeouts")
    else:
        print(f"\n  Early termination disabled (workers < episodes)")

    # Launch ALL workers at once (across all sizes)
    print(f"\nLaunching {active_workers} workers across all sizes...")
    start_time = time.time()
    processes = []

    for worker_id, board_size, worker_episodes in worker_assignments:
        # Create size-specific args
        size_args = base_args.copy()
        size_args['board_size'] = board_size

        p = mp.Process(
            target=self_play_worker,
            args=(worker_id, model_state_dict, size_args, worker_episodes, result_queue, timeout_counter)
        )
        p.start()
        processes.append(p)
        print(f"  Worker {worker_id} started (size={board_size}, episodes={worker_episodes}, PID={p.pid})")

    # Collect results with progress tracking
    print(f"\nCollecting results from all workers...")
    all_examples = []
    all_outcomes = {'p1_wins': 0, 'p2_wins': 0, 'draws': 0, 'resignations': 0}
    completed_workers = 0
    errors = []

    for _ in range(active_workers):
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
                print(f"  [{completed_workers}/{active_workers}] Worker {result['worker_id']} FAILED: {error_msg}")
            else:
                print(f"  [{completed_workers}/{active_workers}] Worker {result['worker_id']} completed "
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
        print(f"Parallel multi-size self-play completed WITH ERRORS:")
        for error in errors:
            print(f"  - {error}")
    else:
        print(f"Parallel multi-size self-play complete!")
    print(f"  Total time: {total_time:.1f}s")
    if len(all_examples) > 0:
        print(f"  Total examples: {len(all_examples)}")
        print(f"  Avg time per episode: {total_time/total_episodes:.2f}s")
    else:
        print(f"  WARNING: No examples collected")
    print(f"{'='*60}\n")

    return all_examples, all_outcomes


def negamax_eval_worker(worker_id, model_state_dict, args, game_indices, negamax_depth, result_queue):
    """
    Worker function for parallel NegaMax evaluation.

    Args:
        worker_id: ID of this worker
        model_state_dict: Shared model weights (in CPU memory)
        args: MCTS and training arguments
        game_indices: List of (game_idx, alphazero_player) tuples to play
        negamax_depth: Search depth for NegaMax agent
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
        from src.agents.negamax_agent import NegaMaxAgent

        # Set worker-specific seed for reproducibility
        base_seed = args.get('seed', None)
        if base_seed is not None:
            worker_seed = base_seed + worker_id + 10000  # Offset to avoid collision with self-play seeds
            torch.manual_seed(worker_seed)
            np.random.seed(worker_seed)
            random.seed(worker_seed)

    except Exception as e:
        print(f"NegaMax eval worker {worker_id}: Failed to import modules: {e}")
        traceback.print_exc()
        result_queue.put({
            'worker_id': worker_id,
            'results': [],
            'error': str(e)
        })
        return

    try:
        # Get board configuration
        board_size = args.get('board_size', 9)
        num_positions = {5: 19, 7: 37, 9: 61}[board_size]
        action_dim = num_positions * 6 * 7

        # Create CPU model for this worker
        policy_net, _ = create_scalable_alphazero_networks(
            state_dim=(9, num_positions),
            action_dim=action_dim,
            hidden_dim=args.get('hidden_dim', 512),
            num_layers=args.get('num_layers', 3),
            dropout=args.get('dropout', 0.3),
            edge_feature_dim=6,
            mlp_layers=args.get('mlp_layers', 1),
            device='cpu'
        )

        # Load shared weights
        policy_net.shared_network.load_state_dict(model_state_dict)
        policy_net.eval()

        # Create game and MCTS
        game = AbaloneGame(board_size=board_size)
        mcts = MCTS(game, policy_net.shared_network, args)

        # Create NegaMax agents for both player positions
        negamax_p1 = NegaMaxAgent(player=1, board_size=board_size, search_depth=negamax_depth)
        negamax_p2 = NegaMaxAgent(player=2, board_size=board_size, search_depth=negamax_depth)

        max_moves = args.get('maxMoves', 500)

    except Exception as e:
        print(f"NegaMax eval worker {worker_id}: Failed during setup: {e}")
        traceback.print_exc()
        result_queue.put({
            'worker_id': worker_id,
            'results': [],
            'error': str(e)
        })
        return

    # Play assigned games
    results = []
    for game_idx, alphazero_player in game_indices:
        try:
            # Select the appropriate NegaMax agent based on which player AlphaZero is
            negamax_agent = negamax_p2 if alphazero_player == 1 else negamax_p1

            # Play one game
            winner = _play_single_negamax_game(
                mcts, negamax_agent, game, alphazero_player, max_moves
            )

            # Translate winner to result
            if alphazero_player == 1:
                if winner == 1:
                    result = 'alphazero_win'
                elif winner == -1:
                    result = 'negamax_win'
                else:
                    result = 'draw'
            else:  # alphazero_player == 2
                if winner == -1:
                    result = 'alphazero_win'
                elif winner == 1:
                    result = 'negamax_win'
                else:
                    result = 'draw'

            results.append({
                'game_idx': game_idx,
                'alphazero_player': alphazero_player,
                'result': result
            })

        except Exception as e:
            print(f"NegaMax eval worker {worker_id}: Error in game {game_idx}: {e}")
            traceback.print_exc()
            results.append({
                'game_idx': game_idx,
                'alphazero_player': alphazero_player,
                'result': 'error',
                'error': str(e)
            })

    result_queue.put({
        'worker_id': worker_id,
        'results': results,
        'error': None
    })


def _play_single_negamax_game(alphazero_mcts, negamax_agent, game, alphazero_player, max_moves):
    """
    Play one game between AlphaZero and NegaMax.

    Args:
        alphazero_mcts: MCTS instance for AlphaZero
        negamax_agent: NegaMaxAgent instance
        game: AbaloneGame instance
        alphazero_player: Which player AlphaZero is (1 or 2)
        max_moves: Maximum moves before declaring draw

    Returns:
        int: Game result (1 if player 1 wins, -1 if player 2 wins, 0 for draw)
    """
    # Get initial board with random starting player
    board, current_player = game.getInitBoardAndPlayer()

    move_count = 0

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


def parallel_negamax_eval(model_state_dict, args, num_games=20, negamax_depth=3, num_workers=4):
    """
    Evaluate AlphaZero against NegaMax in parallel.

    Args:
        model_state_dict: Network state dict (CPU)
        args: MCTS and training arguments
        num_games: Number of games to play (default: 20)
        negamax_depth: Search depth for NegaMax (default: 3)
        num_workers: Number of parallel workers

    Returns:
        dict: Results with keys 'alphazero_wins', 'negamax_wins', 'draws'
    """
    import time

    # Ensure we're using spawn method for CUDA compatibility
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    board_size = args.get('board_size', 9)
    print(f"\n{'='*60}")
    print(f"Parallel NegaMax Evaluation ({num_workers} workers)")
    print(f"  Games: {num_games}, NegaMax depth: {negamax_depth}, Board size: {board_size}")
    print(f"{'='*60}")

    start_time = time.time()

    # Prepare game assignments: alternate AlphaZero playing as P1 and P2
    game_assignments = [(i, 1 if i % 2 == 0 else 2) for i in range(num_games)]

    # Distribute games among workers
    games_per_worker = num_games // num_workers
    extra_games = num_games % num_workers

    worker_assignments = []
    game_idx = 0
    for worker_id in range(num_workers):
        worker_games = games_per_worker + (1 if worker_id < extra_games else 0)
        if worker_games > 0:
            worker_assignments.append(game_assignments[game_idx:game_idx + worker_games])
            game_idx += worker_games

    # Create result queue and launch workers
    result_queue = mp.Queue()
    processes = []

    for worker_id, worker_games in enumerate(worker_assignments):
        p = mp.Process(
            target=negamax_eval_worker,
            args=(worker_id, model_state_dict, args, worker_games, negamax_depth, result_queue)
        )
        p.start()
        processes.append(p)

    # Collect results
    results = {'alphazero_wins': 0, 'negamax_wins': 0, 'draws': 0, 'errors': 0}
    workers_done = 0
    total_workers = len(processes)

    # Calculate timeout based on expected game length
    # With high MCTS sims and max moves, games can take a long time
    mcts_sims = args.get('numMCTSSims', 100)
    max_moves = args.get('maxMoves', 200)
    # Estimate: ~0.5s per MCTS sim * max_moves * games_per_worker
    games_per_worker_max = (num_games + num_workers - 1) // num_workers
    estimated_time_per_game = (mcts_sims * 0.01 + 1) * max_moves  # rough estimate
    timeout_per_worker = max(1800, int(estimated_time_per_game * games_per_worker_max * 2))  # at least 30 min
    print(f"  Worker timeout: {timeout_per_worker}s ({timeout_per_worker/60:.1f} min)")

    while workers_done < total_workers:
        try:
            worker_result = result_queue.get(timeout=timeout_per_worker)
            workers_done += 1

            if worker_result.get('error'):
                print(f"  Worker {worker_result['worker_id']}: Error - {worker_result['error']}")
                continue

            for game_result in worker_result['results']:
                if game_result['result'] == 'alphazero_win':
                    results['alphazero_wins'] += 1
                elif game_result['result'] == 'negamax_win':
                    results['negamax_wins'] += 1
                elif game_result['result'] == 'draw':
                    results['draws'] += 1
                else:
                    results['errors'] += 1

            print(f"  Worker {worker_result['worker_id']} done: {len(worker_result['results'])} games")

        except queue.Empty:
            print(f"  Timeout waiting for workers ({workers_done}/{total_workers} done)")
            print(f"  Remaining workers may have crashed or are still running")
            break
        except Exception as e:
            print(f"  Error collecting results: {type(e).__name__}: {e}")
            break

    # Wait for all processes to finish
    for p in processes:
        p.join(timeout=10)
        if p.is_alive():
            p.terminate()

    elapsed = time.time() - start_time

    # Print results
    print(f"\n{'='*60}")
    print(f"Parallel NegaMax Evaluation Complete")
    print(f"{'='*60}")
    print(f"  AlphaZero: {results['alphazero_wins']} wins")
    print(f"  NegaMax:   {results['negamax_wins']} wins")
    print(f"  Draws:     {results['draws']}")
    if results['errors'] > 0:
        print(f"  Errors:    {results['errors']}")

    total_decisive = results['alphazero_wins'] + results['negamax_wins']
    if total_decisive > 0:
        win_rate = results['alphazero_wins'] / total_decisive
        print(f"  AlphaZero win rate: {win_rate:.1%}")

    print(f"  Total time: {elapsed:.1f}s ({elapsed/num_games:.2f}s per game)")
    print(f"{'='*60}\n")

    return results
