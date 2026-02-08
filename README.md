# Abalone-RL

A reinforcement learning agent for the board game [Abalone](https://en.wikipedia.org/wiki/Abalone_(board_game)), using the **AlphaZero** algorithm with a **Graph Neural Network (GNN)** backbone. The GNN architecture is based on the paper *"Train on Small, Play the Large: Scaling Up Board Games with AlphaZero and GNN"* (Ben-Assayag & El-Yaniv, 2021), enabling training across multiple board sizes with a single model.

## The Game

Abalone is a two-player strategy game played on a hexagonal board. Players take turns pushing marbles in 6 directions. The goal is to push 6 of the opponent's 14 marbles off the board. Moves can involve 1, 2, or 3 marbles moving inline (sumito pushes) or laterally.

The standard board has 61 positions, and the action space uses a **geometric encoding**: `position × direction × move_type` = 61 × 6 × 7 = **2,562 possible actions** on the full-size board.

## Approach

### AlphaZero Framework

The agent follows the [AlphaZero](https://arxiv.org/abs/1712.01815) paradigm:

1. **Self-play** generates training data using MCTS guided by the neural network
2. The network is trained on `(state, policy, value)` tuples from self-play
3. The improved network feeds back into MCTS for stronger self-play
4. The model always plays from Black's perspective — on White's turns the board is rotated 180° and colors are swapped, then the chosen action is rotated back

Key components:
- **MCTS with PUCT** — balances exploration/exploitation using neural network priors
- **Dirichlet noise** at the root for exploration during self-play
- **Temperature-based** action selection (exploratory early, greedy later)
- **Random symmetry transforms** (D6 group — 12 symmetries) applied during MCTS leaf evaluation for implicit data augmentation

### GNN Architecture (ScalableAlphaZero)

The neural network is a **Graph Isomorphism Network with Edge features (GINEConv)** from PyTorch Geometric:

- The board is represented as a graph: 61 nodes (board cells) + 1 global node, with edges encoding the 6 hexagonal directions
- **Node features** (6-dim): empty, black marble, white marble, distance to center, distance to edge, is_global flag
- **Edge features** (6-dim): one-hot direction encoding
- **3 GINEConv layers** with residual connections and layer normalization, hidden dim 512 (or 256 for the trained models)
- All intermediate representations are concatenated, then passed through 2 FC layers
- **Dual head**: factorized policy head (node selection × per-node action) + mean-pooled value head bounded to [-1, 1]

The factorized policy head (`P(action) = P(node) × P(action|node)`) makes the architecture **size-agnostic** — the same model can play on size-5 (19 positions), size-7 (37), or size-9 (61) boards.

### Multi-Size Curriculum Training

Training uses a **proportional curriculum** across board sizes 5, 7, and 9 simultaneously. Smaller boards provide faster learning signal (shorter games, simpler positions) while full-size board games teach the agent real game strategy. This approach, inspired by Ben-Assayag & El-Yaniv (2021), keeps the model aggressive across all sizes.

### Performance Optimizations

- **Numba JIT** compilation for move execution, validation, and legal move generation
- **Parallel self-play** with `torch.multiprocessing` and shared model weights
- Board operations use a flat index coordinate system (0–60) with no coordinate conversions
- Pre-computed symmetry action transformation tables for fast vectorized lookup

## Best Model & Evaluation

The best checkpoint is **`reference_models/abalone-training-48-2_checkpoint_230_stripped.pth.tar`** (iteration 230, 256 hidden dim, 5 GIN layers).

### Training History

Trained on Google Cloud `c4d-highcpu-48` (48 vCPUs, CPU-only), with proportional multi-size curriculum (5/7/9), 500 MCTS simulations per move, 350 max moves per game.

### Evaluation vs NegaMax (depth 3, Alpha-Beta pruning)

The baseline opponent is a NegaMax agent with alpha-beta pruning and heuristic weights from *"Play it!: An investigation into strategy game Abalone"* (Maastricht University, 2020): material=100, center proximity=0.878, cohesion=0.143.

| Checkpoint | MCTS sims | Games | Wins | Draws | Losses | Score |
|------------|-----------|-------|------|-------|--------|-------|
| @60        | 500       | 20    | 10   | 4     | 6      | +3.6  |
| @90        | 500       | 20    | 6    | 10    | 4      | +1.0  |
| @110       | 500       | 20    | 7    | 9     | 4      | +2.1  |
| @120       | 500       | 20    | 6    | 11    | 3      | +1.9  |
| @150       | 500       | 20    | 6    | 11    | 3      | +1.9  |
| **@230**   | **500**   | **20**| **11**| **8** | **1**  | **+9.2** |
| @230       | 250       | 50    | 15   | 16    | 19     | -5.6  |

Performance degrades after iteration 260 (likely overfitting). The high draw rate at 250 simulations suggests the agent benefits significantly from deeper search.

## Project Structure

```
src/
├── environment/          # Abalone game engine
│   ├── board.py              # Optimized board with Numba JIT
│   ├── abalone_env.py        # Gymnasium environment wrapper
│   ├── geometric_actions.py  # Geometric action encoding (position × direction × type)
│   ├── symmetry_geometric.py # D6 symmetry group (12 transforms)
│   └── data_augmentation.py  # Symmetry-based data augmentation
├── models/               # Neural network architectures
│   ├── scalable_alphazero_gnn.py  # Main GINEConv architecture
│   └── graph_builder.py           # Board state → PyG graph conversion
├── mcts/                 # Monte Carlo Tree Search
│   ├── mcts.py               # PUCT algorithm with Dirichlet noise
│   └── abalone_game.py       # Game interface for MCTS
├── training/             # Training pipeline
│   ├── train_alphazero.py    # Training entry point
│   ├── alphazero_trainer.py  # Self-play + training loop
│   ├── parallel_self_play.py # Multi-process self-play
│   └── curriculum_scheduler.py # Multi-size board curriculum
├── agents/               # Baseline opponents
│   ├── negamax_agent.py      # NegaMax with alpha-beta pruning
│   ├── heuristic_agent.py    # Heuristic-based agent
│   └── paper_heuristic_agent.py
└── utils/
web/                      # Web play interface
├── frontend/             # HTML/JS game UI
└── backend/              # FastAPI inference server
tests/                    # Test suite
reference_models/         # Trained model checkpoints
```

## Getting Started

### Installation

```bash
python -m venv abalone-rl
source abalone-rl/bin/activate
pip install -r requirements.txt
```

For the GUI interface, install tkinter:
```bash
# Ubuntu/Debian
sudo apt-get install python3-tk
# macOS
brew install python-tk@3.13
```

### Training

```bash
source abalone-rl/bin/activate

# Train on full-size board (size 9)
python src/training/train_alphazero.py --board_size 9 --num_sims 500 --hidden_dim 256 --num_layers 5

# Multi-size curriculum training
python src/training/train_alphazero.py --board_sizes 5 7 9 --curriculum proportional

# Resume from checkpoint
python src/training/train_alphazero.py --load_checkpoint checkpoints_alphazero/checkpoint_100.pth.tar

# With wandb logging
python src/training/train_alphazero.py --wandb
```

### Evaluation vs NegaMax

```bash
source abalone-rl/bin/activate
python compare_negamax_alphazero.py 9 reference_models/abalone-training-48-2_checkpoint_230_stripped.pth.tar 20 500 3
# Args: board_size checkpoint num_games mcts_sims negamax_depth
```

### Play Against the Agent

```bash
source abalone-rl/bin/activate
python play_trained_model.py
```

## References

- Silver, D. et al. (2017). *Mastering the Game of Go without Human Knowledge*. [arXiv:1712.01815](https://arxiv.org/abs/1712.01815)
- Ben-Assayag, S. & El-Yaniv, R. (2021). *Train on Small, Play the Large: Scaling Up Board Games with AlphaZero and GNN*. [arXiv:2107.08387](https://arxiv.org/abs/2107.08387)
- Maastricht University (2020). *Play it!: An investigation into strategy game Abalone*
