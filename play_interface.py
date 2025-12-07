from src.environment.board import AbaloneBoard
import tkinter as tk
from tkinter import ttk, messagebox
import sys
import math
from src.environment.abalone_env import AbaloneEnv
from src.agents.heuristic_agent import HeuristicAgent
from src.agents.negamax_agent import NegaMaxAgent
from types import SimpleNamespace
import numpy as np
import os
from pathlib import Path
import torch

class AbaloneGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Abalone Game")

        # Configuration state (not initialized until "Start Game")
        self.board_size = None
        self.opponent_type = None
        self.agent = None
        self.env = None
        self.game_started = False
        self.selected_marbles = []

        # Create main frame
        self.main_frame = ttk.Frame(root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Configure grid weights to allow expansion
        root.grid_rowconfigure(0, weight=1)
        root.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(1, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)

        # Create UI components
        self.create_config_panel()
        self.create_canvas()
        self.create_direction_buttons()
        self.create_control_buttons()
        self.create_status_label()

        # Disable game controls until game is started
        self.set_game_controls_state('disabled')

    def create_config_panel(self):
        """Create configuration panel for game setup"""
        config_frame = ttk.LabelFrame(self.main_frame, text="Game Configuration", padding="10")
        config_frame.grid(row=0, column=0, columnspan=2, pady=(0, 10), sticky=(tk.W, tk.E))

        # Board Size
        ttk.Label(config_frame, text="Board Size:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.board_size_var = tk.StringVar(value="7×7")
        board_size_combo = ttk.Combobox(config_frame, textvariable=self.board_size_var,
                                        values=["5×5", "7×7", "9×9"], state="readonly", width=10)
        board_size_combo.grid(row=0, column=1, padx=5)

        # Opponent Type
        ttk.Label(config_frame, text="Opponent:").grid(row=0, column=2, sticky=tk.W, padx=5)
        self.opponent_var = tk.StringVar(value="Heuristic")
        opponent_combo = ttk.Combobox(config_frame, textvariable=self.opponent_var,
                                     values=["Heuristic", "NegaMax", "AlphaZero"],
                                     state="readonly", width=12)
        opponent_combo.grid(row=0, column=3, padx=5)
        opponent_combo.bind("<<ComboboxSelected>>", self.on_opponent_changed)

        # Model Selection (for AlphaZero)
        ttk.Label(config_frame, text="Model:").grid(row=1, column=0, sticky=tk.W, padx=5)
        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(config_frame, textvariable=self.model_var,
                                       values=self.get_available_models(),
                                       state="readonly", width=40)
        self.model_combo.grid(row=1, column=1, columnspan=3, padx=5, pady=5, sticky=(tk.W, tk.E))

        # NegaMax Depth (for NegaMax)
        ttk.Label(config_frame, text="Search Depth:").grid(row=2, column=0, sticky=tk.W, padx=5)
        self.depth_var = tk.StringVar(value="2")
        self.depth_combo = ttk.Combobox(config_frame, textvariable=self.depth_var,
                                       values=["1", "2", "3", "4"],
                                       state="readonly", width=10)
        self.depth_combo.grid(row=2, column=1, padx=5)

        # MCTS Simulations (for AlphaZero)
        ttk.Label(config_frame, text="MCTS Sims:").grid(row=2, column=2, sticky=tk.W, padx=5)
        self.mcts_sims_var = tk.StringVar(value="100")
        self.mcts_sims_combo = ttk.Combobox(config_frame, textvariable=self.mcts_sims_var,
                                           values=["50", "100", "250"],
                                           state="readonly", width=10)
        self.mcts_sims_combo.grid(row=2, column=3, padx=5)

        # Start Game Button
        self.start_button = ttk.Button(config_frame, text="Start Game", command=self.start_game)
        self.start_button.grid(row=3, column=0, columnspan=4, pady=10)

        # Initialize visibility
        self.on_opponent_changed()

    def get_available_models(self):
        """Get list of available model checkpoints"""
        checkpoint_dir = Path("checkpoints_alphazero")
        if not checkpoint_dir.exists():
            return []

        # Filter out empty or very small files (likely corrupted)
        models = []
        for f in checkpoint_dir.glob("*.pth.tar"):
            # Only include files > 1MB (valid checkpoints are typically much larger)
            if f.stat().st_size > 1_000_000:
                models.append(f.name)

        return sorted(models)

    def on_opponent_changed(self, event=None):
        """Update UI based on selected opponent type"""
        opponent = self.opponent_var.get()

        if opponent == "AlphaZero":
            # Show model and MCTS sims
            self.model_combo.configure(state="readonly")
            self.mcts_sims_combo.configure(state="readonly")
            self.depth_combo.configure(state="disabled")
        elif opponent == "NegaMax":
            # Show depth selector
            self.model_combo.configure(state="disabled")
            self.mcts_sims_combo.configure(state="disabled")
            self.depth_combo.configure(state="readonly")
        else:  # Heuristic
            # Hide all extra options
            self.model_combo.configure(state="disabled")
            self.mcts_sims_combo.configure(state="disabled")
            self.depth_combo.configure(state="disabled")

    def start_game(self):
        """Initialize game with selected configuration"""
        try:
            # Parse board size
            board_size_str = self.board_size_var.get()
            self.board_size = int(board_size_str.split('×')[0])

            # Create environment
            print(f"Initializing {self.board_size}×{self.board_size} board...")
            config = SimpleNamespace()
            config.environment = SimpleNamespace()
            config.environment.board_size = self.board_size
            self.env = AbaloneEnv(config)

            # Create agent based on opponent type
            self.opponent_type = self.opponent_var.get()
            print(f"Loading {self.opponent_type} agent...")

            if self.opponent_type == "Heuristic":
                self.agent = HeuristicAgent()
                self.agent.player = 2  # White

            elif self.opponent_type == "NegaMax":
                depth = int(self.depth_var.get())
                self.agent = NegaMaxAgent(player=2, board_size=self.board_size, search_depth=depth)
                print(f"NegaMax agent loaded with depth={depth}")

            elif self.opponent_type == "AlphaZero":
                model_file = self.model_var.get()
                if not model_file:
                    messagebox.showerror("Error", "Please select a model checkpoint!")
                    return

                num_sims = int(self.mcts_sims_var.get())
                self.agent = self.load_alphazero_agent(model_file, self.board_size, num_sims, self.env)

                if self.agent is None:
                    return  # Error already shown

                print(f"AlphaZero agent loaded with {num_sims} MCTS simulations on {self.board_size}×{self.board_size} board")

            # Reset game state
            self.selected_marbles = []
            state, _ = self.env.reset()
            self.game_started = True

            # Enable game controls
            self.set_game_controls_state('normal')

            # Update status
            starting_player = "Black" if self.env.current_player == 1 else "White"
            if self.env.current_player == 1:
                self.status_var.set(f"Game started! {starting_player} starts. Your turn (Black)")
            else:
                self.status_var.set(f"Game started! {starting_player} starts. Agent's turn...")
                self.root.after(1000, self.make_agent_move)

            # Draw board and update score
            self.draw_board()
            self.update_score_display()

            print("Game ready!")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to start game:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def load_alphazero_agent(self, model_file, board_size, num_sims, env):
        """Load AlphaZero agent from checkpoint"""
        try:
            from src.models.scalable_alphazero_gnn import create_scalable_alphazero_networks
            from src.mcts.mcts import MCTS
            from src.mcts.abalone_game import AbaloneGame

            checkpoint_path = Path("checkpoints_alphazero") / model_file

            if not checkpoint_path.exists():
                messagebox.showerror("Error", f"Checkpoint not found: {checkpoint_path}")
                return None

            # Check file size
            file_size = checkpoint_path.stat().st_size
            if file_size < 1_000_000:  # Less than 1MB
                messagebox.showerror("Error",
                    f"Checkpoint file is too small ({file_size} bytes) - likely corrupted.\n"
                    f"Please select a different checkpoint.")
                return None

            print(f"Loading checkpoint from {checkpoint_path} ({file_size / 1_000_000:.1f} MB)...")

            try:
                checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            except Exception as load_error:
                messagebox.showerror("Error",
                    f"Failed to load checkpoint (file may be corrupted):\n{str(load_error)}\n\n"
                    f"Try a different checkpoint file.")
                return None

            # Try to infer architecture from checkpoint
            state_dict = checkpoint.get('shared_network_state_dict', {})

            # GNN models are board-size agnostic!
            # Use the selected board size from UI
            num_positions = {5: 19, 7: 37, 9: 61}[board_size]
            action_dim = num_positions * 6 * 7

            print(f"Loading model for {board_size}×{board_size} board ({num_positions} positions, {action_dim} actions)...")

            # Infer hidden_dim from first layer
            if 'backbone.input_projection.weight' in state_dict:
                hidden_dim = state_dict['backbone.input_projection.weight'].shape[0]
            else:
                hidden_dim = 256  # Default

            # Infer num_layers from number of gin_layers
            num_layers = sum(1 for key in state_dict.keys() if 'gin_layers' in key and 'mlp.weight' in key)
            if num_layers == 0:
                num_layers = 5  # Default

            print(f"Creating network (hidden_dim={hidden_dim}, num_layers={num_layers})...")
            policy_net, _ = create_scalable_alphazero_networks(
                state_dim=(9, num_positions),
                action_dim=action_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=0.0,  # No dropout for inference
                edge_feature_dim=6,
                device='cpu'
            )

            # Load weights
            policy_net.shared_network.load_state_dict(checkpoint['shared_network_state_dict'])
            policy_net.eval()

            print("Creating MCTS agent...")
            game = AbaloneGame(board_size=board_size)

            # Create MCTS args
            args = {
                'numMCTSSims': num_sims,
                'cpuct': 1.0,
                'dirichlet_epsilon': 0.0,  # No exploration noise during play
                'dirichlet_alpha': 0.3,
                'maxDepth': 500,
                'board_size': board_size,
            }

            mcts = MCTS(game, policy_net.shared_network, args)

            # Create a wrapper that matches the agent interface
            class MCTSAgent:
                def __init__(self, mcts, game, env):
                    self.mcts = mcts
                    self.game = game
                    self.env = env  # Need env to get current player
                    self.player = 2

                def select_action(self, board_state):
                    """Select action using MCTS"""
                    # IMPORTANT: Use current player from environment, not self.player!
                    # self.player is just for compatibility with other agents
                    current_player = self.env.current_player

                    # Get canonical form (always from current player perspective)
                    canonical_board = self.game.getCanonicalForm(board_state, current_player)

                    # Get action probabilities (temp=0 for deterministic play)
                    pi = self.mcts.getActionProb(canonical_board, temp=0)

                    # Select best action
                    action = np.argmax(pi)
                    return action

            agent = MCTSAgent(mcts, game, env)
            print("AlphaZero agent ready!")
            return agent

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load AlphaZero model:\n{str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def set_game_controls_state(self, state):
        """Enable or disable game controls"""
        # This will be used to enable/disable direction buttons and canvas clicks
        self.controls_enabled = (state == 'normal')

    def create_canvas(self):
        """Create board canvas"""
        self.canvas = tk.Canvas(self.main_frame, width=600, height=600, bg='lightgray')
        self.canvas.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.canvas.bind("<Configure>", self.on_canvas_resize)

    def create_direction_buttons(self):
        """Create compass-like direction buttons"""
        self.directions_frame = ttk.Frame(self.main_frame)
        self.directions_frame.grid(row=2, column=0, columnspan=2)

        # Direction mapping - must match hex_directions in board.py
        self.directions = {
            'up-right': (1, '↗'),
            'right': (0, '→'),
            'down-right': (5, '↘'),
            'down-left': (4, '↙'),
            'left': (3, '←'),
            'up-left': (2, '↖')
        }

        # Create compass layout
        compass_layout = [
            [None, 'up-left', 'up-right', None],
            ['left', None, None, 'right'],
            [None, 'down-left', 'down-right', None]
        ]

        for i, row in enumerate(compass_layout):
            for j, direction in enumerate(row):
                if direction:
                    btn = ttk.Button(
                        self.directions_frame,
                        text=self.directions[direction][1],
                        command=lambda d=direction: self.on_direction_click(d)
                    )
                    btn.grid(row=i, column=j, padx=2, pady=2)

    def create_control_buttons(self):
        """Create control buttons"""
        control_frame = ttk.Frame(self.main_frame)
        control_frame.grid(row=3, column=0, columnspan=2, pady=5)

        ttk.Button(control_frame, text="Reset Game", command=self.reset_game).grid(row=0, column=0, padx=5)
        ttk.Button(control_frame, text="Clear Selection", command=self.clear_selection).grid(row=0, column=1, padx=5)
        ttk.Button(control_frame, text="Quit", command=self.quit_game).grid(row=0, column=2, padx=5)

    def create_status_label(self):
        """Create status label and score display"""
        # Score display (marbles remaining until loss)
        self.score_var = tk.StringVar(value="")
        ttk.Label(self.main_frame, textvariable=self.score_var, font=('TkDefaultFont', 11)).grid(
            row=4, column=0, columnspan=2, pady=2)

        # Status label
        self.status_var = tk.StringVar(value="Configure game settings and click 'Start Game'")
        ttk.Label(self.main_frame, textvariable=self.status_var, font=('TkDefaultFont', 10, 'bold')).grid(
            row=5, column=0, columnspan=2, pady=5)

    def update_score_display(self):
        """Update the score display with marble counts and remaining losses"""
        if not self.game_started or self.env is None:
            self.score_var.set("")
            return

        # Get marble counts
        state = self.env.board.get_state(fast_mode=True)
        black_marbles = np.count_nonzero(state[1])
        white_marbles = np.count_nonzero(state[2])

        # Initial marbles by board size
        initial_marbles = {5: 6, 7: 9, 9: 14}[self.board_size]

        # Marbles lost
        black_lost = initial_marbles - black_marbles
        white_lost = initial_marbles - white_marbles

        # Marbles remaining until defeat (need to lose 6 to lose)
        black_remaining = 6 - black_lost
        white_remaining = 6 - white_lost

        self.score_var.set(
            f"Black: {black_marbles} marbles ({black_remaining} to lose)  |  "
            f"White: {white_marbles} marbles ({white_remaining} to lose)"
        )

    def make_agent_move(self):
        """Have the agent make a move"""
        if not self.game_started:
            return

        try:
            # Use agent to select action
            print(f"\n=== Agent Move Debug ===")
            print(f"Current player: {self.env.current_player}")
            print(f"Board size: {self.board_size}")

            action = self.agent.select_action(self.env.board)
            print(f"Selected action: {action}")

            if action is None:
                self.status_var.set("Agent has no valid moves!")
                return

            # Decode action for debugging
            num_positions = {5: 19, 7: 37, 9: 61}[self.board_size]
            if action >= num_positions * 6 * 7:
                print(f"ERROR: Action {action} is out of bounds for board size {self.board_size} (max: {num_positions * 6 * 7 - 1})")
                self.status_var.set(f"Agent selected invalid action {action}!")
                return

            front_marble = action // 42
            remainder = action % 42
            direction = remainder // 7
            move_type = remainder % 7
            print(f"Decoded: front_marble={front_marble}, direction={direction}, move_type={move_type}")

            # Make the move
            next_state, reward, terminated, truncated, info = self.env.step(action, fast_mode=True)
            done = terminated or truncated

            if info.get('invalid_move', False):
                self.status_var.set("Agent made invalid move! Please reset the game.")
                return

            # Update display
            self.draw_board()
            self.update_score_display()

            if done:
                if info.get('winner'):
                    winner = "Black" if info['winner'] == 1 else "White"
                    self.status_var.set(f"Game Over! {winner} wins!")
                else:
                    self.status_var.set("Game Over! It's a draw!")
            else:
                self.status_var.set("Your turn (Black)")

        except Exception as e:
            messagebox.showerror("Error", f"Agent move failed:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def on_direction_click(self, direction):
        """Handle direction selection and make move"""
        if not self.game_started or not self.controls_enabled:
            return

        if not self.selected_marbles:
            return

        print("\n=== Move Debug Information ===")
        print(f"Selected marbles: {self.selected_marbles}")
        print(f"Direction clicked: {direction}")

        # Get direction index from mapping
        direction_idx = self.directions[direction][0]

        # Get direction vector
        dir_vectors = {
            0: (1, 0), 1: (1, 1), 2: (0, 1),
            3: (-1, 0), 4: (-1, -1), 5: (0, -1)
        }
        move_dx, move_dy = dir_vectors[direction_idx]

        # Determine move type (inline vs broadside)
        if len(self.selected_marbles) == 1:
            move_type = 0  # Single marble
        else:
            # Check if marbles form a line
            coords = self.selected_marbles.copy()
            vectors = set()

            for i, pos1 in enumerate(coords):
                for pos2 in coords[i+1:]:
                    dx = pos2[0] - pos1[0]
                    dy = pos2[1] - pos1[1]
                    if dx != 0 or dy != 0:
                        gcd = math.gcd(abs(dx), abs(dy)) if dy != 0 else abs(dx)
                        normalized = (dx//gcd, dy//gcd)
                        vectors.add(normalized)

            if len(vectors) == 1:
                line_dx, line_dy = vectors.pop()

                # Check if inline
                is_inline = False
                if line_dx == 0:
                    is_inline = (move_dx == 0)
                elif line_dy == 0:
                    is_inline = (move_dy == 0)
                else:
                    is_inline = (line_dx == move_dx and line_dy == move_dy) or \
                               (line_dx == -move_dx and line_dy == -move_dy)

                if is_inline:
                    move_type = 0  # Inline
                    if move_dx == 0:
                        coords.sort(key=lambda p: p[1], reverse=(move_dy > 0))
                    elif move_dy == 0:
                        coords.sort(key=lambda p: p[0], reverse=(move_dx > 0))
                    else:
                        coords.sort(key=lambda p: (p[0]*move_dx + p[1]*move_dy), reverse=True)
                else:
                    # Lateral move
                    hex_directions = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
                    right_perp_idx = (direction_idx + 2) % 6
                    left_perp_idx = (direction_idx + 4) % 6
                    right_perp_vec = hex_directions[right_perp_idx]
                    left_perp_vec = hex_directions[left_perp_idx]

                    is_right_lateral = (line_dx, line_dy) == right_perp_vec or \
                                      (line_dx, line_dy) == (-right_perp_vec[0], -right_perp_vec[1])
                    is_left_lateral = (line_dx, line_dy) == left_perp_vec or \
                                     (line_dx, line_dy) == (-left_perp_vec[0], -left_perp_vec[1])

                    if is_right_lateral:
                        move_type = 1  # LATERAL_RIGHT
                    elif is_left_lateral:
                        move_type = 2  # LATERAL_LEFT
                    else:
                        move_type = 1
            else:
                # Not in line
                if abs(move_dx) == 1 and move_dy == 0:
                    coords.sort(key=lambda p: p[0])
                    move_type = 1 if coords[0][1] < coords[1][1] else 2
                else:
                    coords.sort(key=lambda p: p[1])
                    dx = coords[1][0] - coords[0][0]
                    move_type = 1 if dx > 0 else 2

            self.selected_marbles = coords

        # Find front marble
        if move_type == 0:
            start_marble = max(self.selected_marbles, key=lambda p: p[0]*move_dx + p[1]*move_dy)
        else:
            hex_directions = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
            if move_type == 1:
                perp_dir_idx = (direction_idx + 2) % 6
            else:
                perp_dir_idx = (direction_idx + 4) % 6
            perp_vec = hex_directions[perp_dir_idx]
            start_marble = min(self.selected_marbles, key=lambda p: p[0]*perp_vec[0] + p[1]*perp_vec[1])

        # Create action using geometric encoding
        num_marbles = len(self.selected_marbles)

        if num_marbles == 1:
            geo_move_type = 0
        elif num_marbles == 2:
            if move_type == 0:
                geo_move_type = 1
            elif move_type == 1:
                geo_move_type = 2
            else:
                geo_move_type = 3
        else:  # 3 marbles
            if move_type == 0:
                geo_move_type = 4
            elif move_type == 1:
                geo_move_type = 5
            else:
                geo_move_type = 6

        radius = {5: 2, 7: 3, 9: 4}[self.board_size]
        front_marble_idx = AbaloneBoard.hex_to_idx(start_marble, radius=radius)
        action = self.env.encode_action(front_marble_idx, direction_idx, geo_move_type)

        print(f"Action: {action}")

        # Make the move
        next_state, reward, terminated, truncated, info = self.env.step(action)

        if info.get('invalid_move', False):
            self.status_var.set("Invalid move! Try another direction or marble selection.")
            return

        # Clear selection
        self.selected_marbles = []

        # Update display
        self.draw_board()
        self.update_score_display()

        if terminated or truncated:
            if info.get('winner'):
                winner = "Black" if info['winner'] == 1 else "White"
                self.status_var.set(f"Game Over! {winner} wins!")
            else:
                self.status_var.set("Game Over! It's a draw!")
        else:
            # Make agent's move after delay
            self.status_var.set("Your move executed successfully!")
            self.root.update()
            self.root.after(1000, self.make_agent_move)

    def are_adjacent(self, pos1, pos2):
        """Check if two positions are adjacent"""
        x1, y1 = pos1
        x2, y2 = pos2
        dx = x2 - x1
        dy = y2 - y1

        if abs(dx) <= 1 and abs(dy) <= 1:
            return (dx == 0 and abs(dy) == 1) or \
                   (dy == 0 and abs(dx) == 1) or \
                   (dx == dy and abs(dx) == 1)
        return False

    def reset_game(self):
        """Reset the game state"""
        if not self.game_started:
            return

        self.env.reset()
        self.selected_marbles = []

        starting_player = "Black" if self.env.current_player == 1 else "White"
        if self.env.current_player == 1:
            self.status_var.set(f"{starting_player} starts. Your turn (Black)")
        else:
            self.status_var.set(f"{starting_player} starts. Agent's turn...")
            self.root.after(1000, self.make_agent_move)

        self.draw_board()
        self.update_score_display()

    def clear_selection(self):
        """Clear currently selected marbles"""
        self.selected_marbles = []
        if self.game_started:
            self.draw_board()

    def draw_board(self):
        """Draw the Abalone board with current state"""
        if not self.game_started:
            return

        self.canvas.delete("all")

        # Calculate cell size and offsets
        cell_size = 35
        marble_size = cell_size * 1.25
        offset_x = self.canvas.winfo_width() / 2
        offset_y = self.canvas.winfo_height() / 2

        # Convert axial coordinates to pixel coordinates
        def axial_to_pixel(x, y):
            y = -y  # Flip vertically
            pixel_x = offset_x + cell_size * (x + y/2) * 1.732
            pixel_y = offset_y + cell_size * y * 1.5
            return pixel_x, pixel_y

        # Determine range based on board size
        radius = {5: 2, 7: 3, 9: 4}[self.board_size]
        coord_range = range(-radius, radius + 1)

        # Draw each valid position
        for x in coord_range:
            for y in coord_range:
                if AbaloneBoard._is_valid_hex_position((x, y), radius=radius):
                    cx, cy = axial_to_pixel(x, y)

                    # Draw hexagonal cell
                    points = self.get_hexagon_points(cx, cy, cell_size)
                    hexagon = self.canvas.create_polygon(
                        points,
                        fill='#e8e8e8' if (x, y) in self.selected_marbles else '#f0f0f0',
                        outline='#808080',
                        width=1,
                        tags=f"click_{x}_{y}"
                    )

                    # Draw marble if present
                    idx = AbaloneBoard.hex_to_idx((x, y), radius=radius)
                    piece = self.env.board._board[idx]
                    if piece > 0:
                        marble = self.canvas.create_oval(
                            cx - marble_size/2, cy - marble_size/2,
                            cx + marble_size/2, cy + marble_size/2,
                            fill="black" if piece == 1 else "white",
                            outline="red" if (x, y) in self.selected_marbles else ("gray" if piece == 2 else "dark gray"),
                            width=2,
                            tags=f"click_{x}_{y}"
                        )
                        self.canvas.tag_bind(marble, "<Button-1>",
                                           lambda e, x=x, y=y: self.handle_hexagon_click(e, x, y))

                    # Make hexagon clickable
                    self.canvas.tag_bind(hexagon, "<Button-1>",
                                       lambda e, x=x, y=y: self.handle_hexagon_click(e, x, y))

    def get_hexagon_points(self, cx, cy, size):
        """Calculate hexagon corner points"""
        points = []
        for i in range(6):
            angle_deg = 60 * i + 30
            angle_rad = angle_deg * math.pi / 180
            x = cx + size * math.cos(angle_rad)
            y = cy + size * math.sin(angle_rad)
            points.extend([x, y])
        return points

    def handle_hexagon_click(self, event, x, y):
        """Handle click on a specific hexagon"""
        if not self.game_started or not self.controls_enabled:
            return

        print(f"\nHexagon clicked at ({x}, {y})")
        coord = (x, y)

        radius = {5: 2, 7: 3, 9: 4}[self.board_size]
        idx = AbaloneBoard.hex_to_idx(coord, radius=radius)
        print(f"Current player: {self.env.current_player}")
        print(f"Marble at position: {self.env.board._board[idx]}")

        if self.env.board._board[idx] == self.env.current_player:
            if coord in self.selected_marbles:
                self.selected_marbles.remove(coord)
                print(f"Deselected marble at {coord}")
            elif len(self.selected_marbles) < 3:
                # First marble
                if not self.selected_marbles:
                    self.selected_marbles.append(coord)
                    print(f"Selected first marble at {coord}")
                # Second marble - must be adjacent
                elif len(self.selected_marbles) == 1:
                    if self.are_adjacent(coord, self.selected_marbles[0]):
                        self.selected_marbles.append(coord)
                        print(f"Selected second marble at {coord}")
                # Third marble - must form line
                elif len(self.selected_marbles) == 2:
                    x1, y1 = self.selected_marbles[0]
                    x2, y2 = self.selected_marbles[1]
                    dx = x2 - x1
                    dy = y2 - y1

                    if x == x2 + dx and y == y2 + dy:
                        self.selected_marbles.append(coord)
                        print(f"Selected third marble at end: {coord}")
                    elif x == x1 - dx and y == y1 - dy:
                        self.selected_marbles.insert(0, coord)
                        print(f"Selected third marble at start: {coord}")
                    else:
                        print(f"Invalid third marble - must form a line")
                        return

                print(f"Current selection: {self.selected_marbles}")

        self.draw_board()

    def on_canvas_resize(self, event):
        """Handle canvas resize events"""
        if hasattr(self, '_resize_timer'):
            self.root.after_cancel(self._resize_timer)
        self._resize_timer = self.root.after(100, self.draw_board)

    def quit_game(self):
        """Terminate the program"""
        print("Quitting game...")
        self.root.quit()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    game = AbaloneGUI(root)
    root.mainloop()
