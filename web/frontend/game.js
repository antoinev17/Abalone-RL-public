// Abalone Web Game - Frontend Logic

// Configuration
const API_URL = window.location.hostname === 'localhost'
    ? 'http://localhost:8080'
    : ''; // Use same origin in production

const BOARD_SIZE = 9;
const RADIUS = 4; // For 9x9 board

// Game state
let gameState = {
    board: [],
    currentPlayer: 1,
    selectedMarbles: [],
    gameOver: false,
    blackCount: 14,
    whiteCount: 14,
};

// Canvas setup
const canvas = document.getElementById('board');
const ctx = canvas.getContext('2d');

// UI elements
const statusEl = document.getElementById('status');
const thinkingEl = document.getElementById('thinking');
const blackCountEl = document.getElementById('black-count');
const whiteCountEl = document.getElementById('white-count');
const newGameBtn = document.getElementById('new-game');
const clearSelectionBtn = document.getElementById('clear-selection');
const directionButtons = document.querySelectorAll('.dir-btn');

// Initialize
async function init() {
    try {
        // Check API health
        const health = await fetch(`${API_URL}/api/health`).then(r => r.json());
        console.log('API Health:', health);

        // Start new game
        await newGame();

        // Setup event listeners
        canvas.addEventListener('click', handleCanvasClick);
        newGameBtn.addEventListener('click', newGame);
        clearSelectionBtn.addEventListener('click', clearSelection);

        directionButtons.forEach(btn => {
            btn.addEventListener('click', () => {
                const direction = parseInt(btn.dataset.dir);
                makeMove(direction);
            });
        });

    } catch (error) {
        console.error('Initialization failed:', error);
        setStatus('Failed to connect to game server. Please refresh.', 'game-over');
    }
}

// Start a new game
async function newGame() {
    try {
        const response = await fetch(`${API_URL}/api/init`);
        const data = await response.json();

        gameState.board = data.board_state;
        gameState.currentPlayer = data.current_player;
        gameState.selectedMarbles = [];
        gameState.gameOver = false;

        updateCounts();
        drawBoard();
        setStatus('Your turn! Select your marbles (black).', 'your-turn');

    } catch (error) {
        console.error('Failed to start game:', error);
        setStatus('Failed to start game. Please try again.', 'game-over');
    }
}

// Clear marble selection
function clearSelection() {
    gameState.selectedMarbles = [];
    drawBoard();
}

// Handle canvas click
function handleCanvasClick(event) {
    if (gameState.gameOver || gameState.currentPlayer !== 1) {
        return;
    }

    const rect = canvas.getBoundingClientRect();
    const clickX = event.clientX - rect.left;
    const clickY = event.clientY - rect.top;

    // Find which hex was clicked
    const hex = pixelToHex(clickX, clickY);
    if (!hex) return;

    const idx = hexToIdx(hex);
    if (idx === -1) return;

    const piece = gameState.board[idx];

    // Only select player's own marbles
    if (piece === 1) {
        toggleMarbleSelection(hex);
    }
}

// Toggle marble selection
function toggleMarbleSelection(hex) {
    const hexStr = `${hex.x},${hex.y}`;
    const index = gameState.selectedMarbles.findIndex(h => `${h.x},${h.y}` === hexStr);

    if (index !== -1) {
        // Deselect
        gameState.selectedMarbles.splice(index, 1);
    } else if (gameState.selectedMarbles.length < 3) {
        // Select (max 3 marbles)
        gameState.selectedMarbles.push(hex);
    }

    drawBoard();
}

// Make a move in the given direction
async function makeMove(direction) {
    if (gameState.gameOver || gameState.currentPlayer !== 1) {
        return;
    }

    if (gameState.selectedMarbles.length === 0) {
        setStatus('Please select at least one marble first.', 'your-turn');
        return;
    }

    try {
        // Calculate action from selected marbles and direction
        const action = calculateAction(gameState.selectedMarbles, direction);

        if (action === -1) {
            setStatus('Invalid move! Try a different direction.', 'your-turn');
            return;
        }

        // Apply move
        const response = await fetch(`${API_URL}/api/apply`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                board_state: gameState.board,
                action: action,
                current_player: gameState.currentPlayer,
            }),
        });

        const data = await response.json();

        gameState.board = data.board_state;
        gameState.currentPlayer = data.next_player;
        gameState.selectedMarbles = [];

        updateCounts();
        drawBoard();

        if (data.game_over) {
            const winner = data.winner === 1 ? 'You (Black)' : 'AI (White)';
            setStatus(`Game Over! ${winner} wins!`, 'game-over');
            gameState.gameOver = true;
            return;
        }

        // AI's turn
        setStatus("AI is thinking...", 'ai-turn');
        showThinking(true);

        setTimeout(() => makeAIMove(), 500);

    } catch (error) {
        console.error('Move failed:', error);
        setStatus('Move failed. Please try again.', 'your-turn');
    }
}

// AI makes a move
async function makeAIMove() {
    try {
        const response = await fetch(`${API_URL}/api/move`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                board_state: gameState.board,
                current_player: gameState.currentPlayer,
                temperature: 0.0,
            }),
        });

        const moveData = await response.json();

        // Apply AI's move
        const applyResponse = await fetch(`${API_URL}/api/apply`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                board_state: gameState.board,
                action: moveData.action,
                current_player: gameState.currentPlayer,
            }),
        });

        const data = await applyResponse.json();

        gameState.board = data.board_state;
        gameState.currentPlayer = data.next_player;

        showThinking(false);
        updateCounts();
        drawBoard();

        if (data.game_over) {
            const winner = data.winner === 1 ? 'You (Black)' : 'AI (White)';
            setStatus(`Game Over! ${winner} wins!`, 'game-over');
            gameState.gameOver = true;
        } else {
            setStatus('Your turn! Select your marbles.', 'your-turn');
        }

    } catch (error) {
        console.error('AI move failed:', error);
        showThinking(false);
        setStatus('AI move failed. Please refresh.', 'game-over');
    }
}

// Calculate action from selected marbles and direction
function calculateAction(selectedMarbles, direction) {
    if (selectedMarbles.length === 0) return -1;

    // Sort marbles by position in move direction
    const sorted = sortMarblesInDirection(selectedMarbles, direction);
    const frontMarble = sorted[0];

    // Determine move type (0=single, 1-3=two marble, 4-6=three marble)
    let moveType = 0;
    if (selectedMarbles.length === 1) {
        moveType = 0;
    } else if (selectedMarbles.length === 2) {
        // Check if inline or lateral
        const isInline = checkInline(sorted, direction);
        moveType = isInline ? 1 : 2; // Simplified
    } else if (selectedMarbles.length === 3) {
        const isInline = checkInline(sorted, direction);
        moveType = isInline ? 4 : 5; // Simplified
    }

    // Encode action: front_marble * 42 + direction * 7 + move_type
    const idx = hexToIdx(frontMarble);
    const action = idx * 42 + direction * 7 + moveType;

    return action;
}

// Sort marbles in move direction (front first)
function sortMarblesInDirection(marbles, direction) {
    const dirVectors = [
        [1, 0], [1, 1], [0, 1], [-1, 0], [-1, -1], [0, -1]
    ];
    const [dx, dy] = dirVectors[direction];

    return [...marbles].sort((a, b) => {
        const scoreA = a.x * dx + a.y * dy;
        const scoreB = b.x * dx + b.y * dy;
        return scoreB - scoreA; // Descending (front first)
    });
}

// Check if marbles are inline with direction
function checkInline(sortedMarbles, direction) {
    if (sortedMarbles.length < 2) return true;

    const dirVectors = [
        [1, 0], [1, 1], [0, 1], [-1, 0], [-1, -1], [0, -1]
    ];
    const [dx, dy] = dirVectors[direction];

    // Check if all marbles are aligned in direction
    for (let i = 1; i < sortedMarbles.length; i++) {
        const diff_x = sortedMarbles[i].x - sortedMarbles[i-1].x;
        const diff_y = sortedMarbles[i].y - sortedMarbles[i-1].y;

        if (Math.abs(diff_x) + Math.abs(diff_y) !== 1) return false;
    }

    return true;
}

// Update marble counts
function updateCounts() {
    let blackCount = 0;
    let whiteCount = 0;

    for (const piece of gameState.board) {
        if (piece === 1) blackCount++;
        if (piece === 2) whiteCount++;
    }

    gameState.blackCount = blackCount;
    gameState.whiteCount = whiteCount;

    blackCountEl.textContent = blackCount;
    whiteCountEl.textContent = whiteCount;
}

// Draw the board
function drawBoard() {
    const width = canvas.width;
    const height = canvas.height;

    ctx.clearRect(0, 0, width, height);

    const cellSize = 35;
    const marbleSize = cellSize * 1.25;
    const offsetX = width / 2;
    const offsetY = height / 2;

    // Draw all valid positions
    for (let x = -RADIUS; x <= RADIUS; x++) {
        for (let y = -RADIUS; y <= RADIUS; y++) {
            if (!isValidHex(x, y)) continue;

            const [px, py] = hexToPixel(x, y, cellSize, offsetX, offsetY);
            const idx = hexToIdx({x, y});
            const piece = gameState.board[idx];

            // Check if selected
            const isSelected = gameState.selectedMarbles.some(h => h.x === x && h.y === y);

            // Draw hexagon
            drawHexagon(px, py, cellSize, isSelected);

            // Draw marble
            if (piece > 0) {
                drawMarble(px, py, marbleSize, piece, isSelected);
            }
        }
    }
}

// Draw hexagon
function drawHexagon(cx, cy, size, selected) {
    ctx.beginPath();
    for (let i = 0; i < 6; i++) {
        const angle = (Math.PI / 3) * i + Math.PI / 6;
        const x = cx + size * Math.cos(angle);
        const y = cy + size * Math.sin(angle);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.closePath();

    ctx.fillStyle = selected ? '#d0d0d0' : '#f5f5f5';
    ctx.fill();
    ctx.strokeStyle = '#999';
    ctx.lineWidth = 1;
    ctx.stroke();
}

// Draw marble
function drawMarble(cx, cy, size, player, selected) {
    // Shadow
    ctx.beginPath();
    ctx.arc(cx + 2, cy + 2, size / 2, 0, 2 * Math.PI);
    ctx.fillStyle = 'rgba(0, 0, 0, 0.2)';
    ctx.fill();

    // Marble
    ctx.beginPath();
    ctx.arc(cx, cy, size / 2, 0, 2 * Math.PI);

    if (player === 1) {
        // Black marble with gradient
        const gradient = ctx.createRadialGradient(cx - 10, cy - 10, 5, cx, cy, size / 2);
        gradient.addColorStop(0, '#555');
        gradient.addColorStop(1, '#111');
        ctx.fillStyle = gradient;
    } else {
        // White marble with gradient
        const gradient = ctx.createRadialGradient(cx - 10, cy - 10, 5, cx, cy, size / 2);
        gradient.addColorStop(0, '#fff');
        gradient.addColorStop(1, '#ccc');
        ctx.fillStyle = gradient;
    }

    ctx.fill();
    ctx.strokeStyle = selected ? '#f44336' : (player === 1 ? '#333' : '#999');
    ctx.lineWidth = selected ? 3 : 2;
    ctx.stroke();
}

// Coordinate conversion functions
function hexToPixel(x, y, cellSize, offsetX, offsetY) {
    const flippedY = -y; // Flip Y for display
    const px = offsetX + cellSize * (x + flippedY / 2) * 1.732;
    const py = offsetY + cellSize * flippedY * 1.5;
    return [px, py];
}

function pixelToHex(px, py) {
    const width = canvas.width;
    const height = canvas.height;
    const cellSize = 35;
    const offsetX = width / 2;
    const offsetY = height / 2;

    // Approximate hex from pixel (reverse of hexToPixel)
    const relY = (py - offsetY) / (cellSize * 1.5);
    const y = -Math.round(relY);

    const relX = (px - offsetX) / (cellSize * 1.732) - y / 2;
    const x = Math.round(relX);

    // Verify it's a valid hex
    if (isValidHex(x, y)) {
        return {x, y};
    }
    return null;
}

function isValidHex(x, y) {
    return Math.abs(x) <= RADIUS && Math.abs(y) <= RADIUS && Math.abs(x + y) <= RADIUS;
}

function hexToIdx(hex) {
    // Convert axial coords to flat index (matches backend)
    const positions = [];
    for (let x = -RADIUS; x <= RADIUS; x++) {
        for (let y = -RADIUS; y <= RADIUS; y++) {
            if (isValidHex(x, y)) {
                positions.push({x, y});
            }
        }
    }

    const idx = positions.findIndex(p => p.x === hex.x && p.y === hex.y);
    return idx;
}

// UI helpers
function setStatus(message, className) {
    statusEl.textContent = message;
    statusEl.className = `status ${className}`;
}

function showThinking(show) {
    thinkingEl.classList.toggle('hidden', !show);
}

// Start the game
init();
