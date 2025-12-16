// Abalone Web Game - Frontend Logic

// Configuration
const API_URL = window.location.hostname === 'localhost'
    ? 'http://localhost:8080'
    : 'https://abalone-api-486355821704.us-central1.run.app';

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
    aiMoveHighlight: [],  // Positions to highlight after AI move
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
const difficultySelect = document.getElementById('difficulty');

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
        // Touch support for mobile/tablet
        canvas.addEventListener('touchstart', handleCanvasTouch, { passive: false });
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
        gameState.aiMoveHighlight = [];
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
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const clickX = (event.clientX - rect.left) * scaleX;
    const clickY = (event.clientY - rect.top) * scaleY;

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

// Handle touch events for mobile/tablet
function handleCanvasTouch(event) {
    event.preventDefault();  // Prevent scrolling and double-tap zoom

    if (gameState.gameOver || gameState.currentPlayer !== 1) {
        return;
    }

    const touch = event.touches[0];
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const touchX = (touch.clientX - rect.left) * scaleX;
    const touchY = (touch.clientY - rect.top) * scaleY;

    // Find which hex was touched
    const hex = pixelToHex(touchX, touchY);
    if (!hex) return;

    const idx = hexToIdx(hex);
    if (idx === -1) return;

    const piece = gameState.board[idx];

    // Only select player's own marbles
    if (piece === 1) {
        toggleMarbleSelection(hex);
    }
}

// Check if two positions are adjacent in hex coordinates
function areAdjacent(pos1, pos2) {
    const dx = pos2.x - pos1.x;
    const dy = pos2.y - pos1.y;

    if (Math.abs(dx) <= 1 && Math.abs(dy) <= 1) {
        return (dx === 0 && Math.abs(dy) === 1) ||
               (dy === 0 && Math.abs(dx) === 1) ||
               (dx === dy && Math.abs(dx) === 1);
    }
    return false;
}

// Toggle marble selection with validation
function toggleMarbleSelection(hex) {
    // Clear AI highlight when player starts selecting
    gameState.aiMoveHighlight = [];

    const hexStr = `${hex.x},${hex.y}`;
    const index = gameState.selectedMarbles.findIndex(h => `${h.x},${h.y}` === hexStr);

    if (index !== -1) {
        // Deselect - remove this marble
        gameState.selectedMarbles.splice(index, 1);
    } else if (gameState.selectedMarbles.length < 3) {
        const numSelected = gameState.selectedMarbles.length;

        if (numSelected === 0) {
            // First marble - always allowed
            gameState.selectedMarbles.push(hex);
        } else if (numSelected === 1) {
            // Second marble - must be adjacent to first
            if (areAdjacent(hex, gameState.selectedMarbles[0])) {
                gameState.selectedMarbles.push(hex);
            } else {
                setStatus('Second marble must be adjacent to the first!', 'your-turn');
            }
        } else if (numSelected === 2) {
            // Third marble - must extend the line
            const m1 = gameState.selectedMarbles[0];
            const m2 = gameState.selectedMarbles[1];
            const dx = m2.x - m1.x;
            const dy = m2.y - m1.y;

            // Check if hex extends the line at either end
            if (hex.x === m2.x + dx && hex.y === m2.y + dy) {
                // Extends at the end
                gameState.selectedMarbles.push(hex);
            } else if (hex.x === m1.x - dx && hex.y === m1.y - dy) {
                // Extends at the start - insert at beginning
                gameState.selectedMarbles.unshift(hex);
            } else {
                setStatus('Third marble must extend the line!', 'your-turn');
            }
        }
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

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            console.error('Server error:', errorData);
            setStatus('Invalid move! Try a different selection or direction.', 'your-turn');
            return;
        }

        const data = await response.json();

        // Check if the move was invalid (server-side validation)
        if (data.error || data.invalid_move) {
            console.log('Server rejected move:', data);
            setStatus('Invalid move! Try a different selection or direction.', 'your-turn');
            return;
        }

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
        const numSims = parseInt(difficultySelect.value) || 250;
        console.log('AI move with num_sims:', numSims);

        const response = await fetch(`${API_URL}/api/move`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                board_state: gameState.board,
                current_player: gameState.currentPlayer,
                temperature: 0.0,
                num_sims: numSims,
            }),
        });

        if (!response.ok) {
            throw new Error(`AI move request failed: ${response.status}`);
        }

        const moveData = await response.json();
        console.log('AI selected action:', moveData.action);

        // Decode and store AI move for highlighting
        const aiMovePositions = decodeActionToPositions(moveData.action, gameState.board);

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

        if (!applyResponse.ok) {
            throw new Error(`Apply AI move failed: ${applyResponse.status}`);
        }

        const data = await applyResponse.json();

        if (data.error || data.invalid_move) {
            throw new Error('AI made an invalid move');
        }

        gameState.board = data.board_state;
        gameState.currentPlayer = data.next_player;

        // Calculate destination positions for highlighting (moved marbles in new positions)
        gameState.aiMoveHighlight = calculateAIMoveDestinations(aiMovePositions, moveData.action);

        showThinking(false);
        updateCounts();
        drawBoard();

        // Clear highlight after 2 seconds
        setTimeout(() => {
            gameState.aiMoveHighlight = [];
            drawBoard();
        }, 2000);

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
        setStatus('AI move failed. Click New Game to restart.', 'game-over');
    }
}

// Direction vectors matching hex_directions in board.py
const HEX_DIRECTIONS = [
    [1, 0],    // 0: right
    [1, 1],    // 1: top-right
    [0, 1],    // 2: top-left
    [-1, 0],   // 3: left
    [-1, -1],  // 4: bottom-left
    [0, -1]    // 5: bottom-right
];

// Decode action to get the marble positions involved
function decodeActionToPositions(action, boardState) {
    const frontIdx = Math.floor(action / 42);
    const remainder = action % 42;
    const direction = Math.floor(remainder / 7);
    const moveType = remainder % 7;

    // Get front marble position
    const frontPos = idxToHex(frontIdx);
    if (!frontPos) return [];

    const positions = [frontPos];

    // Get additional marbles based on move type
    const [dx, dy] = HEX_DIRECTIONS[direction];

    if (moveType >= 1 && moveType <= 3) {
        // 2 marble move - add marble behind front
        positions.push({x: frontPos.x - dx, y: frontPos.y - dy});
    } else if (moveType >= 4 && moveType <= 6) {
        // 3 marble move - add 2 marbles behind front
        positions.push({x: frontPos.x - dx, y: frontPos.y - dy});
        positions.push({x: frontPos.x - 2*dx, y: frontPos.y - 2*dy});
    }

    return positions;
}

// Calculate where marbles moved TO (destination positions)
function calculateAIMoveDestinations(originalPositions, action) {
    const remainder = action % 42;
    const direction = Math.floor(remainder / 7);
    const [dx, dy] = HEX_DIRECTIONS[direction];

    // Move each position by the direction vector
    return originalPositions.map(pos => ({
        x: pos.x + dx,
        y: pos.y + dy
    })).filter(pos => isValidHex(pos.x, pos.y));
}

// Convert flat index back to hex coordinates
function idxToHex(idx) {
    const positions = [];
    for (let y = RADIUS; y >= -RADIUS; y--) {
        for (let x = -RADIUS; x <= RADIUS; x++) {
            if (isValidHex(x, y)) {
                positions.push({x, y});
            }
        }
    }
    if (idx >= 0 && idx < positions.length) {
        return positions[idx];
    }
    return null;
}

// Calculate action from selected marbles and direction
function calculateAction(selectedMarbles, direction) {
    if (selectedMarbles.length === 0) return -1;

    const numMarbles = selectedMarbles.length;
    const [moveDx, moveDy] = HEX_DIRECTIONS[direction];

    // Copy marbles for sorting
    let coords = selectedMarbles.map(m => ({x: m.x, y: m.y}));

    // For single marble, move_type is always 0
    if (numMarbles === 1) {
        const idx = hexToIdx(coords[0]);
        return idx * 42 + direction * 7 + 0;
    }

    // Calculate line vector for 2-3 marbles
    const lineVec = getLineVector(coords);
    if (!lineVec) {
        console.log('Marbles are not in a line');
        return -1;
    }

    const [lineDx, lineDy] = lineVec;

    // Check if move is inline with the marble line
    const isInline = checkIsInline(lineDx, lineDy, moveDx, moveDy);

    let moveType;  // 0=inline, 1=lateral_right, 2=lateral_left
    let startMarble;

    if (isInline) {
        // Inline move - sort marbles so front is first in move direction
        moveType = 0;
        coords.sort((a, b) => {
            const scoreA = a.x * moveDx + a.y * moveDy;
            const scoreB = b.x * moveDx + b.y * moveDy;
            return scoreB - scoreA;  // Descending (front first)
        });
        startMarble = coords[0];
    } else {
        // Lateral move - determine if right or left lateral
        const rightPerpIdx = (direction + 2) % 6;
        const leftPerpIdx = (direction + 4) % 6;
        const rightPerpVec = HEX_DIRECTIONS[rightPerpIdx];
        const leftPerpVec = HEX_DIRECTIONS[leftPerpIdx];

        // Check if line matches right or left perpendicular
        const isRightLateral = vectorsMatch(lineDx, lineDy, rightPerpVec[0], rightPerpVec[1]);
        const isLeftLateral = vectorsMatch(lineDx, lineDy, leftPerpVec[0], leftPerpVec[1]);

        if (isRightLateral) {
            moveType = 1;  // LATERAL_RIGHT
        } else if (isLeftLateral) {
            moveType = 2;  // LATERAL_LEFT
        } else {
            // Not a valid lateral direction
            console.log('Invalid lateral direction');
            return -1;
        }

        // For lateral moves, start marble is based on perpendicular direction
        const perpVec = moveType === 1 ? rightPerpVec : leftPerpVec;
        coords.sort((a, b) => {
            const scoreA = a.x * perpVec[0] + a.y * perpVec[1];
            const scoreB = b.x * perpVec[0] + b.y * perpVec[1];
            return scoreA - scoreB;  // Ascending (start from min)
        });
        startMarble = coords[0];
    }

    // Convert to geometric move type encoding
    let geoMoveType;
    if (numMarbles === 2) {
        geoMoveType = moveType === 0 ? 1 : (moveType === 1 ? 2 : 3);
    } else {  // 3 marbles
        geoMoveType = moveType === 0 ? 4 : (moveType === 1 ? 5 : 6);
    }

    // Encode action
    const idx = hexToIdx(startMarble);
    const action = idx * 42 + direction * 7 + geoMoveType;

    console.log(`Action: marble_idx=${idx}, dir=${direction}, geo_type=${geoMoveType}, action=${action}`);
    return action;
}

// Get normalized line vector from marble coordinates
function getLineVector(coords) {
    if (coords.length < 2) return null;

    // Calculate vector between first two marbles
    const dx = coords[1].x - coords[0].x;
    const dy = coords[1].y - coords[0].y;

    if (dx === 0 && dy === 0) return null;

    // Normalize to unit vector
    const gcd = gcdFunc(Math.abs(dx), Math.abs(dy));
    return [dx / gcd, dy / gcd];
}

function gcdFunc(a, b) {
    if (b === 0) return a || 1;
    return gcdFunc(b, a % b);
}

// Check if move direction is inline with line direction
function checkIsInline(lineDx, lineDy, moveDx, moveDy) {
    if (lineDx === 0) {
        return moveDx === 0;
    } else if (lineDy === 0) {
        return moveDy === 0;
    } else {
        // Same direction or opposite direction
        return (lineDx === moveDx && lineDy === moveDy) ||
               (lineDx === -moveDx && lineDy === -moveDy);
    }
}

// Check if two vectors match (same or opposite direction)
function vectorsMatch(dx1, dy1, dx2, dy2) {
    return (dx1 === dx2 && dy1 === dy2) ||
           (dx1 === -dx2 && dy1 === -dy2);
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

// Draw the board - pointy-top layout rotated 60° for correct orientation
function drawBoard() {
    const width = canvas.width;
    const height = canvas.height;

    ctx.clearRect(0, 0, width, height);

    const cellSize = 35;
    const marbleSize = cellSize * 1.25;
    const offsetX = width / 2;
    const offsetY = height / 2;
    const SQRT3 = Math.sqrt(3);

    // Pointy-top hex conversion
    // Use original y for horizontal stagger (to center the hexagon)
    // Use flipped y for vertical position (to put black at bottom)
    function axialToPixel(x, y) {
        y = -y;  // Flip y for vertical orientation
        const pixelX = offsetX + cellSize * SQRT3 * (x + y / 2);  // Original y for centering
        const pixelY = offsetY + cellSize * (3 / 2) * (y);  // Flipped y for vertical
        return [pixelX, pixelY];
    }

    // Draw all valid positions
    for (let x = -RADIUS; x <= RADIUS; x++) {
        for (let y = -RADIUS; y <= RADIUS; y++) {
            if (!isValidHex(x, y)) continue;

            const [cx, cy] = axialToPixel(x, y);
            const idx = hexToIdx({x, y});
            const piece = gameState.board[idx];

            // Check if selected or AI highlighted
            const isSelected = gameState.selectedMarbles.some(h => h.x === x && h.y === y);
            const isAIHighlight = gameState.aiMoveHighlight.some(h => h.x === x && h.y === y);

            // Draw hexagon
            drawHexagon(cx, cy, cellSize, isSelected, isAIHighlight);

            // Draw marble
            if (piece > 0) {
                drawMarble(cx, cy, marbleSize, piece, isSelected, isAIHighlight);
            }
        }
    }
}

// Draw pointy-top hexagon (vertices at 30°, 90°, 150°, 210°, 270°, 330°)
function drawHexagon(cx, cy, size, selected, aiHighlight = false) {
    ctx.beginPath();
    for (let i = 0; i < 6; i++) {
        const angleDeg = 60 * i + 30;  // Pointy-top: point at bottom
        const angleRad = angleDeg * Math.PI / 180;
        const x = cx + size * Math.cos(angleRad);
        const y = cy + size * Math.sin(angleRad);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.closePath();

    // AI highlight in yellow/gold, selected in light gray
    if (aiHighlight) {
        ctx.fillStyle = '#fff3cd';  // Light yellow
    } else if (selected) {
        ctx.fillStyle = '#e8e8e8';
    } else {
        ctx.fillStyle = '#f0f0f0';
    }
    ctx.fill();
    ctx.strokeStyle = aiHighlight ? '#ffc107' : '#808080';  // Gold border for AI highlight
    ctx.lineWidth = aiHighlight ? 2 : 1;
    ctx.stroke();
}

// Draw marble
function drawMarble(cx, cy, size, player, selected, aiHighlight = false) {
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

    // Highlight color: red for player selection, gold for AI move, default otherwise
    if (selected) {
        ctx.strokeStyle = '#f44336';  // Red for player selection
        ctx.lineWidth = 3;
    } else if (aiHighlight) {
        ctx.strokeStyle = '#ff9800';  // Orange for AI move
        ctx.lineWidth = 4;
    } else {
        ctx.strokeStyle = player === 1 ? '#333' : '#999';
        ctx.lineWidth = 2;
    }
    ctx.stroke();
}

// Pixel to hex conversion - inverse of axialToPixel
function pixelToHex(px, py) {
    const width = canvas.width;
    const height = canvas.height;
    const cellSize = 35;
    const offsetX = width / 2;
    const offsetY = height / 2;
    const SQRT3 = Math.sqrt(3);

    // Reverse the conversion
    // From: pixelY = offsetY + cellSize * 1.5 * (-y)
    const y = -(py - offsetY) / (cellSize * 1.5);
    // From: pixelX = offsetX + cellSize * SQRT3 * (x + (-y)/2)
    const x = (px - offsetX) / (cellSize * SQRT3) + y / 2;

    // Round to nearest hex
    const rx = Math.round(x);
    const ry = Math.round(y);

    // Verify it's a valid hex
    if (isValidHex(rx, ry)) {
        return {x: rx, y: ry};
    }
    return null;
}

function isValidHex(x, y) {
    // Check if hexagonal position is valid for given radius.
    let steps = x * y >= 0 ? Math.max(Math.abs(x), Math.abs(y)) : Math.abs(x) + Math.abs(y)
    return steps <= RADIUS

}

function hexToIdx(hex) {
    // Convert axial coords to flat index - MUST match Python board.py order:
    // for y in range(radius, -radius - 1, -1):  # Top to bottom (y descending)
    //     for x in range(-radius, radius + 1):  # Left to right (x ascending)
    const positions = [];
    for (let y = RADIUS; y >= -RADIUS; y--) {  // y descending: 4, 3, 2, 1, 0, -1, -2, -3, -4
        for (let x = -RADIUS; x <= RADIUS; x++) {  // x ascending: -4 to 4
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
