"""
FastAPI REST API for Abalone AlphaZero agent.

Endpoints:
- POST /api/move: Get AI move for board state
- POST /api/valid: Get valid moves for position
- POST /api/apply: Apply a move and get new state
- GET /api/init: Get initial board state
- GET /api/health: Health check
"""

import os
import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import get_engine, AbaloneInference

# Initialize FastAPI app
app = FastAPI(
    title="Abalone AlphaZero API",
    description="Play Abalone against an AlphaZero-trained agent",
    version="1.0.0",
)

# Configure CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class MoveRequest(BaseModel):
    """Request for AI move calculation."""
    board_state: List[int] = Field(..., description="Board state as flat array (61 elements)")
    current_player: int = Field(..., ge=1, le=2, description="Current player (1=black, 2=white)")
    temperature: float = Field(default=0.0, ge=0.0, description="MCTS temperature")
    num_sims: int = Field(default=50, ge=1, le=1000, description="Number of MCTS simulations")


class MoveResponse(BaseModel):
    """Response with AI move."""
    action: int
    front_marble: int
    direction: int
    move_type: int
    value: float
    compute_time_ms: float


class ValidMovesRequest(BaseModel):
    """Request for valid moves."""
    board_state: List[int]
    current_player: int = Field(..., ge=1, le=2)


class ValidMovesResponse(BaseModel):
    """Response with valid moves."""
    valid_actions: List[int]
    count: int


class ApplyMoveRequest(BaseModel):
    """Request to apply a move."""
    board_state: List[int]
    action: int
    current_player: int = Field(..., ge=1, le=2)


class ApplyMoveResponse(BaseModel):
    """Response after applying move."""
    board_state: List[int]
    next_player: int
    game_over: bool
    winner: Optional[int]


class InitResponse(BaseModel):
    """Response with initial board."""
    board_state: List[int]
    current_player: int
    board_size: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    board_size: int
    mcts_sims: int


# Global engine reference (lazy loaded)
_engine: Optional[AbaloneInference] = None


def get_inference_engine() -> AbaloneInference:
    """Get or create the inference engine."""
    global _engine
    if _engine is None:
        _engine = get_engine()
    return _engine


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    print("Starting up - loading model...")
    try:
        get_inference_engine()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Warning: Failed to load model on startup: {e}")
        print("Model will be loaded on first request.")


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Check API health and model status."""
    try:
        engine = get_inference_engine()
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            board_size=engine.board_size,
            mcts_sims=engine.mcts_sims,
        )
    except Exception as e:
        return HealthResponse(
            status=f"degraded: {str(e)}",
            model_loaded=False,
            board_size=9,
            mcts_sims=50,
        )


@app.get("/api/init", response_model=InitResponse)
async def get_initial_board():
    """Get initial board state."""
    try:
        engine = get_inference_engine()
        result = engine.get_initial_board()
        return InitResponse(
            board_state=result['board_state'],
            current_player=result['current_player'],
            board_size=engine.board_size,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/move", response_model=MoveResponse)
async def get_ai_move(request: MoveRequest):
    """Get AI's move for the given board state."""
    try:
        engine = get_inference_engine()

        # Validate board state size
        expected_size = {5: 19, 7: 37, 9: 61}[engine.board_size]
        if len(request.board_state) != expected_size:
            raise HTTPException(
                status_code=400,
                detail=f"Board state must have {expected_size} elements for size {engine.board_size}"
            )

        # Get AI move
        start_time = time.time()
        result = engine.get_ai_move(
            board_state=request.board_state,
            current_player=request.current_player,
            temperature=request.temperature,
            num_sims=request.num_sims,
        )
        compute_time = (time.time() - start_time) * 1000

        return MoveResponse(
            action=result['action'],
            front_marble=result['front_marble'],
            direction=result['direction'],
            move_type=result['move_type'],
            value=result['value'],
            compute_time_ms=compute_time,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/valid", response_model=ValidMovesResponse)
async def get_valid_moves(request: ValidMovesRequest):
    """Get valid moves for the current player."""
    try:
        engine = get_inference_engine()
        result = engine.get_valid_moves(
            board_state=request.board_state,
            current_player=request.current_player,
        )
        return ValidMovesResponse(
            valid_actions=result['valid_actions'],
            count=result['count'],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/apply", response_model=ApplyMoveResponse)
async def apply_move(request: ApplyMoveRequest):
    """Apply a move and get the new board state."""
    try:
        engine = get_inference_engine()
        result = engine.apply_move(
            board_state=request.board_state,
            action=request.action,
            current_player=request.current_player,
        )
        return ApplyMoveResponse(
            board_state=result['board_state'],
            next_player=result['next_player'],
            game_over=result['game_over'],
            winner=result['winner'],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
