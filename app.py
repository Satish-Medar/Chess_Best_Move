import os
import pickle
from pathlib import Path
from typing import List, Optional

import chess
import chess.engine
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chess_next_move_pipeline import board_to_feature_vector


app = FastAPI(title="Chess Move API", version="1.0.0")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/chess_move_model_dual.pkl"))
DEFAULT_STOCKFISH_PATH = os.getenv("STOCKFISH_PATH", "stockfish")

_payload = None


class PredictRequest(BaseModel):
    fen: str
    top_k: int = Field(default=3, ge=1, le=10)


class MovePrediction(BaseModel):
    move: str
    probability: float


class PredictResponse(BaseModel):
    mode: str
    side_to_move: str
    predictions: List[MovePrediction]


class EnginePredictRequest(BaseModel):
    fen: str
    top_k: int = Field(default=3, ge=1, le=10)
    depth: int = Field(default=14, ge=1, le=40)
    stockfish_path: Optional[str] = None


class EngineMove(BaseModel):
    rank: int
    move: str
    score: Optional[str]


class EnginePredictResponse(BaseModel):
    mode: str
    side_to_move: str
    suggestions: List[EngineMove]


def _load_model_payload():
    global _payload
    if _payload is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
        with MODEL_PATH.open("rb") as f:
            _payload = pickle.load(f)
    return _payload


def _pick_model(payload, side_to_move: str):
    if payload.get("kind") == "dual":
        return payload["white_model"] if side_to_move == "white" else payload["black_model"]
    return payload["model"]


@app.get("/health")
def health():
    try:
        payload = _load_model_payload()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model load failed: {exc}")

    return {
        "status": "ok",
        "model_path": str(MODEL_PATH),
        "model_kind": payload.get("kind", "single"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        board = chess.Board(req.fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}")

    legal_moves = {m.uci() for m in board.legal_moves}
    side_to_move = "white" if board.turn == chess.WHITE else "black"

    try:
        payload = _load_model_payload()
        model = _pick_model(payload, side_to_move)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model unavailable: {exc}")

    x = [board_to_feature_vector(board)]
    proba = model.predict_proba(x)[0]
    classes = list(model.classes_)

    ranked = sorted(zip(classes, proba), key=lambda t: t[1], reverse=True)
    legal_ranked = [(m, p) for m, p in ranked if m in legal_moves]

    if not legal_ranked:
        raise HTTPException(status_code=500, detail="No legal predictions found")

    preds = [MovePrediction(move=m, probability=float(p)) for m, p in legal_ranked[: req.top_k]]

    return PredictResponse(mode="ml", side_to_move=side_to_move, predictions=preds)


@app.post("/engine-predict", response_model=EnginePredictResponse)
def engine_predict(req: EnginePredictRequest):
    try:
        board = chess.Board(req.fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}")

    stockfish_path = req.stockfish_path or DEFAULT_STOCKFISH_PATH
    side_to_move = "white" if board.turn == chess.WHITE else "black"

    try:
        with chess.engine.SimpleEngine.popen_uci(stockfish_path) as engine:
            info = engine.analyse(board, chess.engine.Limit(depth=req.depth), multipv=req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Engine failed: {exc}")

    if isinstance(info, dict):
        info = [info]

    suggestions: List[EngineMove] = []
    for idx, entry in enumerate(info, start=1):
        pv = entry.get("pv", [])
        if not pv:
            continue
        score = entry.get("score")
        score_text = str(score.pov(board.turn)) if score is not None else None
        suggestions.append(EngineMove(rank=idx, move=pv[0].uci(), score=score_text))

    return EnginePredictResponse(mode="engine", side_to_move=side_to_move, suggestions=suggestions)
