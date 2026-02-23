# Chess Move API Deployment

## What is deployed
- `POST /predict`: ML model prediction (fast)
- `POST /engine-predict`: Stockfish engine suggestion (closest to Lichess)
- `GET /health`: health check

## Files added
- `app.py`
- `Dockerfile`
- `Procfile`
- `render.yaml`
- `requirements_api.txt`
- `.dockerignore`

## Local run (without Docker)
```powershell
pip install -r requirements_chess.txt -r requirements_api.txt
$env:MODEL_PATH="models/chess_move_model_dual.pkl"
$env:STOCKFISH_PATH="D:\ML\tools\stockfish\stockfish\stockfish-windows-x86-64.exe"
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open docs:
- `http://localhost:8000/docs`

## Local run (Docker)
```powershell
docker build -t chess-move-api .
docker run -p 8000:8000 chess-move-api
```

## API examples
```powershell
curl -X GET http://localhost:8000/health
```

```powershell
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"fen":"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "top_k":3}'
```

```powershell
curl -X POST http://localhost:8000/engine-predict -H "Content-Type: application/json" -d '{"fen":"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "top_k":3, "depth":14}'
```

## Deploy to Render
1. Push this repo to GitHub.
2. In Render, create "New Web Service" from the repo.
3. Render detects `render.yaml` + Dockerfile automatically.
4. Deploy.

## Notes
- Current Docker image includes `models/chess_move_model_dual.pkl`.
- If you retrain, replace model file and redeploy.
