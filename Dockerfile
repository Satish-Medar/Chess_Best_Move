FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends stockfish && rm -rf /var/lib/apt/lists/*

COPY requirements_chess.txt requirements_chess.txt
COPY requirements_api.txt requirements_api.txt
RUN pip install --no-cache-dir -r requirements_chess.txt -r requirements_api.txt

COPY chess_next_move_pipeline.py chess_next_move_pipeline.py
COPY app.py app.py
COPY models/chess_move_model_dual.pkl models/chess_move_model_dual.pkl

ENV MODEL_PATH=models/chess_move_model_dual.pkl
ENV STOCKFISH_PATH=/usr/games/stockfish
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
