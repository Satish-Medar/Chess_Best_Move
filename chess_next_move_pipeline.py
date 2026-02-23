import argparse
import csv
import json
import os
import pickle
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import kagglehub
import chess
import chess.engine
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm


DATASET_SLUG = "datasnaek/chess"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def download_dataset(output_dir: Path) -> Path:
    ensure_dir(output_dir)
    dataset_path = Path(kagglehub.dataset_download(DATASET_SLUG))
    print(f"Downloaded dataset to: {dataset_path}")
    return dataset_path


def find_games_csv(dataset_path: Path) -> Path:
    candidates = list(dataset_path.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV file found under {dataset_path}")

    for candidate in candidates:
        if candidate.name.lower() == "games.csv":
            return candidate
    return candidates[0]


def board_to_feature_vector(board: chess.Board) -> List[int]:
    piece_order = [
        chess.PAWN,
        chess.KNIGHT,
        chess.BISHOP,
        chess.ROOK,
        chess.QUEEN,
        chess.KING,
    ]

    features: List[int] = []

    for color in [chess.WHITE, chess.BLACK]:
        for piece_type in piece_order:
            mask = board.pieces(piece_type, color)
            for sq in chess.SQUARES:
                features.append(1 if sq in mask else 0)

    features.append(1 if board.turn == chess.WHITE else 0)

    features.append(1 if board.has_kingside_castling_rights(chess.WHITE) else 0)
    features.append(1 if board.has_queenside_castling_rights(chess.WHITE) else 0)
    features.append(1 if board.has_kingside_castling_rights(chess.BLACK) else 0)
    features.append(1 if board.has_queenside_castling_rights(chess.BLACK) else 0)

    ep_file = [0] * 8
    if board.ep_square is not None:
        ep_file[chess.square_file(board.ep_square)] = 1
    features.extend(ep_file)

    return features


def parse_moves_to_examples(moves_str: str, max_positions_per_game: Optional[int]) -> List[Dict]:
    board = chess.Board()
    tokens = moves_str.split()

    examples = []
    for idx, san in enumerate(tokens):
        if max_positions_per_game is not None and len(examples) >= max_positions_per_game:
            break

        fen = board.fen()
        side_to_move = "white" if board.turn == chess.WHITE else "black"

        try:
            move = board.parse_san(san)
        except ValueError:
            break

        played_move_uci = move.uci()
        examples.append(
            {
                "fen": fen,
                "side_to_move": side_to_move,
                "played_move": played_move_uci,
            }
        )
        board.push(move)

    return examples


def build_positions_file(
    csv_path: Path,
    out_path: Path,
    max_games: Optional[int],
    max_positions_per_game: Optional[int],
) -> None:
    ensure_dir(out_path.parent)
    kept = 0
    total_positions = 0

    with csv_path.open("r", encoding="utf-8", newline="") as f_in, out_path.open("w", encoding="utf-8") as f_out:
        reader = csv.DictReader(f_in)
        if "moves" not in reader.fieldnames:
            raise ValueError("Expected a 'moves' column in games CSV.")

        for row in tqdm(reader, desc="Parsing games"):
            if max_games is not None and kept >= max_games:
                break

            moves = row.get("moves", "")
            if not moves:
                continue

            examples = parse_moves_to_examples(moves, max_positions_per_game)
            if not examples:
                continue

            for ex in examples:
                f_out.write(json.dumps(ex) + "\n")
            kept += 1
            total_positions += len(examples)

    print(f"Wrote {total_positions} positions from {kept} games to {out_path}")


def label_with_stockfish(
    in_path: Path,
    out_path: Path,
    stockfish_path: str,
    depth: int,
    limit_positions: Optional[int],
) -> None:
    ensure_dir(out_path.parent)

    cache: Dict[str, str] = {}
    written = 0

    with chess.engine.SimpleEngine.popen_uci(stockfish_path) as engine, in_path.open(
        "r", encoding="utf-8"
    ) as f_in, out_path.open("w", encoding="utf-8") as f_out:
        for line in tqdm(f_in, desc="Labeling with Stockfish"):
            if limit_positions is not None and written >= limit_positions:
                break

            row = json.loads(line)
            fen = row["fen"]

            if fen not in cache:
                board = chess.Board(fen)
                result = engine.play(board, chess.engine.Limit(depth=depth))
                if result.move is None:
                    continue
                cache[fen] = result.move.uci()

            row["best_move"] = cache[fen]
            f_out.write(json.dumps(row) + "\n")
            written += 1

    print(f"Labeled {written} positions. Output: {out_path}")


def load_labeled_data(path: Path, move_column: str) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if move_column not in row:
                continue
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found with label column '{move_column}' in {path}")
    return rows


def _train_from_rows(
    rows: List[Dict],
    move_column: str,
    min_move_freq: int,
    top_k_metric: int,
    max_iter: int,
    alpha: float,
):
    move_counts = Counter(r[move_column] for r in rows)
    allowed_moves = {m for m, c in move_counts.items() if c >= min_move_freq}
    filtered = [r for r in rows if r[move_column] in allowed_moves]

    if len(filtered) < 200:
        raise ValueError(
            "Too little filtered data to train. Lower --min-move-freq or create more labels."
        )

    X = [board_to_feature_vector(chess.Board(r["fen"])) for r in filtered]
    y = [r[move_column] for r in filtered]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = SGDClassifier(
        loss="log_loss",
        max_iter=max_iter,
        alpha=alpha,
        tol=1e-4,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    topk = None
    try:
        proba = clf.predict_proba(X_test)
        topk = top_k_accuracy_score(y_test, proba, k=top_k_metric, labels=clf.classes_)
    except Exception:
        pass

    return clf, acc, topk, len(filtered), len(allowed_moves)


def train_model(
    labeled_path: Path,
    model_out: Path,
    move_column: str,
    min_move_freq: int,
    top_k_metric: int,
    max_iter: int,
    alpha: float,
    side: str,
) -> None:
    rows = load_labeled_data(labeled_path, move_column)

    if side != "all":
        rows = [r for r in rows if r.get("side_to_move") == side]
        if not rows:
            raise ValueError(f"No rows found for side '{side}'")

    clf, acc, topk, n_rows, n_classes = _train_from_rows(
        rows=rows,
        move_column=move_column,
        min_move_freq=min_move_freq,
        top_k_metric=top_k_metric,
        max_iter=max_iter,
        alpha=alpha,
    )

    ensure_dir(model_out.parent)
    payload = {
        "model": clf,
        "classes": list(clf.classes_),
        "label_column": move_column,
        "side": side,
        "kind": "single",
    }
    with model_out.open("wb") as f:
        pickle.dump(payload, f)

    print(f"Saved model to {model_out}")
    print(f"Side: {side} | rows used: {n_rows} | classes: {n_classes}")
    print(f"Test accuracy (top-1): {acc:.4f}")
    if topk is not None:
        print(f"Test accuracy (top-{top_k_metric}): {topk:.4f}")


def train_dual_model(
    labeled_path: Path,
    model_out: Path,
    move_column: str,
    min_move_freq: int,
    top_k_metric: int,
    max_iter: int,
    alpha: float,
) -> None:
    rows = load_labeled_data(labeled_path, move_column)
    white_rows = [r for r in rows if r.get("side_to_move") == "white"]
    black_rows = [r for r in rows if r.get("side_to_move") == "black"]

    white_model, white_acc, white_topk, white_n, white_classes = _train_from_rows(
        rows=white_rows,
        move_column=move_column,
        min_move_freq=min_move_freq,
        top_k_metric=top_k_metric,
        max_iter=max_iter,
        alpha=alpha,
    )
    black_model, black_acc, black_topk, black_n, black_classes = _train_from_rows(
        rows=black_rows,
        move_column=move_column,
        min_move_freq=min_move_freq,
        top_k_metric=top_k_metric,
        max_iter=max_iter,
        alpha=alpha,
    )

    ensure_dir(model_out.parent)
    payload = {
        "kind": "dual",
        "label_column": move_column,
        "white_model": white_model,
        "black_model": black_model,
    }
    with model_out.open("wb") as f:
        pickle.dump(payload, f)

    print(f"Saved dual model to {model_out}")
    print(f"White rows/classes: {white_n}/{white_classes} | top-1={white_acc:.4f}")
    if white_topk is not None:
        print(f"White top-{top_k_metric}: {white_topk:.4f}")
    print(f"Black rows/classes: {black_n}/{black_classes} | top-1={black_acc:.4f}")
    if black_topk is not None:
        print(f"Black top-{top_k_metric}: {black_topk:.4f}")


def predict_move(model_path: Path, fen: str, top_k: int) -> None:
    with model_path.open("rb") as f:
        payload = pickle.load(f)

    board = chess.Board(fen)
    legal_moves = {m.uci() for m in board.legal_moves}
    side_to_move = "white" if board.turn == chess.WHITE else "black"

    if payload.get("kind") == "dual":
        model: SGDClassifier = payload["white_model"] if side_to_move == "white" else payload["black_model"]
    else:
        model = payload["model"]
        trained_side = payload.get("side", "all")
        if trained_side in {"white", "black"} and trained_side != side_to_move:
            print(
                f"Warning: model trained for side '{trained_side}' but current FEN is '{side_to_move}'."
            )

    x = [board_to_feature_vector(board)]
    proba = model.predict_proba(x)[0]
    classes = list(model.classes_)

    ranked = sorted(zip(classes, proba), key=lambda t: t[1], reverse=True)
    legal_ranked = [r for r in ranked if r[0] in legal_moves]

    if not legal_ranked:
        fallback = random.choice(list(legal_moves))
        print(f"No legal class predicted. Fallback random legal move: {fallback}")
        return

    print("Top legal predictions:")
    for move, p in legal_ranked[:top_k]:
        print(f"{move}  prob={p:.4f}")


def predict_with_engine(stockfish_path: str, fen: str, depth: int, multipv: int) -> None:
    board = chess.Board(fen)
    with chess.engine.SimpleEngine.popen_uci(stockfish_path) as engine:
        info = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=multipv)

    if isinstance(info, dict):
        info = [info]

    print("Engine suggestions:")
    for idx, entry in enumerate(info, start=1):
        pv = entry.get("pv", [])
        if not pv:
            continue
        move = pv[0].uci()
        score = entry.get("score")
        score_text = "n/a"
        if score is not None:
            score_text = str(score.pov(board.turn))
        print(f"{idx}. {move}  score={score_text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chess next-best-move pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_download = sub.add_parser("download", help="Download dataset from KaggleHub")
    p_download.add_argument("--out-dir", default="data/raw")

    p_build = sub.add_parser("build", help="Build position dataset from games CSV")
    p_build.add_argument("--dataset-dir", default="data/raw")
    p_build.add_argument("--out", default="data/positions.jsonl")
    p_build.add_argument("--max-games", type=int, default=5000)
    p_build.add_argument("--max-positions-per-game", type=int, default=40)

    p_label = sub.add_parser("label", help="Label positions with Stockfish")
    p_label.add_argument("--in", dest="in_path", default="data/positions.jsonl")
    p_label.add_argument("--out", default="data/labeled_positions.jsonl")
    p_label.add_argument("--stockfish-path", default=os.getenv("STOCKFISH_PATH", "stockfish"))
    p_label.add_argument("--depth", type=int, default=12)
    p_label.add_argument("--limit-positions", type=int, default=60000)

    p_train = sub.add_parser("train", help="Train classifier")
    p_train.add_argument("--in", dest="in_path", default="data/labeled_positions.jsonl")
    p_train.add_argument("--model-out", default="models/chess_move_model.pkl")
    p_train.add_argument("--move-column", default="best_move", choices=["best_move", "played_move"])
    p_train.add_argument("--min-move-freq", type=int, default=15)
    p_train.add_argument("--top-k-metric", type=int, default=3)
    p_train.add_argument("--max-iter", type=int, default=200)
    p_train.add_argument("--alpha", type=float, default=1e-5)
    p_train.add_argument("--side", default="all", choices=["all", "white", "black"])

    p_train_dual = sub.add_parser("train-dual", help="Train separate models for white and black")
    p_train_dual.add_argument("--in", dest="in_path", default="data/labeled_positions.jsonl")
    p_train_dual.add_argument("--model-out", default="models/chess_move_model_dual.pkl")
    p_train_dual.add_argument("--move-column", default="best_move", choices=["best_move", "played_move"])
    p_train_dual.add_argument("--min-move-freq", type=int, default=15)
    p_train_dual.add_argument("--top-k-metric", type=int, default=3)
    p_train_dual.add_argument("--max-iter", type=int, default=200)
    p_train_dual.add_argument("--alpha", type=float, default=1e-5)

    p_predict = sub.add_parser("predict", help="Predict move for a FEN")
    p_predict.add_argument("--model", default="models/chess_move_model.pkl")
    p_predict.add_argument("--fen", required=True)
    p_predict.add_argument("--top-k", type=int, default=3)

    p_engine_predict = sub.add_parser("engine-predict", help="Predict best moves directly using Stockfish")
    p_engine_predict.add_argument("--fen", required=True)
    p_engine_predict.add_argument("--stockfish-path", default=os.getenv("STOCKFISH_PATH", "stockfish"))
    p_engine_predict.add_argument("--depth", type=int, default=14)
    p_engine_predict.add_argument("--top-k", type=int, default=3)

    args = parser.parse_args()

    if args.cmd == "download":
        out_dir = Path(args.out_dir)
        download_dataset(out_dir)

    elif args.cmd == "build":
        dataset_dir = Path(args.dataset_dir)
        if not dataset_dir.exists() or not list(dataset_dir.rglob("*.csv")):
            downloaded = download_dataset(dataset_dir)
            csv_path = find_games_csv(downloaded)
        else:
            csv_path = find_games_csv(dataset_dir)
        build_positions_file(
            csv_path=csv_path,
            out_path=Path(args.out),
            max_games=args.max_games,
            max_positions_per_game=args.max_positions_per_game,
        )

    elif args.cmd == "label":
        label_with_stockfish(
            in_path=Path(args.in_path),
            out_path=Path(args.out),
            stockfish_path=args.stockfish_path,
            depth=args.depth,
            limit_positions=args.limit_positions,
        )

    elif args.cmd == "train":
        train_model(
            labeled_path=Path(args.in_path),
            model_out=Path(args.model_out),
            move_column=args.move_column,
            min_move_freq=args.min_move_freq,
            top_k_metric=args.top_k_metric,
            max_iter=args.max_iter,
            alpha=args.alpha,
            side=args.side,
        )

    elif args.cmd == "train-dual":
        train_dual_model(
            labeled_path=Path(args.in_path),
            model_out=Path(args.model_out),
            move_column=args.move_column,
            min_move_freq=args.min_move_freq,
            top_k_metric=args.top_k_metric,
            max_iter=args.max_iter,
            alpha=args.alpha,
        )

    elif args.cmd == "predict":
        predict_move(model_path=Path(args.model), fen=args.fen, top_k=args.top_k)

    elif args.cmd == "engine-predict":
        predict_with_engine(
            stockfish_path=args.stockfish_path,
            fen=args.fen,
            depth=args.depth,
            multipv=args.top_k,
        )


if __name__ == "__main__":
    main()
