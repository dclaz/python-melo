"""Command line interface.

Installed as ``melo`` and runnable as ``python -m melo``.

    melo info
    melo rate --data rps --model melo --k 1 --top 10
    melo predict --data rps --model melo --k 1 --pair PAPER ROCK
    melo tune --data afl --model melo --evaluation-train 2015-01-01 2018-01-01

``--data`` accepts a bundled dataset name (``rps``, ``rpssl``, ``rpsfw``,
``afl``) or a CSV path with time/player_1/player_2/outcome columns.
Add ``--format json`` for machine-readable output.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .datasets import load_afl, load_rps, load_rpsfw, load_rpssl
from .models import EloModel, MELOModel
from .tuning import optimize_hyperparameters

__all__ = ["main", "build_parser"]

_BUNDLED = {
    "rps": load_rps,
    "rpssl": load_rpssl,
    "rpsfw": load_rpsfw,
    "afl": load_afl,
}


def read_data(name: str) -> Any:
    if name in _BUNDLED:
        if name == "afl":
            return load_afl(as_frame=False)
        return _BUNDLED[name](as_frame=True)
    path = Path(name)
    if not path.is_file():
        raise SystemExit(f"no such file: {path} (bundled data: {', '.join(_BUNDLED)})")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"{path} contains no rows")
    columns = list(rows[0])
    time_col = next(
        (c for c in columns if c.lower() in {"time_index", "time", "match_index", "date"}),
        columns[0],
    )
    p1_col = next(
        (c for c in columns if c.lower() in {"player_1", "home_team", "throw_1", "agent_1"}),
        columns[1],
    )
    p2_col = next(
        (c for c in columns if c.lower() in {"player_2", "away_team", "throw_2", "agent_2"}),
        columns[2],
    )
    y_col = next((c for c in columns if c.lower() in {"outcome", "result", "score"}), columns[3])
    return {
        "time_index": [row[time_col] for row in rows],
        "player_1": [row[p1_col] for row in rows],
        "player_2": [row[p2_col] for row in rows],
        "outcome": [float(row[y_col]) for row in rows],
    }


def _build_model(args: argparse.Namespace) -> Any:
    data = read_data(args.data)
    model: Any
    if args.model == "elo":
        model = EloModel(
            initial_rating=args.initial_rating,
            eta=args.eta if args.eta is not None else 16.0,
            player1_advantage=args.player1_advantage,
            save_history=args.history,
        )
        model.fit(data=data, save_history=args.history)
    else:
        model = MELOModel(
            k=args.k,
            initial_rating=args.initial_rating,
            eta_1=args.eta if args.eta is not None else 16.0,
            eta_2=args.c_eta,
            player1_advantage=args.player1_advantage,
            seed=args.seed,
            save_history=args.history,
        )
        model.fit(data=data, save_history=args.history, seed=args.seed)
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="melo", description="Multidimensional Elo ratings")
    sub = parser.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="show version and bundled datasets")
    info.add_argument("--format", choices=("text", "json"), default="text")

    for name in ("rate", "predict"):
        p = sub.add_parser(name, help=f"{name} matches with an Elo or mELO model")
        p.add_argument("--data", default="rps", help="bundled dataset name or CSV path")
        p.add_argument("--model", choices=("elo", "melo"), default="melo")
        p.add_argument("--k", type=int, default=1)
        p.add_argument("--initial-rating", type=float, default=0.0)
        p.add_argument("--eta", type=float, default=None, help="rating learning rate (eta / eta_1)")
        p.add_argument("--c-eta", type=float, default=1.0, help="C-matrix learning rate (eta_2)")
        p.add_argument("--player1-advantage", type=float, default=0.0)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--history", action="store_true")
        p.add_argument("--top", type=int, default=10)
        p.add_argument("--pair", nargs=2, metavar=("PLAYER_1", "PLAYER_2"))
        p.add_argument("--format", choices=("text", "json"), default="text")

    tune = sub.add_parser("tune", help="optimise mELO hyperparameters")
    tune.add_argument("--data", default="rpsfw")
    tune.add_argument("--k", type=int, default=2)
    tune.add_argument("--seed", type=int, default=1337)
    tune.add_argument("--metric", default="log_loss")
    tune.add_argument("--format", choices=("text", "json"), default="text")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        payload: dict[str, Any] = {"version": __version__, "datasets": sorted(_BUNDLED)}
        if args.format == "json":
            print(json.dumps(payload))
        else:
            print(f"melo {__version__}")
            print("bundled datasets:", ", ".join(sorted(_BUNDLED)))
        return 0

    if args.command in ("rate", "predict"):
        model = _build_model(args)
        if args.command == "predict" and args.pair:
            p1, p2 = args.pair
            probs = model.predict_proba([p1], [p2], min_games=0)
            payload = {"player_1": p1, "player_2": p2, "probability": float(probs[0])}
            if args.format == "json":
                print(json.dumps(payload))
            else:
                print(f"P({p1} beats {p2}) = {payload['probability']:.4f}")
            return 0
        board = model.leaderboard(top=args.top)
        if args.format == "json":
            print(
                json.dumps(
                    [
                        {
                            "player": r.name,
                            "rating": r.rating,
                            "matches": r.matches,
                            "rank": r.rank,
                        }
                        for r in board
                    ]
                )
            )
        else:
            print(model.to_frame().to_string(index=False))
        return 0

    if args.command == "tune":
        data = read_data(args.data)
        result = optimize_hyperparameters(
            data,
            model="melo",
            initial=[16.0, 0.2, 0.0],
            base_params={"k": args.k},
            seed=args.seed,
            metric=args.metric,
        )
        if args.format == "json":
            print(json.dumps({"params": result.params, "score": result.score}))
        else:
            print(result)
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
