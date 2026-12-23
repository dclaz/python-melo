from __future__ import annotations

import json

from melo.cli import main


def test_info(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "melo" in out and "rps" in out
    assert main(["info", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "afl" in payload["datasets"]


def test_rate_and_predict(capsys):
    assert main(["rate", "--data", "rps", "--model", "melo", "--k", "1", "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert "player" in out and "SCISSORS" in out
    assert (
        main(
            [
                "predict",
                "--data",
                "rps",
                "--model",
                "melo",
                "--k",
                "1",
                "--pair",
                "PAPER",
                "ROCK",
                "--format",
                "json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["player_1"] == "PAPER"
    assert 0.5 < payload["probability"] <= 1.0


def test_rate_elo_json(capsys):
    assert main(["rate", "--data", "rps", "--model", "elo", "--top", "2", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 2
    assert {"player", "rating", "matches", "rank"} <= set(payload[0])
