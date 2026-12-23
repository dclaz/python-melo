from __future__ import annotations

import numpy as np
import pytest

from melo.datasets import (
    AFLMatchData,
    data_path,
    load_afl,
    load_rps,
    load_rpsfw,
    load_rpssl,
    load_unordered_rps,
)


@pytest.mark.parametrize(
    "loader,rows,cols,names",
    [
        (
            load_rps,
            120,
            ["time_index", "throw_1", "throw_2", "outcome"],
            ["PAPER", "ROCK", "SCISSORS"],
        ),
        (
            load_unordered_rps,
            120,
            ["time_index", "throw_1", "throw_2", "outcome"],
            ["PAPER", "ROCK", "SCISSORS"],
        ),
        (
            load_rpssl,
            250,
            ["time_index", "throw_1", "throw_2", "outcome"],
            ["LIZARD", "PAPER", "ROCK", "SCISSORS", "SPOCK"],
        ),
        (
            load_rpsfw,
            375,
            ["time_index", "throw_1", "throw_2", "outcome"],
            ["FIRE", "PAPER", "ROCK", "SCISSORS", "WATER"],
        ),
    ],
)
def test_rps_datasets(loader, rows, cols, names):
    df = loader()
    assert list(df.columns) == cols
    assert len(df) == rows
    assert sorted(set(df["throw_1"]) | set(df["throw_2"])) == names
    table = loader(as_frame=False)
    assert table.outcome.size == rows
    assert set(table.player_1) | set(table.player_2) == set(names)


def test_afl_dataset():
    df = load_afl()
    assert len(df) == 3533
    expected = {
        "date",
        "date_time",
        "season",
        "round",
        "home_team",
        "away_team",
        "venue",
        "home_score",
        "away_score",
        "margin",
        "outcome",
        "final",
    }
    assert set(df.columns) == expected
    data = load_afl(as_frame=False)
    assert isinstance(data, AFLMatchData)
    assert len(data) == 3533
    assert len(data.teams) == 18
    assert data.date.dtype == np.dtype("datetime64[D]")
    assert data.date.min() == np.datetime64("2009-06-19")
    assert data.date.max() == np.datetime64("2026-08-02")
    assert data.time_index[0] == 1
    assert data.round_label[0] == "2009 R1"
    assert "AFLMatchData" in repr(data)
    assert np.all(np.isin(data.outcome, [0.0, 0.5, 1.0]))


def test_data_path_errors():
    assert data_path("rps").name == "rps.csv"
    with pytest.raises(KeyError):
        data_path("nope")
