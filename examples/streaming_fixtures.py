"""Stream AFL 2025 results one at a time and predict the next fixture."""

from __future__ import annotations

import numpy as np

from melo import MELOModel
from melo.datasets import load_afl

df = load_afl(as_frame=True)
df.insert(0, "match_index", np.arange(1, len(df) + 1))
history = df[df["season"] <= 2024]
upcoming = df[df["season"] == 2025].reset_index(drop=True)

model = MELOModel(k=1, eta_1=44.0, eta_2=0.143, player1_advantage=49.4, seed=0)
model.fit(
    history["home_team"],
    history["away_team"],
    history["outcome"],
    history["match_index"],
)
print(f"warm-up matches: {len(history)}, streaming 2025 matches: {len(upcoming)}")
for i, row in upcoming.iterrows():
    home, away, outcome = row["home_team"], row["away_team"], row["outcome"]
    if outcome == 0.5:
        model.rate_result(home, away, draw=True, at=row["match_index"])
    elif outcome == 1.0:
        model.rate_result(home, away, at=row["match_index"])
    else:
        model.rate_result(away, home, at=row["match_index"])
    if (i + 1) % 75 == 0:
        top = model.leaderboard(top=3)
        print(f"after {(i + 1)} matches:", [(r.name, round(r.rating, 1)) for r in top])

print("\nFinal 2025 leaderboard:")
print(model.to_frame().round(1).to_string(index=False))
fixture = ("Geelong", "Collingwood")
prob = model.predict_proba([fixture[0]], [fixture[1]], player1_advantage=model.player1_advantage)[0]
print(f"\nP({fixture[0]} beats {fixture[1]}) = {prob:.3f}")
