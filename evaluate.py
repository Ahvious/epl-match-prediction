import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss
from mlp_predict import model, scaler, team_log
from monte_carlo import simulate_match

cols = [f"Roll5_{c}" for c in ["GoalsFor", "GoalsAgainst", "Shots", "ShotsOnTarget", "Points"]] + \
       [f"VenueRoll5_{c}" for c in ["GoalsFor", "GoalsAgainst", "Points"]]
home = team_log[team_log["IsHome"] == 1].set_index("MatchID")
away = team_log[team_log["IsHome"] == 0].set_index("MatchID")
ids = home.index.intersection(away.index)
home, away = home.loc[ids], away.loc[ids]
date = pd.to_datetime(home["Date"])

X = np.hstack([home[cols].values, away[cols].values])
valid = ~np.isnan(X).any(axis=1)
hg, ag = home["GoalsFor"].values, away["GoalsFor"].values
result = np.where(hg > ag, "H", np.where(hg == ag, "D", "A"))

test = valid & (date >= "2026-08-01").values
train = valid & (date < "2025-08-01").values

lam = model.predict(scaler.transform(X[test]), verbose=0)
probs = np.array([[r["away_win"], r["draw"], r["home_win"]]
                  for r in (simulate_match(h, a, 10000, seed=i) for i, (h, a) in enumerate(lam))])
classes = np.array(["A", "D", "H"])
y = result[test]
pred = classes[probs.argmax(axis=1)]

freq = np.array([(result[train] == c).mean() for c in classes])  # training frequencies A, D, H
base_pred = np.full(len(y), classes[freq.argmax()])

print(f"Test matches: {len(y)}")
print(f"{'':<10}{'Accuracy':>10}{'F1 macro':>10}{'LogLoss':>10}")
print(f"{'MLP + MC':<10}{accuracy_score(y, pred):>10.4f}{f1_score(y, pred, average='macro', zero_division=0):>10.4f}"
      f"{log_loss(y, np.clip(probs, 1e-3, 1), labels=classes):>10.4f}")
print(f"{'Baseline':<10}{accuracy_score(y, base_pred):>10.4f}{f1_score(y, base_pred, average='macro', zero_division=0):>10.4f}"
      f"{log_loss(y, np.tile(freq, (len(y), 1)), labels=classes):>10.4f}")
