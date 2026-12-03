import os
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

_DIR = os.path.dirname(os.path.abspath(__file__))
OVERALL_STATS = ["GoalsFor", "GoalsAgainst", "Shots", "ShotsOnTarget", "Points"]
VENUE_STATS = ["GoalsFor", "GoalsAgainst", "Points"]

model = keras.models.load_model(os.path.join(_DIR, "mlp_premier_league_v2.keras"))
scaler = joblib.load(os.path.join(_DIR, "feature_scaler_v2.pkl"))
team_log = pd.read_csv(os.path.join(_DIR, "latest_team_log_v2.csv"))


def get_latest_team_features(team_name, is_home, log_df=team_log):
  games = log_df[log_df["Team"] == team_name]
  if games.empty:
    raise ValueError(f"Team '{team_name}' not found.")
  overall = games.tail(5)[OVERALL_STATS].mean().values
  venue_games = games[games["IsHome"] == is_home].tail(5)
  venue = (venue_games if not venue_games.empty else games.tail(5))[VENUE_STATS].mean().values
  return np.concatenate([overall, venue])


def predict_expected_goals(home_team, away_team):
  """Returns (home_expected_goals, away_expected_goals) as positive floats."""
  x = np.concatenate([get_latest_team_features(home_team, 1),
                      get_latest_team_features(away_team, 0)]).reshape(1, -1)
  pred = model.predict(scaler.transform(x), verbose=0)[0]
  return float(pred[0]), float(pred[1])
