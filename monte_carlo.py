from collections import Counter
import numpy as np


def simulate_match(home_xg, away_xg, n_simulations=10000, seed=42):
  """Runs Monte Carlo simulation using Poisson distributions for both teams."""
  rng = np.random.default_rng(seed)
  home_goals = rng.poisson(lam=home_xg, size=n_simulations)
  away_goals = rng.poisson(lam=away_xg, size=n_simulations)

  home_win_prob = float(np.mean(home_goals > away_goals))
  draw_prob = float(np.mean(home_goals == away_goals))
  away_win_prob = float(np.mean(home_goals < away_goals))

  scorelines = Counter(zip(home_goals.tolist(), away_goals.tolist()))
  top_scorelines = [
      (f"{h}-{a}", count / n_simulations)
      for (h, a), count in scorelines.most_common(5)
  ]
  return {"home_win": home_win_prob, "draw": draw_prob,
          "away_win": away_win_prob, "top_scorelines": top_scorelines}
