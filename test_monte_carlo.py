import pytest
from monte_carlo import simulate_match


def test_probabilities_sum_to_one_and_in_range():
  r = simulate_match(1.6, 1.2)
  assert abs(r["home_win"] + r["draw"] + r["away_win"] - 1.0) < 1e-9
  assert all(0 <= r[k] <= 1 for k in ("home_win", "draw", "away_win"))


def test_higher_home_xg_raises_home_win():
  assert simulate_match(2.5, 1.2)["home_win"] > simulate_match(1.0, 1.2)["home_win"]


def test_top_scorelines_has_five_sorted_entries():
  top = simulate_match(1.6, 1.2)["top_scorelines"]
  assert len(top) == 5
  probs = [p for _, p in top]
  assert probs == sorted(probs, reverse=True)


def test_integration_mlp_to_monte_carlo():
  from mlp_predict import predict_expected_goals
  home_xg, away_xg = predict_expected_goals("Arsenal", "Liverpool")
  r = simulate_match(home_xg, away_xg)
  assert home_xg > 0 and away_xg > 0
  assert abs(r["home_win"] + r["draw"] + r["away_win"] - 1.0) < 1e-9
