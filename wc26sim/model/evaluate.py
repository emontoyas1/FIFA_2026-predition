"""Evaluación walk-forward: métricas multiclase V/E/D contra baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from wc26sim.model.dixon_coles import outcome_probs, score_matrices
from wc26sim.model.poisson import ScoreParams, adjusted_elo_diff, lambdas

EPS = 1e-12


def predict_probs(df: pd.DataFrame, params: ScoreParams) -> np.ndarray:
    """(n, 3) probabilidades [home, draw, away] desde el Elo pre-partido."""
    home_local = (df["neutral"].to_numpy() == 0)
    d = adjusted_elo_diff(df["home_elo"].to_numpy(), df["away_elo"].to_numpy(), home_local)
    lam_h, lam_a = lambdas(d, params, home_local)
    return outcome_probs(score_matrices(lam_h, lam_a, params.rho))


def observed_outcomes(df: pd.DataFrame) -> np.ndarray:
    """Índice de clase: 0=home, 1=empate, 2=away."""
    hs, as_ = df["home_score"].to_numpy(), df["away_score"].to_numpy()
    return np.where(hs > as_, 0, np.where(hs == as_, 1, 2))


def metrics(probs: np.ndarray, outcomes: np.ndarray) -> dict[str, float]:
    n = len(outcomes)
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), outcomes] = 1.0
    return {
        "n": n,
        "accuracy": float((probs.argmax(axis=1) == outcomes).mean()),
        "log_loss": float(-np.log(np.maximum(probs[np.arange(n), outcomes], EPS)).mean()),
        "brier": float(((probs - onehot) ** 2).sum(axis=1).mean()),
    }


def baseline_uniform(n: int) -> np.ndarray:
    return np.full((n, 3), 1.0 / 3.0)


def baseline_higher_elo(df: pd.DataFrame) -> np.ndarray:
    """'Gana el mayor Elo' (con localía): determinista suavizado para log-loss finito."""
    home_local = (df["neutral"].to_numpy() == 0)
    d = adjusted_elo_diff(df["home_elo"].to_numpy(), df["away_elo"].to_numpy(), home_local)
    probs = np.where(
        d[:, None] >= 0,
        np.array([[0.98, 0.01, 0.01]]),
        np.array([[0.01, 0.01, 0.98]]),
    )
    return probs


def evaluate_set(df: pd.DataFrame, params: ScoreParams) -> dict[str, dict[str, float]]:
    outcomes = observed_outcomes(df)
    return {
        "model": metrics(predict_probs(df, params), outcomes),
        "baseline_uniform": metrics(baseline_uniform(len(df)), outcomes),
        "baseline_higher_elo": metrics(baseline_higher_elo(df), outcomes),
    }


def select_tournament(df: pd.DataFrame, tournament: str, year: int) -> pd.DataFrame:
    mask = (df["tournament"] == tournament) & (df["date"].str[:4] == str(year))
    return df[mask].reset_index(drop=True)
