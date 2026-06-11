"""Ajuste MLE de (μ, s, γ, ρ) — SOLO sobre el tuning set 2000-2017."""
from __future__ import annotations

import sqlite3
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from wc26sim.model.dixon_coles import log_tau
from wc26sim.model.poisson import ScoreParams, adjusted_elo_diff, lambdas

BOUNDS = [(1.8, 3.6), (250.0, 600.0), (0.85, 1.6), (-0.25, 0.25)]
X0 = (2.6, 400.0, 1.1, -0.05)


def load_dataset(
    conn: sqlite3.Connection, date_from: str, date_to: str
) -> pd.DataFrame:
    """Partidos con Elo pre-partido de ambos equipos (walk-forward por construcción)."""
    query = """
        SELECT m.id, m.date, m.home_team, m.away_team, m.home_score, m.away_score,
               m.tournament, m.neutral,
               eh.rating_pre AS home_elo, ea.rating_pre AS away_elo
        FROM matches m
        JOIN elo_history eh ON eh.match_id = m.id AND eh.team = m.home_team
        JOIN elo_history ea ON ea.match_id = m.id AND ea.team = m.away_team
        WHERE m.date >= ? AND m.date <= ?
        ORDER BY m.date, m.id
    """
    return pd.read_sql_query(query, conn, params=(date_from, date_to))


def _prepare(df: pd.DataFrame) -> tuple[np.ndarray, ...]:
    home_local = (df["neutral"].to_numpy() == 0)
    d = adjusted_elo_diff(
        df["home_elo"].to_numpy(), df["away_elo"].to_numpy(), home_local
    )
    return (
        d,
        home_local,
        df["home_score"].to_numpy(),
        df["away_score"].to_numpy(),
    )


def negative_log_likelihood(
    theta: np.ndarray,
    d: np.ndarray,
    home_local: np.ndarray,
    hs: np.ndarray,
    as_: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    params = ScoreParams(*theta)
    lam_h, lam_a = lambdas(d, params, home_local)
    ll = (
        poisson.logpmf(hs, lam_h)
        + poisson.logpmf(as_, lam_a)
        + log_tau(hs, as_, lam_h, lam_a, params.rho)
    )
    if weights is not None:
        ll = ll * weights
    return -float(ll.sum())


def fit_params(df: pd.DataFrame, half_life_years: float | None = None) -> ScoreParams:
    """MLE. `half_life_years` activa decaimiento temporal exponencial opcional."""
    d, home_local, hs, as_ = _prepare(df)
    weights = None
    if half_life_years is not None:
        ref = pd.Timestamp(df["date"].max())
        age = (ref - pd.to_datetime(df["date"])).dt.days.to_numpy() / 365.25
        weights = 0.5 ** (age / half_life_years)
    result = minimize(
        negative_log_likelihood,
        X0,
        args=(d, home_local, hs, as_, weights),
        bounds=BOUNDS,
        method="L-BFGS-B",
    )
    if not result.success:
        raise RuntimeError(f"MLE no convergió: {result.message}")
    return ScoreParams(*result.x)


def save_params(conn: sqlite3.Connection, params: ScoreParams, fitted_on: str) -> None:
    today = date.today().isoformat()
    rows = [
        ("mu", params.mu),
        ("s", params.s),
        ("gamma", params.gamma),
        ("rho", params.rho),
    ]
    conn.execute("DELETE FROM model_params")
    conn.executemany(
        "INSERT INTO model_params VALUES (?,?,?,?)",
        [(n, v, fitted_on, today) for n, v in rows],
    )
    conn.commit()


def load_params(conn: sqlite3.Connection) -> ScoreParams:
    d = dict(conn.execute("SELECT name, value FROM model_params"))
    return ScoreParams(mu=d["mu"], s=d["s"], gamma=d["gamma"], rho=d["rho"])
