"""Primitivas vectorizadas de simulación: muestreo de marcadores y re-rating Elo."""
from __future__ import annotations

import numpy as np

from wc26sim.config import ELO_HOME_BONUS, K_SIM, MAX_GOALS
from wc26sim.model.dixon_coles import score_matrices
from wc26sim.model.poisson import ScoreParams, lambdas


def sample_scores(
    lam_h: np.ndarray, lam_a: np.ndarray, rho: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Muestrea (goles_home, goles_away) de la matriz DC por simulación."""
    mat = score_matrices(lam_h, lam_a, rho)              # (n, G+1, G+1)
    n, g, _ = mat.shape
    cdf = mat.reshape(n, g * g).cumsum(axis=1)
    u = rng.random(n)[:, None]
    flat = (cdf < u).sum(axis=1)
    return (flat // g).astype(np.int32), (flat % g).astype(np.int32)


def margin_multiplier_vec(goal_diff: np.ndarray) -> np.ndarray:
    n = np.abs(goal_diff)
    return np.where(
        n <= 1, 1.0, np.where(n == 2, 1.5, np.where(n == 3, 1.75, 1.75 + (n - 3) / 8.0))
    )


def simulate_match(
    elo: np.ndarray,
    home_idx: np.ndarray | int,
    away_idx: np.ndarray | int,
    home_local: np.ndarray | bool,
    away_local: np.ndarray | bool,
    params: ScoreParams,
    rng: np.random.Generator,
    et_factor: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Marcador 90' (o prórroga con et_factor) para todas las simulaciones.

    elo: (n_sims, 48) — se ACTUALIZA in place solo desde la versión 90'
    (el re-rating se hace una vez por partido, sobre el resultado final;
    ver `update_elo`). Aquí solo se muestrea.
    """
    n = elo.shape[0]
    h_elo = elo[np.arange(n), home_idx] if np.ndim(home_idx) else elo[:, home_idx]
    a_elo = elo[np.arange(n), away_idx] if np.ndim(away_idx) else elo[:, away_idx]
    d = (
        h_elo
        - a_elo
        + ELO_HOME_BONUS * np.asarray(home_local, dtype=float)
        - ELO_HOME_BONUS * np.asarray(away_local, dtype=float)
    )
    lam_h, lam_a = lambdas(d, params, home_local, away_local)
    if et_factor is not None:
        lam_h, lam_a = lam_h * et_factor, lam_a * et_factor
    return sample_scores(lam_h, lam_a, params.rho, rng)


def update_elo(
    elo: np.ndarray,
    home_idx: np.ndarray | int,
    away_idx: np.ndarray | int,
    hs: np.ndarray,
    as_: np.ndarray,
    home_local: np.ndarray | bool,
    away_local: np.ndarray | bool,
) -> None:
    """Re-rating dinámico in place con K=60 (convención: penales cuentan empate)."""
    n = elo.shape[0]
    rows = np.arange(n)
    h_elo = elo[rows, home_idx] if np.ndim(home_idx) else elo[:, home_idx]
    a_elo = elo[rows, away_idx] if np.ndim(away_idx) else elo[:, away_idx]
    d = (
        h_elo
        - a_elo
        + ELO_HOME_BONUS * np.asarray(home_local, dtype=float)
        - ELO_HOME_BONUS * np.asarray(away_local, dtype=float)
    )
    we = 1.0 / (1.0 + 10.0 ** (-d / 400.0))
    w = np.where(hs > as_, 1.0, np.where(hs == as_, 0.5, 0.0))
    delta = K_SIM * margin_multiplier_vec(hs - as_) * (w - we)
    if np.ndim(home_idx):
        elo[rows, home_idx] += delta
        elo[rows, away_idx] -= delta
    else:
        elo[:, home_idx] += delta
        elo[:, away_idx] -= delta
