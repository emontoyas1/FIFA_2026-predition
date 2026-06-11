"""Mapeo diferencia de Elo -> tasas de goles Poisson (λ_home, λ_away).

Forma paramétrica (ajustada por MLE solo en el tuning set):
    d_adj  = elo_home - elo_away (+100 si el home es local, -100 si lo es el away)
    λ_home = (μ/2) · exp(d_adj/s) · γ^(local)
    λ_away = (μ/2) · exp(-d_adj/s) / γ^(local)

μ ≈ media total de goles, s = escala Elo→goles, γ = asimetría extra de goles
por localía (más allá del bono Elo; el MLE decide cuánto queda).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wc26sim.config import ELO_HOME_BONUS


@dataclass(frozen=True)
class ScoreParams:
    mu: float      # media total de goles por partido
    s: float       # escala Elo
    gamma: float   # asimetría de goles por localía
    rho: float     # corrección Dixon-Coles


def adjusted_elo_diff(
    home_elo: np.ndarray | float,
    away_elo: np.ndarray | float,
    home_local: np.ndarray | bool,
    away_local: np.ndarray | bool = False,
) -> np.ndarray | float:
    return (
        np.asarray(home_elo)
        - np.asarray(away_elo)
        + ELO_HOME_BONUS * np.asarray(home_local, dtype=float)
        - ELO_HOME_BONUS * np.asarray(away_local, dtype=float)
    )


def lambdas(
    d_adj: np.ndarray | float,
    params: ScoreParams,
    home_local: np.ndarray | bool,
    away_local: np.ndarray | bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    base = params.mu / 2.0
    ratio = np.exp(np.asarray(d_adj) / params.s)
    g = params.gamma ** (
        np.asarray(home_local, dtype=float) - np.asarray(away_local, dtype=float)
    )
    lam_home = base * ratio * g
    lam_away = base / ratio / g
    return lam_home, lam_away
