"""Dixon-Coles: Poisson independiente + corrección tau/rho en {0,1}x{0,1}.

Tau (Dixon & Coles 1997), con λ=tasa home, μ=tasa away:
    τ(0,0) = 1 - λμρ      τ(0,1) = 1 + λρ
    τ(1,0) = 1 + μρ       τ(1,1) = 1 - ρ
"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson

from wc26sim.config import MAX_GOALS

_TAU_FLOOR = 1e-10


def log_tau(
    hs: np.ndarray, as_: np.ndarray, lam_h: np.ndarray, lam_a: np.ndarray, rho: float
) -> np.ndarray:
    """log τ por partido (1 fuera de {0,1}x{0,1})."""
    tau = np.ones_like(np.asarray(lam_h, dtype=float))
    m00 = (hs == 0) & (as_ == 0)
    m01 = (hs == 0) & (as_ == 1)
    m10 = (hs == 1) & (as_ == 0)
    m11 = (hs == 1) & (as_ == 1)
    tau = np.where(m00, 1.0 - lam_h * lam_a * rho, tau)
    tau = np.where(m01, 1.0 + lam_h * rho, tau)
    tau = np.where(m10, 1.0 + lam_a * rho, tau)
    tau = np.where(m11, 1.0 - rho, tau)
    return np.log(np.maximum(tau, _TAU_FLOOR))


def score_matrices(
    lam_h: np.ndarray, lam_a: np.ndarray, rho: float, max_goals: int = MAX_GOALS
) -> np.ndarray:
    """Matrices de probabilidad de marcador (n, G+1, G+1), renormalizadas a 1.

    Eje 1 = goles home, eje 2 = goles away.
    """
    lam_h = np.atleast_1d(np.asarray(lam_h, dtype=float))
    lam_a = np.atleast_1d(np.asarray(lam_a, dtype=float))
    goals = np.arange(max_goals + 1)
    ph = poisson.pmf(goals[None, :], lam_h[:, None])  # (n, G+1)
    pa = poisson.pmf(goals[None, :], lam_a[:, None])
    mat = ph[:, :, None] * pa[:, None, :]             # (n, G+1, G+1)
    mat[:, 0, 0] *= np.maximum(1.0 - lam_h * lam_a * rho, _TAU_FLOOR)
    mat[:, 0, 1] *= np.maximum(1.0 + lam_h * rho, _TAU_FLOOR)
    mat[:, 1, 0] *= np.maximum(1.0 + lam_a * rho, _TAU_FLOOR)
    mat[:, 1, 1] *= np.maximum(1.0 - rho, _TAU_FLOOR)
    mat /= mat.sum(axis=(1, 2), keepdims=True)
    return mat


def outcome_probs(matrices: np.ndarray) -> np.ndarray:
    """(n, 3) con [P(victoria home), P(empate), P(victoria away)]."""
    n, g, _ = matrices.shape
    hh = np.tril(np.ones((g, g)), -1)  # home > away
    dd = np.eye(g)
    p_home = (matrices * hh[None]).sum(axis=(1, 2))
    p_draw = (matrices * dd[None]).sum(axis=(1, 2))
    return np.stack([p_home, p_draw, 1.0 - p_home - p_draw], axis=1)
