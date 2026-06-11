"""Tests de fase 3: matriz DC, probabilidades y anti-leakage."""
import numpy as np
import pytest

from wc26sim.db import get_connection
from wc26sim.model.dixon_coles import outcome_probs, score_matrices
from wc26sim.model.fit import load_params
from wc26sim.model.poisson import ScoreParams, adjusted_elo_diff, lambdas


@pytest.fixture(scope="module")
def params():
    conn = get_connection()
    p = load_params(conn)
    conn.close()
    return p


def test_score_matrix_sums_to_one(params):
    mat = score_matrices(np.array([1.3, 2.1]), np.array([1.1, 0.7]), params.rho)
    np.testing.assert_allclose(mat.sum(axis=(1, 2)), 1.0, atol=1e-12)
    assert (mat >= 0).all()


def test_outcome_probs_sum_to_one(params):
    mat = score_matrices(np.array([1.5]), np.array([1.5]), params.rho)
    probs = outcome_probs(mat)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)


def test_equal_elo_neutral_is_symmetric(params):
    d = adjusted_elo_diff(1800.0, 1800.0, home_local=False)
    lam_h, lam_a = lambdas(d, params, home_local=False)
    assert lam_h == pytest.approx(lam_a)
    probs = outcome_probs(score_matrices(lam_h, lam_a, params.rho))[0]
    assert probs[0] == pytest.approx(probs[2], abs=1e-9)


def test_higher_elo_higher_lambda(params):
    d = adjusted_elo_diff(2000.0, 1600.0, home_local=False)
    lam_h, lam_a = lambdas(d, params, home_local=False)
    assert lam_h > lam_a


def test_total_goals_near_mu(params):
    lam_h, lam_a = lambdas(0.0, params, home_local=False)
    assert lam_h + lam_a == pytest.approx(params.mu, rel=1e-9)


def test_anti_leakage():
    """La predicción de un partido no cambia al borrar los partidos posteriores.

    El rating_pre persistido proviene del replay COMPLETO (que vio 2022-2026);
    debe ser idéntico al de un replay truncado justo antes del partido.
    """
    from wc26sim.ratings.elo import EloReplay

    conn = get_connection()
    tid, tdate, home, away = conn.execute(
        "SELECT id, date, home_team, away_team FROM matches "
        "WHERE tournament='FIFA World Cup' AND date LIKE '2022%' ORDER BY date LIMIT 1"
    ).fetchone()

    persisted = dict(
        conn.execute("SELECT team, rating_pre FROM elo_history WHERE match_id = ?", (tid,))
    )

    replay = EloReplay()
    cur = conn.execute(
        "SELECT id, home_team, away_team, home_score, away_score, k_factor, neutral "
        "FROM matches WHERE date < ? OR (date = ? AND id < ?) ORDER BY date, id",
        (tdate, tdate, tid),
    )
    for mid, h, a, hs, as_, k, neu in cur:
        replay.process(mid, h, a, hs, as_, k, bool(neu))
    conn.close()

    assert replay.get(home) == pytest.approx(persisted[home], abs=1e-9)
    assert replay.get(away) == pytest.approx(persisted[away], abs=1e-9)
