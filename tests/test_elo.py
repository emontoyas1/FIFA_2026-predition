"""Tests de fase 2: motor Elo (golden tests calculados a mano) y validación externa."""
import sqlite3

import pytest

from wc26sim.config import DB_PATH
from wc26sim.ratings.elo import elo_update, expected_score, margin_multiplier


def test_expected_score_symmetry():
    assert expected_score(0) == pytest.approx(0.5)
    assert expected_score(200) + expected_score(-200) == pytest.approx(1.0)
    assert expected_score(400) == pytest.approx(10 / 11, abs=1e-9)


def test_margin_multiplier():
    assert margin_multiplier(0) == 1.0
    assert margin_multiplier(1) == 1.0
    assert margin_multiplier(-2) == 1.5
    assert margin_multiplier(3) == 1.75
    assert margin_multiplier(4) == pytest.approx(1.875)
    assert margin_multiplier(7) == pytest.approx(2.25)


def test_elo_update_golden_neutral_2_0():
    # 1500 vs 1500 neutral, 2-0, K=60: delta = 60 * 1.5 * (1 - 0.5) = 45
    h, a = elo_update(1500, 1500, 2, 0, 60, neutral=True)
    assert h == pytest.approx(1545.0)
    assert a == pytest.approx(1455.0)


def test_elo_update_golden_home_bonus():
    # local 1500 vs 1600 con +100: diff efectivo 0 -> We=0.5; 1-0, K=40: delta=20
    h, a = elo_update(1500, 1600, 1, 0, 40, neutral=False)
    assert h == pytest.approx(1520.0)
    assert a == pytest.approx(1580.0)


def test_elo_update_draw_conserves_total():
    h, a = elo_update(1700, 1500, 1, 1, 60, neutral=True)
    assert h + a == pytest.approx(3200.0)
    assert h < 1700  # el favorito pierde puntos al empatar


def test_elo_update_zero_sum():
    h, a = elo_update(1812.3, 1644.9, 3, 1, 50, neutral=False)
    assert h + a == pytest.approx(1812.3 + 1644.9)


@pytest.fixture(scope="module")
def conn():
    c = sqlite3.connect(DB_PATH)
    yield c
    c.close()


def test_snapshot_spearman_vs_external(conn):
    from wc26sim.ratings.validate import compare_vs_external

    result = compare_vs_external(conn)
    assert result["spearman"] >= 0.9


def test_snapshot_top_teams_plausible(conn):
    top5 = [
        r[0]
        for r in conn.execute("SELECT team FROM elo_snapshot ORDER BY rating DESC LIMIT 5")
    ]
    assert {"Spain", "Argentina", "France"} <= set(top5)
