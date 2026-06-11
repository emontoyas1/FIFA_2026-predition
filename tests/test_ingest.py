"""Tests de fase 1: mapeo de nombres, fixture y Annex C."""
import sqlite3

import pytest

from wc26sim.config import DB_PATH, N_GROUP_MATCHES, N_TOTAL_MATCHES
from wc26sim.ingest.load import k_factor_for
from wc26sim.ingest.normalize import canonicalize


@pytest.fixture(scope="module")
def conn():
    c = sqlite3.connect(DB_PATH)
    yield c
    c.close()


def test_canonicalize_known_conflicts():
    assert canonicalize("Czechia", "eloratings") == "Czech Republic"
    assert canonicalize("Korea Republic", "fifa") == "South Korea"
    assert canonicalize("IR Iran", "fifa") == "Iran"
    assert canonicalize("USA", "eloratings") == "United States"
    assert canonicalize("Türkiye", "wikipedia") == "Turkey"


def test_canonicalize_identity():
    assert canonicalize("Argentina", "martj42") == "Argentina"
    assert canonicalize("Brazil", "wikipedia") == "Brazil"


def test_k_factors():
    assert k_factor_for("FIFA World Cup") == 60
    assert k_factor_for("Copa América") == 50
    assert k_factor_for("UEFA Euro") == 50
    assert k_factor_for("FIFA World Cup qualification") == 40
    assert k_factor_for("UEFA Nations League") == 30
    assert k_factor_for("Friendly") == 20


def test_fixture_complete(conn):
    assert conn.execute("SELECT COUNT(*) FROM fixture").fetchone()[0] == N_TOTAL_MATCHES
    n_group = conn.execute("SELECT COUNT(*) FROM fixture WHERE stage='group'").fetchone()[0]
    assert n_group == N_GROUP_MATCHES


def test_fixture_48_teams_with_history(conn):
    teams = {
        r[0]
        for r in conn.execute(
            "SELECT home_slot FROM fixture WHERE stage='group' "
            "UNION SELECT away_slot FROM fixture WHERE stage='group'"
        )
    }
    assert len(teams) == 48
    for t in teams:
        row = conn.execute(
            "SELECT 1 FROM matches WHERE home_team=? OR away_team=? LIMIT 1", (t, t)
        ).fetchone()
        assert row is not None, f"{t} sin histórico"


def test_third_allocation_complete(conn):
    n_combos = conn.execute("SELECT COUNT(DISTINCT combo) FROM third_allocation").fetchone()[0]
    assert n_combos == 495
    bad = conn.execute(
        "SELECT COUNT(*) FROM third_allocation WHERE instr(combo, third_group) = 0"
    ).fetchone()[0]
    assert bad == 0


def test_no_na_scores(conn):
    latest = conn.execute("SELECT MAX(date) FROM matches").fetchone()[0]
    assert latest < "2026-06-11"
