"""Motor Elo con convenciones eloratings.net (funciones puras + replay)."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from wc26sim.config import ELO_HOME_BONUS, ELO_INITIAL, ELO_SCALE


def expected_score(elo_diff: float) -> float:
    """Probabilidad esperada para el equipo con diferencia `elo_diff` a favor."""
    return 1.0 / (1.0 + 10.0 ** (-elo_diff / ELO_SCALE))


def margin_multiplier(goal_diff: int) -> float:
    n = abs(goal_diff)
    if n <= 1:
        return 1.0
    if n == 2:
        return 1.5
    if n == 3:
        return 1.75
    return 1.75 + (n - 3) / 8.0


def elo_update(
    home_elo: float,
    away_elo: float,
    home_score: int,
    away_score: int,
    k: int,
    neutral: bool,
) -> tuple[float, float]:
    """Nuevos ratings (home, away) tras un partido."""
    diff = home_elo - away_elo + (0.0 if neutral else ELO_HOME_BONUS)
    we_home = expected_score(diff)
    if home_score > away_score:
        w_home = 1.0
    elif home_score < away_score:
        w_home = 0.0
    else:
        w_home = 0.5
    delta = k * margin_multiplier(home_score - away_score) * (w_home - we_home)
    return home_elo + delta, away_elo - delta


@dataclass
class EloReplay:
    """Replay cronológico del histórico; mantiene ratings y opcionalmente la traza."""

    keep_history: bool = False
    ratings: dict[str, float] = field(default_factory=dict)
    history: list[tuple[int, str, float, float]] = field(default_factory=list)

    def get(self, team: str) -> float:
        return self.ratings.get(team, ELO_INITIAL)

    def process(
        self,
        match_id: int,
        home: str,
        away: str,
        home_score: int,
        away_score: int,
        k: int,
        neutral: bool,
    ) -> None:
        h_pre, a_pre = self.get(home), self.get(away)
        h_post, a_post = elo_update(h_pre, a_pre, home_score, away_score, k, neutral)
        self.ratings[home] = h_post
        self.ratings[away] = a_post
        if self.keep_history:
            self.history.append((match_id, home, h_pre, h_post))
            self.history.append((match_id, away, a_pre, a_post))


def replay_all(conn: sqlite3.Connection, keep_history: bool = False) -> EloReplay:
    """Replay completo de `matches` en orden (fecha, id)."""
    replay = EloReplay(keep_history=keep_history)
    cursor = conn.execute(
        "SELECT id, home_team, away_team, home_score, away_score, k_factor, neutral "
        "FROM matches ORDER BY date, id"
    )
    for mid, home, away, hs, as_, k, neutral in cursor:
        replay.process(mid, home, away, hs, as_, k, bool(neutral))
    return replay


def persist(conn: sqlite3.Connection, replay: EloReplay, snapshot_date: str) -> None:
    if replay.keep_history:
        conn.execute("DELETE FROM elo_history")
        conn.executemany("INSERT INTO elo_history VALUES (?,?,?,?)", replay.history)
    conn.execute("DELETE FROM elo_snapshot")
    conn.executemany(
        "INSERT INTO elo_snapshot VALUES (?,?,?)",
        [(team, rating, snapshot_date) for team, rating in replay.ratings.items()],
    )
    conn.commit()


if __name__ == "__main__":
    from wc26sim.config import SNAPSHOT_DATE
    from wc26sim.db import get_connection

    connection = get_connection()
    result = replay_all(connection, keep_history=True)
    persist(connection, result, SNAPSHOT_DATE)
    top = sorted(result.ratings.items(), key=lambda kv: -kv[1])[:10]
    for team, rating in top:
        print(f"{rating:7.1f}  {team}")
