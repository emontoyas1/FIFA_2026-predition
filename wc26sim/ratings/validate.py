"""Validación del Elo propio contra eloratings.net (Spearman sobre los 48)."""
from __future__ import annotations

import sqlite3

from scipy.stats import spearmanr


def wc_teams(conn: sqlite3.Connection) -> list[str]:
    return [
        r[0]
        for r in conn.execute(
            "SELECT home_slot FROM fixture WHERE stage='group' "
            "UNION SELECT away_slot FROM fixture WHERE stage='group'"
        )
    ]


def compare_vs_external(conn: sqlite3.Connection) -> dict:
    teams = wc_teams(conn)
    own = dict(conn.execute("SELECT team, rating FROM elo_snapshot"))
    ext = dict(conn.execute("SELECT team, rating FROM external_elo"))
    missing = [t for t in teams if t not in own or t not in ext]
    if missing:
        raise ValueError(f"Equipos sin rating en alguna fuente: {missing}")
    own_vals = [own[t] for t in teams]
    ext_vals = [ext[t] for t in teams]
    rho, pval = spearmanr(own_vals, ext_vals)
    diffs = sorted(
        ((t, own[t], ext[t], own[t] - ext[t]) for t in teams),
        key=lambda x: -abs(x[3]),
    )
    return {"spearman": float(rho), "pvalue": float(pval), "largest_diffs": diffs[:8]}


if __name__ == "__main__":
    from wc26sim.db import get_connection

    result = compare_vs_external(get_connection())
    print(f"Spearman: {result['spearman']:.4f}  (p={result['pvalue']:.2e})")
    print("Mayores discrepancias (propio - externo):")
    for team, mine, ext, diff in result["largest_diffs"]:
        print(f"  {team:25s} {mine:7.1f} vs {ext:7.1f}  ({diff:+.1f})")
