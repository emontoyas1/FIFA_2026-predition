"""CLI modo live: ingiere resultados reales y re-simula el resto del torneo.

Uso: python -m wc26sim.update --actuals data/actual_results.csv [--runs N] [--seed S]

CSV esperado: match_number,home_team,away_team,home_score,away_score,decided_by,penalty_winner
  decided_by: '90' | 'et' | 'pens'; penalty_winner solo si decided_by='pens'.
Los partidos fijados se aplican tal cual (incluido el re-rating Elo); el resto
se simula desde el estado resultante.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from wc26sim.config import DEFAULT_RUNS, DEFAULT_SEED
from wc26sim.db import get_connection
from wc26sim.report.outputs import write_all
from wc26sim.simulation.tournament import load_setup, run_tournament


def load_actuals(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"match_number", "home_team", "away_team", "home_score", "away_score"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"Columnas faltantes en {path}: {sorted(missing)}")
    if "decided_by" not in df.columns:
        df["decided_by"] = "90"
    if "penalty_winner" not in df.columns:
        df["penalty_winner"] = None
    bad = df[(df["decided_by"] == "pens") & df["penalty_winner"].isna()]
    if len(bad):
        sys.exit(f"Partidos con penales sin penalty_winner: {bad['match_number'].tolist()}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-simulación con resultados reales")
    ap.add_argument("--actuals", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    if not args.actuals.exists():
        sys.exit(f"No existe: {args.actuals}")
    df = load_actuals(args.actuals)

    conn = get_connection()
    setup = load_setup(conn)

    valid = {m.match_number for m in setup.group_matches} | {
        m.match_number for m in setup.ko_matches
    }
    unknown = set(df["match_number"]) - valid
    if unknown:
        sys.exit(f"match_number fuera del fixture: {sorted(unknown)}")

    conn.execute("DELETE FROM actual_results")
    conn.executemany(
        "INSERT INTO actual_results VALUES (?,?,?,?,?,?,?)",
        df[["match_number", "home_team", "away_team", "home_score",
            "away_score", "decided_by", "penalty_winner"]].itertuples(index=False),
    )
    conn.commit()

    actuals = {
        int(r.match_number): (
            int(r.home_score),
            int(r.away_score),
            r.penalty_winner if isinstance(r.penalty_winner, str) else None,
        )
        for r in df.itertuples()
    }
    print(f"{len(actuals)} resultados reales fijados; "
          f"re-simulando {args.runs:,} torneos (seed {args.seed})...")
    t0 = time.perf_counter()
    res = run_tournament(setup, n_sims=args.runs, seed=args.seed, actuals=actuals)
    dt = time.perf_counter() - t0
    print(f"Listo en {dt:.1f} s")

    for path in write_all(res, setup, conn, dt, args.seed, n_actuals=len(actuals)):
        print(f"  -> {path}")
    conn.close()

    champ = res.reached["champion"].mean(axis=0)
    top = sorted(zip(setup.teams, champ), key=lambda x: -x[1])[:5]
    print("\nTop 5 campeón (actualizado):")
    for t, p in top:
        print(f"  {t:20s} {p:.1%}")


if __name__ == "__main__":
    main()
