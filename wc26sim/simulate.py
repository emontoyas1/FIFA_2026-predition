"""CLI: simulación Monte Carlo completa y generación de entregables.

Uso: python -m wc26sim.simulate --runs 100000 --seed 42
"""
from __future__ import annotations

import argparse
import time

from wc26sim.config import DEFAULT_RUNS, DEFAULT_SEED
from wc26sim.db import get_connection
from wc26sim.report.outputs import write_all
from wc26sim.simulation.tournament import load_setup, run_tournament


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulador Monte Carlo Mundial 2026")
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    conn = get_connection()
    setup = load_setup(conn)
    print(f"Simulando {args.runs:,} torneos (seed {args.seed})...")
    t0 = time.perf_counter()
    res = run_tournament(setup, n_sims=args.runs, seed=args.seed)
    dt = time.perf_counter() - t0
    print(f"Listo en {dt:.1f} s")

    for path in write_all(res, setup, conn, dt, args.seed):
        print(f"  -> {path}")
    conn.close()

    champ = res.reached["champion"].mean(axis=0)
    top = sorted(zip(setup.teams, champ), key=lambda x: -x[1])[:5]
    print("\nTop 5 campeón:")
    for t, p in top:
        print(f"  {t:20s} {p:.1%}")


if __name__ == "__main__":
    main()
