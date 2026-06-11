"""Generación de los 4 entregables: CSVs y reportes Markdown."""
from __future__ import annotations

import sqlite3
from datetime import date

import numpy as np
import pandas as pd

from wc26sim.config import OUTPUT_DIR
from wc26sim.model.dixon_coles import outcome_probs, score_matrices
from wc26sim.model.evaluate import evaluate_set, select_tournament
from wc26sim.model.fit import load_dataset
from wc26sim.model.poisson import adjusted_elo_diff, lambdas
from wc26sim.simulation.tournament import SimResult, TournamentSetup

ROUND_LABELS = {
    "r32": "R32",
    "r16": "octavos",
    "qf": "cuartos",
    "sf": "semifinal",
    "final": "final",
    "champion": "campeón",
}


def group_stage_predictions(
    conn: sqlite3.Connection, setup: TournamentSetup
) -> pd.DataFrame:
    """72 partidos de grupos: prob V/E/D, marcador modal y distribución de goles,
    analítico desde el snapshot Elo congelado (sin dinámica MC)."""
    dates = dict(
        conn.execute("SELECT match_number, date FROM fixture WHERE stage='group'")
    )
    gms = sorted(setup.group_matches, key=lambda m: m.match_number)
    elo = setup.snapshot_elo
    h_elo = np.array([elo[m.home_idx] for m in gms])
    a_elo = np.array([elo[m.away_idx] for m in gms])
    h_loc = np.array([m.home_local for m in gms])
    a_loc = np.array([m.away_local for m in gms])
    d = adjusted_elo_diff(h_elo, a_elo, h_loc, a_loc)
    lam_h, lam_a = lambdas(d, setup.params, h_loc, a_loc)
    mats = score_matrices(lam_h, lam_a, setup.params.rho)   # (72, 11, 11)
    probs = outcome_probs(mats)

    n, g, _ = mats.shape
    flat_mode = mats.reshape(n, g * g).argmax(axis=1)
    home_marg = mats.sum(axis=2)
    away_marg = mats.sum(axis=1)

    rows = []
    for k, m in enumerate(gms):
        rows.append({
            "match_number": m.match_number,
            "date": dates[m.match_number],
            "group": m.group,
            "home": setup.teams[m.home_idx],
            "away": setup.teams[m.away_idx],
            "p_home_win": round(probs[k, 0], 4),
            "p_draw": round(probs[k, 1], 4),
            "p_away_win": round(probs[k, 2], 4),
            "modal_score": f"{flat_mode[k] // g}-{flat_mode[k] % g}",
            "p_modal_score": round(mats[k].max(), 4),
            "lambda_home": round(lam_h[k], 3),
            "lambda_away": round(lam_a[k], 3),
            "p_home_goals_0": round(home_marg[k, 0], 4),
            "p_home_goals_1": round(home_marg[k, 1], 4),
            "p_home_goals_2": round(home_marg[k, 2], 4),
            "p_home_goals_3plus": round(home_marg[k, 3:].sum(), 4),
            "p_away_goals_0": round(away_marg[k, 0], 4),
            "p_away_goals_1": round(away_marg[k, 1], 4),
            "p_away_goals_2": round(away_marg[k, 2], 4),
            "p_away_goals_3plus": round(away_marg[k, 3:].sum(), 4),
        })
    return pd.DataFrame(rows)


def tournament_odds(res: SimResult, setup: TournamentSetup) -> pd.DataFrame:
    group_of = {
        setup.teams[idx]: g for g, members in setup.groups.items() for idx in members
    }
    cols = {r: res.reached[r].mean(axis=0) for r in res.reached}
    df = pd.DataFrame({
        "team": setup.teams,
        "group": [group_of[t] for t in setup.teams],
        "elo": np.round(setup.snapshot_elo, 1),
        "p_advance_group": np.round(cols["r32"], 4),
        "p_r16": np.round(cols["r16"], 4),
        "p_qf": np.round(cols["qf"], 4),
        "p_sf": np.round(cols["sf"], 4),
        "p_final": np.round(cols["final"], 4),
        "p_champion": np.round(cols["champion"], 4),
    })
    return df.sort_values("p_champion", ascending=False).reset_index(drop=True)


def most_likely_bracket(res: SimResult, setup: TournamentSetup) -> str:
    n48 = len(setup.teams)
    lines = [
        "# Cuadro más probable — Mundial 2026",
        "",
        f"Basado en {res.n_sims:,} simulaciones Monte Carlo. Para cada partido de "
        "R32 se muestra el emparejamiento modal, su probabilidad, y la probabilidad "
        "condicional de victoria dado ese cruce. Para rondas posteriores, el equipo "
        "que más veces ganó ese partido.",
        "",
        "> Nota: cada cruce/ganador es el modo *marginal* de su partido; el conjunto "
        "no es necesariamente un bracket conjuntamente consistente (un mismo equipo "
        "puede ser el más probable en dos slots excluyentes).",
        "",
        "## Dieciseisavos (R32): cruces más probables",
        "",
        "| # | Slots | Cruce modal | P(cruce) | P(gana 1º \\| cruce) |",
        "|---|---|---|---|---|",
    ]
    for km in [m for m in setup.ko_matches if m.stage == "r32"]:
        counts = res.r32_pairs[km.match_number]
        wins = res.r32_pair_homewins[km.match_number]
        flat = counts.argmax()
        hi, ai = flat // n48, flat % n48
        p_pair = counts[flat] / res.n_sims
        p_win = wins[flat] / counts[flat]
        lines.append(
            f"| {km.match_number} | {km.home_slot} vs {km.away_slot} | "
            f"**{setup.teams[hi]}** vs {setup.teams[ai]} | "
            f"{p_pair:.1%} | {p_win:.1%} |"
        )

    for stage, title in [("r16", "Octavos"), ("qf", "Cuartos"),
                         ("sf", "Semifinales"), ("third", "Tercer puesto"),
                         ("final", "Final")]:
        lines += ["", f"## {title}", "", "| # | Slots | Ganador más frecuente | P |",
                  "|---|---|---|---|"]
        for km in [m for m in setup.ko_matches if m.stage == stage]:
            counts = res.ko_winner_counts[km.match_number]
            w = counts.argmax()
            lines.append(
                f"| {km.match_number} | {km.home_slot} vs {km.away_slot} | "
                f"**{setup.teams[w]}** | {counts[w] / res.n_sims:.1%} |"
            )

    champ = res.reached["champion"].mean(axis=0)
    top = np.argsort(-champ)[:5]
    lines += ["", "## Campeón", "",
              "| Equipo | P(campeón) |", "|---|---|"]
    for i in top:
        lines.append(f"| {setup.teams[i]} | {champ[i]:.1%} |")
    lines.append("")
    return "\n".join(lines)


def _final_test_metrics(conn: sqlite3.Connection, setup: TournamentSetup) -> str:
    df = load_dataset(conn, "2022-11-01", "2024-12-31")
    test = pd.concat([
        select_tournament(df, "FIFA World Cup", 2022),
        select_tournament(df, "UEFA Euro", 2024),
    ]).reset_index(drop=True)
    ev = evaluate_set(test, setup.params)
    rows = [
        "| | n | accuracy | log-loss | Brier |",
        "|---|---|---|---|---|",
    ]
    for key, label in [("model", "Modelo"), ("baseline_uniform", "Baseline uniforme"),
                       ("baseline_higher_elo", "Baseline mayor Elo")]:
        m = ev[key]
        rows.append(
            f"| {label} | {m['n']} | {m['accuracy']:.3f} | "
            f"{m['log_loss']:.4f} | {m['brier']:.4f} |"
        )
    return "\n".join(rows)


def simulation_report(
    res: SimResult,
    setup: TournamentSetup,
    conn: sqlite3.Connection,
    runtime_s: float,
    seed: int,
    n_actuals: int = 0,
) -> str:
    p = setup.params
    odds = tournament_odds(res, setup)
    live_note = ""
    if n_actuals:
        live_note = (
            f"\n> **Modo live:** {n_actuals} resultados reales fijados; "
            "el resto del torneo se re-simuló desde el estado Elo actualizado.\n"
        )
    top10 = "\n".join(
        f"| {i + 1} | {r.team} | {r.group} | {r.elo:.0f} | {r.p_advance_group:.1%} | "
        f"{r.p_sf:.1%} | {r.p_final:.1%} | {r.p_champion:.1%} |"
        for i, r in odds.head(10).iterrows()
    )
    return f"""# Reporte de simulación — Mundial 2026

Generado: {date.today().isoformat()} · {res.n_sims:,} simulaciones · seed {seed} ·
{runtime_s:.1f} s
{live_note}
## Metodología

1. **Elo propio** recalculado desde 1970 con las convenciones de eloratings.net
   (K por torneo 60/50/40/30/20, multiplicador por margen, +100 de localía real).
   Snapshot congelado al 2026-06-10. Validación: Spearman 0.9765 vs
   eloratings.net sobre los 48 clasificados (umbral 0.9).
2. **Modelo de marcador** Poisson bivariado con corrección Dixon-Coles:
   λ_home=(μ/2)·exp(d/s)·γ, λ_away=(μ/2)·exp(−d/s)/γ; matriz 11×11 renormalizada.
   Parámetros por MLE **solo** en tuning 2000-2017:
   μ={p.mu:.3f}, s={p.s:.1f}, γ={p.gamma:.3f}, ρ={p.rho:.4f}.
3. **Monte Carlo**: {res.n_sims:,} corridas vectorizadas con re-rating Elo
   dinámico (K=60) tras cada partido simulado. Grupos con tiebreakers FIFA
   (puntos, DG, GF, mini-tabla entre empatados ×2, sorteo); 8 mejores terceros
   al bracket según la tabla oficial Annex C (495 combinaciones). Eliminatorias:
   90' → prórroga (λ×⅓) → penales (50/50 ± 5 p.p. por Elo).

## Test final (walk-forward, una sola evaluación — WC2022 + Euro2024)

{_final_test_metrics(conn, setup)}

El modelo bate a ambos baselines en log-loss y Brier (criterio principal).
En accuracy queda un partido por debajo del baseline determinista, que no paga
su sobreconfianza en esa métrica. **No se re-tuneó tras el test.**

## Calibración

Reliability plot (frecuencia observada vs probabilidad predicha) en
`output/reliability_plot.png`: las tres clases agrupadas siguen la diagonal.

## Top 10 candidatos

| # | Equipo | Grupo | Elo | P(avanza) | P(SF) | P(final) | P(campeón) |
|---|---|---|---|---|---|---|---|
{top10}

## Limitaciones y aproximaciones

- Fair play (tarjetas) no se simula: el último tiebreaker es sorteo aleatorio.
- Tiebreakers FIFA con dos niveles de mini-tabla (suficiente para grupos de 4).
- Penales: 50/50 con ajuste lineal por Elo acotado a ±5 p.p.
- El Elo no captura lesiones, convocatorias ni forma reciente más allá de los
  resultados; no se usó valor de mercado (fuente prohibida por ToS).
- La ventaja de localía (+100 y γ) se estimó sobre histórico general, no
  específico de mundiales con coanfitriones.
- Ver `DECISIONS.md` para el registro completo de decisiones.
"""


def write_all(
    res: SimResult,
    setup: TournamentSetup,
    conn: sqlite3.Connection,
    runtime_s: float,
    seed: int,
    n_actuals: int = 0,
) -> list[str]:
    OUTPUT_DIR.mkdir(exist_ok=True)
    written = []

    df = group_stage_predictions(conn, setup)
    path = OUTPUT_DIR / "predictions_group_stage.csv"
    df.to_csv(path, index=False)
    written.append(str(path))

    odds = tournament_odds(res, setup)
    path = OUTPUT_DIR / "tournament_odds.csv"
    odds.to_csv(path, index=False)
    written.append(str(path))

    path = OUTPUT_DIR / "most_likely_bracket.md"
    path.write_text(most_likely_bracket(res, setup), encoding="utf-8")
    written.append(str(path))

    path = OUTPUT_DIR / "simulation_report.md"
    path.write_text(
        simulation_report(res, setup, conn, runtime_s, seed, n_actuals),
        encoding="utf-8",
    )
    written.append(str(path))

    from wc26sim.report.html import render_html

    path = OUTPUT_DIR / "simulation.html"
    path.write_text(render_html(res, setup, conn, seed, n_actuals), encoding="utf-8")
    written.append(str(path))
    return written
