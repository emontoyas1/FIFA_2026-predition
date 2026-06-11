"""Reporte HTML estático autocontenido: enfrentamientos y probabilidades."""
from __future__ import annotations

import json
import sqlite3
from datetime import date

import numpy as np

from wc26sim.config import GROUP_NAMES
from wc26sim.report.outputs import group_stage_predictions, tournament_odds
from wc26sim.simulation.tournament import SimResult, TournamentSetup

_CSS = """
body { font-family: Segoe UI, Arial, sans-serif; max-width: 1000px; margin: 0 auto;
       padding: 20px; background: #f5f6f8; color: #222; }
h1 { border-bottom: 3px solid #1a5c2e; padding-bottom: 8px; }
h2 { margin-top: 40px; color: #1a5c2e; }
h3 { margin: 24px 0 8px; }
.meta { color: #666; font-size: 0.9em; }
table { border-collapse: collapse; width: 100%; background: #fff; font-size: 0.92em; }
th, td { padding: 6px 10px; border-bottom: 1px solid #e0e0e0; text-align: left; }
th { background: #1a5c2e; color: #fff; }
tr:hover td { background: #f0f7f2; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.match { background: #fff; border: 1px solid #e0e0e0; border-radius: 6px;
         padding: 10px 14px; margin: 8px 0; }
.teams { display: flex; justify-content: space-between; font-weight: 600; }
.score { color: #1a5c2e; }
.bar { display: flex; height: 22px; border-radius: 4px; overflow: hidden;
       margin-top: 6px; font-size: 0.78em; color: #fff; }
.bar div { display: flex; align-items: center; justify-content: center;
           white-space: nowrap; overflow: hidden; }
.bh { background: #2e7d32; }
.bd { background: #9e9e9e; }
.ba { background: #c62828; }
.small { font-size: 0.85em; color: #555; margin-top: 4px; }
.panel { background: #fff; border: 2px solid #1a5c2e; border-radius: 8px;
         padding: 16px; margin: 12px 0; }
.panel select { font-size: 1em; padding: 6px 8px; margin: 0 6px;
                border: 1px solid #bbb; border-radius: 4px; }
.panel label { margin-right: 14px; }
"""


def _outcome_bar(ph: float, pd_: float, pa: float) -> str:
    def seg(cls: str, p: float) -> str:
        label = f"{p:.0%}" if p >= 0.07 else ""
        return f'<div class="{cls}" style="width:{p * 100:.1f}%">{label}</div>'
    return f'<div class="bar">{seg("bh", ph)}{seg("bd", pd_)}{seg("ba", pa)}</div>'


def _match_card(home: str, away: str, ph: float, pd_: float, pa: float,
                modal: str, p_modal: float, extra: str = "") -> str:
    return (
        '<div class="match">'
        f'<div class="teams"><span>{home}</span>'
        f'<span class="score">marcador m&aacute;s probable: {modal} ({p_modal:.0%})</span>'
        f'<span>{away}</span></div>'
        f'{_outcome_bar(ph, pd_, pa)}'
        f'<div class="small">Gana {home}: <b>{ph:.1%}</b> &middot; '
        f'Empate: <b>{pd_:.1%}</b> &middot; Gana {away}: <b>{pa:.1%}</b>'
        f'{extra}</div></div>'
    )


def render_html(
    res: SimResult,
    setup: TournamentSetup,
    conn: sqlite3.Connection,
    seed: int,
    n_actuals: int = 0,
) -> str:
    preds = group_stage_predictions(conn, setup)
    odds = tournament_odds(res, setup)
    n48 = len(setup.teams)

    parts = [
        "<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>",
        "<title>Mundial 2026 — Simulación</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>Mundial 2026 — Simulaci&oacute;n Monte Carlo</h1>",
        f"<p class='meta'>Generado {date.today().isoformat()} &middot; "
        f"{res.n_sims:,} simulaciones &middot; seed {seed}"
        + (f" &middot; <b>modo live: {n_actuals} resultados reales fijados</b>"
           if n_actuals else "")
        + "</p>",
    ]

    # --- consulta interactiva entre dos selecciones ---
    teams_js = json.dumps(
        [{"name": t, "elo": round(float(setup.snapshot_elo[i]), 1)}
         for i, t in enumerate(setup.teams)],
        ensure_ascii=False,
    )
    params_js = json.dumps({
        "mu": setup.params.mu, "s": setup.params.s,
        "gamma": setup.params.gamma, "rho": setup.params.rho,
    })
    parts.append("<h2>Consulta un cruce</h2>")
    parts.append(
        "<p class='meta'>Elige dos selecciones: el modelo Dixon-Coles calcula "
        "el partido al instante desde el Elo congelado al 2026-06-10. La "
        "local&iacute;a real solo aplica a USA, M&eacute;xico y Canad&aacute; "
        "en el Mundial, pero puedes simular cualquier escenario.</p>"
    )
    parts.append("""
<div class="panel">
  <div>
    <select id="selA"></select> vs <select id="selB"></select>
    &nbsp;&nbsp;
    <label><input type="radio" name="loc" value="n" checked> cancha neutral</label>
    <label><input type="radio" name="loc" value="a"> local <span id="locA"></span></label>
    <label><input type="radio" name="loc" value="b"> local <span id="locB"></span></label>
  </div>
  <div id="mres"></div>
</div>
<script>
const TEAMS = """ + teams_js + """;
const P = """ + params_js + """;
const G = 10;
const FACT = [1,1,2,6,24,120,720,5040,40320,362880,3628800];
const pois = (k, lam) => Math.exp(-lam) * Math.pow(lam, k) / FACT[k];

function matchup(eloA, eloB, aLoc, bLoc) {
  const d = eloA - eloB + 100 * aLoc - 100 * bLoc;
  const ratio = Math.exp(d / P.s);
  const g = Math.pow(P.gamma, aLoc - bLoc);
  const lh = P.mu / 2 * ratio * g, la = P.mu / 2 / ratio / g;
  const mat = [];
  let tot = 0;
  for (let i = 0; i <= G; i++) {
    mat.push([]);
    for (let j = 0; j <= G; j++) {
      let p = pois(i, lh) * pois(j, la);
      if (i === 0 && j === 0) p *= Math.max(1 - lh * la * P.rho, 1e-10);
      if (i === 0 && j === 1) p *= Math.max(1 + lh * P.rho, 1e-10);
      if (i === 1 && j === 0) p *= Math.max(1 + la * P.rho, 1e-10);
      if (i === 1 && j === 1) p *= Math.max(1 - P.rho, 1e-10);
      mat[i].push(p);
      tot += p;
    }
  }
  let pw = 0, pd = 0, p3a = 0, p3b = 0;
  const flat = [];
  for (let i = 0; i <= G; i++)
    for (let j = 0; j <= G; j++) {
      const p = mat[i][j] / tot;
      if (i > j) pw += p;
      if (i === j) pd += p;
      if (i >= 3) p3a += p;
      if (j >= 3) p3b += p;
      flat.push([p, i, j]);
    }
  flat.sort((x, y) => y[0] - x[0]);
  return { lh, la, pw, pd, pl: 1 - pw - pd, p3a, p3b, top: flat.slice(0, 5) };
}

const pct = x => (x * 100).toFixed(1) + "%";

function render() {
  const a = TEAMS[+document.getElementById("selA").value];
  const b = TEAMS[+document.getElementById("selB").value];
  document.getElementById("locA").textContent = a.name;
  document.getElementById("locB").textContent = b.name;
  if (a === b) {
    document.getElementById("mres").innerHTML =
      "<p class='small'>Elige dos selecciones distintas.</p>";
    return;
  }
  const loc = document.querySelector("input[name=loc]:checked").value;
  const r = matchup(a.elo, b.elo, loc === "a" ? 1 : 0, loc === "b" ? 1 : 0);
  const seg = (cls, p) =>
    `<div class="${cls}" style="width:${(p * 100).toFixed(1)}%">` +
    (p >= 0.07 ? pct(p) : "") + "</div>";
  const top = r.top.map(t => `${t[1]}-${t[2]} (${pct(t[0])})`).join(", ");
  document.getElementById("mres").innerHTML =
    `<div class="teams" style="margin-top:12px"><span>${a.name} (Elo ${a.elo.toFixed(0)})</span>` +
    `<span class="score">marcador más probable: ${r.top[0][1]}-${r.top[0][2]}</span>` +
    `<span>${b.name} (Elo ${b.elo.toFixed(0)})</span></div>` +
    `<div class="bar">${seg("bh", r.pw)}${seg("bd", r.pd)}${seg("ba", r.pl)}</div>` +
    `<div class="small">Gana ${a.name}: <b>${pct(r.pw)}</b> &middot; ` +
    `Empate: <b>${pct(r.pd)}</b> &middot; Gana ${b.name}: <b>${pct(r.pl)}</b></div>` +
    `<div class="small">λ: ${r.lh.toFixed(2)} / ${r.la.toFixed(2)} &middot; ` +
    `P(${a.name} anota 3+): <b>${pct(r.p3a)}</b> &middot; ` +
    `P(${b.name} anota 3+): <b>${pct(r.p3b)}</b></div>` +
    `<div class="small">Top 5 marcadores: ${top}</div>`;
}

const selA = document.getElementById("selA"), selB = document.getElementById("selB");
TEAMS.forEach((t, i) => {
  selA.add(new Option(t.name, i));
  selB.add(new Option(t.name, i));
});
selA.value = TEAMS.findIndex(t => t.name === "Argentina");
selB.value = TEAMS.findIndex(t => t.name === "France");
document.querySelectorAll("#selA, #selB, input[name=loc]")
  .forEach(el => el.addEventListener("change", render));
render();
</script>
""")

    # --- candidatos al título ---
    parts.append("<h2>Probabilidades del torneo</h2>")
    parts.append("<table><tr><th>#</th><th>Equipo</th><th>Grupo</th>"
                 "<th class='num'>Elo</th><th class='num'>Avanza grupo</th>"
                 "<th class='num'>Octavos</th><th class='num'>Cuartos</th>"
                 "<th class='num'>Semis</th><th class='num'>Final</th>"
                 "<th class='num'>Campe&oacute;n</th><th style='width:25%'></th></tr>")
    max_champ = odds["p_champion"].max() or 1.0
    for i, r in odds.iterrows():
        w = r.p_champion / max_champ * 100
        parts.append(
            f"<tr><td>{i + 1}</td><td><b>{r.team}</b></td><td>{r.group}</td>"
            f"<td class='num'>{r.elo:.0f}</td>"
            f"<td class='num'>{r.p_advance_group:.1%}</td>"
            f"<td class='num'>{r.p_r16:.1%}</td><td class='num'>{r.p_qf:.1%}</td>"
            f"<td class='num'>{r.p_sf:.1%}</td><td class='num'>{r.p_final:.1%}</td>"
            f"<td class='num'><b>{r.p_champion:.1%}</b></td>"
            f"<td><div style='background:#2e7d32;height:12px;border-radius:3px;"
            f"width:{w:.1f}%'></div></td></tr>"
        )
    parts.append("</table>")

    # --- fase de grupos ---
    parts.append("<h2>Fase de grupos — los 72 partidos</h2>")
    parts.append("<p class='meta'>Probabilidades anal&iacute;ticas desde el "
                 "Elo congelado al 2026-06-10 (modelo Dixon-Coles).</p>")
    for g in GROUP_NAMES:
        sub = preds[preds["group"] == g]
        if not len(sub):
            continue
        members = ", ".join(setup.teams[i] for i in setup.groups[g])
        parts.append(f"<h3>Grupo {g} <span class='meta'>({members})</span></h3>")
        for r in sub.itertuples():
            parts.append(_match_card(
                r.home, r.away, r.p_home_win, r.p_draw, r.p_away_win,
                r.modal_score, r.p_modal_score,
                extra=f" &middot; {r.date} &middot; partido {r.match_number}",
            ))

    # --- R32: cruces modales ---
    parts.append("<h2>Dieciseisavos (R32) — cruces m&aacute;s probables</h2>")
    parts.append("<p class='meta'>Emparejamiento m&aacute;s frecuente en la "
                 "simulaci&oacute;n y probabilidad de victoria dado ese cruce. "
                 "Cada cruce es el modo de su partido; el conjunto no es un "
                 "bracket conjuntamente consistente.</p>")
    for km in [m for m in setup.ko_matches if m.stage == "r32"]:
        counts = res.r32_pairs[km.match_number]
        wins = res.r32_pair_homewins[km.match_number]
        flat = int(counts.argmax())
        hi, ai = flat // n48, flat % n48
        p_pair = counts[flat] / res.n_sims
        p_win = wins[flat] / counts[flat]
        th, ta = setup.teams[hi], setup.teams[ai]
        parts.append(
            '<div class="match">'
            f'<div class="teams"><span>{th}</span>'
            f'<span class="score">P(este cruce): {p_pair:.1%}</span>'
            f'<span>{ta}</span></div>'
            f'{_outcome_bar(p_win, 0.0, 1.0 - p_win)}'
            f'<div class="small">Si se da el cruce &mdash; gana {th}: '
            f'<b>{p_win:.1%}</b> &middot; gana {ta}: <b>{1.0 - p_win:.1%}</b> '
            f'&middot; partido {km.match_number} '
            f'({km.home_slot} vs {km.away_slot})</div></div>'
        )

    # --- rondas finales ---
    parts.append("<h2>Rondas eliminatorias — ganador m&aacute;s frecuente</h2>")
    parts.append("<table><tr><th>Ronda</th><th>#</th><th>Slots</th>"
                 "<th>Ganador m&aacute;s frecuente</th><th class='num'>P</th></tr>")
    for stage, title in [("r16", "Octavos"), ("qf", "Cuartos"),
                         ("sf", "Semifinal"), ("third", "3er puesto"),
                         ("final", "Final")]:
        for km in [m for m in setup.ko_matches if m.stage == stage]:
            counts = res.ko_winner_counts[km.match_number]
            w = int(counts.argmax())
            parts.append(
                f"<tr><td>{title}</td><td>{km.match_number}</td>"
                f"<td>{km.home_slot} vs {km.away_slot}</td>"
                f"<td><b>{setup.teams[w]}</b></td>"
                f"<td class='num'>{counts[w] / res.n_sims:.1%}</td></tr>"
            )
    parts.append("</table>")

    champ = res.reached["champion"].mean(axis=0)
    top = np.argsort(-champ)[:5]
    parts.append("<h2>Campe&oacute;n</h2><table><tr><th>Equipo</th>"
                 "<th class='num'>P(campe&oacute;n)</th></tr>")
    for i in top:
        parts.append(f"<tr><td><b>{setup.teams[i]}</b></td>"
                     f"<td class='num'>{champ[i]:.1%}</td></tr>")
    parts.append("</table>")

    parts.append("<p class='meta'>wc26sim &middot; detalles de metodolog&iacute;a "
                 "en simulation_report.md y DECISIONS.md</p></body></html>")
    return "\n".join(parts)
