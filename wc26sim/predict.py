"""CLI: predicción analítica de un partido aislado desde el snapshot Elo.

Uso: python -m wc26sim.predict ARG FRA [--home ARG]
Acepta código FIFA de 3 letras o nombre canónico (case-insensitive).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from wc26sim.db import get_connection
from wc26sim.model.dixon_coles import outcome_probs, score_matrices
from wc26sim.model.fit import load_params
from wc26sim.model.poisson import adjusted_elo_diff, lambdas

FIFA_CODES = {
    "ALG": "Algeria", "ARG": "Argentina", "AUS": "Australia", "AUT": "Austria",
    "BEL": "Belgium", "BIH": "Bosnia and Herzegovina", "BRA": "Brazil",
    "CAN": "Canada", "CPV": "Cape Verde", "COL": "Colombia", "CRO": "Croatia",
    "CUW": "Curaçao", "CZE": "Czech Republic", "COD": "DR Congo",
    "ECU": "Ecuador", "EGY": "Egypt", "ENG": "England", "FRA": "France",
    "GER": "Germany", "GHA": "Ghana", "HAI": "Haiti", "IRN": "Iran",
    "IRQ": "Iraq", "CIV": "Ivory Coast", "JPN": "Japan", "JOR": "Jordan",
    "MEX": "Mexico", "MAR": "Morocco", "NED": "Netherlands",
    "NZL": "New Zealand", "NOR": "Norway", "PAN": "Panama", "PAR": "Paraguay",
    "POR": "Portugal", "QAT": "Qatar", "KSA": "Saudi Arabia", "SCO": "Scotland",
    "SEN": "Senegal", "RSA": "South Africa", "KOR": "South Korea",
    "ESP": "Spain", "SWE": "Sweden", "SUI": "Switzerland", "TUN": "Tunisia",
    "TUR": "Turkey", "USA": "United States", "URU": "Uruguay",
    "UZB": "Uzbekistan",
}


def resolve_team(name: str, snapshot: dict[str, float]) -> str:
    if name.upper() in FIFA_CODES:
        return FIFA_CODES[name.upper()]
    for t in snapshot:
        if t.lower() == name.lower():
            return t
    matches = [t for t in snapshot if t.lower().startswith(name.lower())]
    if len(matches) == 1:
        return matches[0]
    sys.exit(f"Equipo no reconocido: {name!r} (usa código FIFA o nombre canónico)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Predicción de partido (snapshot Elo)")
    ap.add_argument("home")
    ap.add_argument("away")
    ap.add_argument("--home", dest="local", default=None,
                    help="equipo que juega de local real (solo USA/MEX/CAN aplica)")
    args = ap.parse_args()

    conn = get_connection()
    snapshot = dict(conn.execute("SELECT team, rating FROM elo_snapshot"))
    params = load_params(conn)
    conn.close()

    th = resolve_team(args.home, snapshot)
    ta = resolve_team(args.away, snapshot)
    local = resolve_team(args.local, snapshot) if args.local else None
    if local not in (None, th, ta):
        sys.exit(f"--home debe ser uno de los dos equipos ({th} / {ta})")

    h_loc, a_loc = local == th, local == ta
    d = adjusted_elo_diff(snapshot[th], snapshot[ta], h_loc, a_loc)
    lam_h, lam_a = lambdas(np.array([d]), params, h_loc, a_loc)
    mat = score_matrices(lam_h, lam_a, params.rho)
    pw, pd_, pl = outcome_probs(mat)[0]
    g = mat.shape[1]
    flat = mat[0].argmax()

    print(f"\n{th} (Elo {snapshot[th]:.0f}) vs {ta} (Elo {snapshot[ta]:.0f})"
          + (f" — local: {local}" if local else " — cancha neutral"))
    print(f"  lambda: {lam_h[0]:.2f} / {lam_a[0]:.2f}")
    print(f"  P({th} gana)  = {pw:.1%}")
    print(f"  P(empate)     = {pd_:.1%}")
    print(f"  P({ta} gana)  = {pl:.1%}")
    print(f"  Marcador modal: {flat // g}-{flat % g} (p={mat[0].max():.1%})")
    top5 = np.argsort(mat[0].ravel())[::-1][:5]
    print("  Top 5 marcadores:", ", ".join(
        f"{i // g}-{i % g} ({mat[0].ravel()[i]:.1%})" for i in top5
    ))


if __name__ == "__main__":
    main()
