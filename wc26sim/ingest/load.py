"""Carga de datos crudos a SQLite: histórico, fixture, Annex C y Elo externo."""
from __future__ import annotations

import csv
import sqlite3

from wc26sim.config import (
    BURN_IN_START,
    CONTINENTAL_FINALS,
    DATA_RAW,
    K_CONTINENTAL_FINAL,
    K_FRIENDLY,
    K_OTHER,
    K_QUALIFIER,
    K_WORLD_CUP,
    N_TOTAL_MATCHES,
    SNAPSHOT_DATE,
)
from wc26sim.db import get_connection, init_schema
from wc26sim.ingest.fixture import parse_fixture, parse_groups, parse_third_allocation
from wc26sim.ingest.normalize import (
    EXPLICIT_MAPPING,
    canonicalize,
    export_mapping_csv,
    load_eloratings_names,
)


def k_factor_for(tournament: str) -> int:
    if tournament == "FIFA World Cup":
        return K_WORLD_CUP
    if tournament in CONTINENTAL_FINALS:
        return K_CONTINENTAL_FINAL
    if "qualification" in tournament.lower():
        return K_QUALIFIER
    if tournament == "Friendly":
        return K_FRIENDLY
    return K_OTHER


def load_matches(conn: sqlite3.Connection) -> int:
    """Histórico martj42 desde 1970, excluyendo filas sin marcador (fixture 2026)."""
    rows: list[tuple] = []
    with open(DATA_RAW / "results.csv", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["date"] < BURN_IN_START or row["date"] > SNAPSHOT_DATE:
                continue
            if row["home_score"] in ("NA", "") or row["away_score"] in ("NA", ""):
                continue
            rows.append(
                (
                    i,
                    row["date"],
                    canonicalize(row["home_team"], "martj42"),
                    canonicalize(row["away_team"], "martj42"),
                    int(row["home_score"]),
                    int(row["away_score"]),
                    row["tournament"],
                    row["city"],
                    row["country"],
                    1 if row["neutral"] == "TRUE" else 0,
                    k_factor_for(row["tournament"]),
                )
            )
    conn.execute("DELETE FROM matches")
    conn.executemany("INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def load_fixture(conn: sqlite3.Connection) -> int:
    matches = parse_fixture()
    if len(matches) != N_TOTAL_MATCHES:
        raise ValueError(f"Fixture incompleto: {len(matches)} partidos")
    conn.execute("DELETE FROM fixture")
    conn.executemany(
        "INSERT INTO fixture VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (
                m.match_number,
                m.date,
                m.stage,
                m.group_name,
                canonicalize(m.home_slot, "wikipedia"),
                canonicalize(m.away_slot, "wikipedia"),
                m.venue,
                m.city,
                m.venue_country,
            )
            for m in matches
        ],
    )
    return len(matches)


def load_third_allocation(conn: sqlite3.Connection) -> int:
    rows = parse_third_allocation()
    conn.execute("DELETE FROM third_allocation")
    conn.executemany("INSERT INTO third_allocation VALUES (?,?,?)", rows)
    return len(rows)


def load_external_elo(conn: sqlite3.Connection) -> int:
    """Snapshot eloratings.net (columna 4 del TSV = rating actual). Solo validación."""
    code_to_name = load_eloratings_names(DATA_RAW / "eloratings_teams.tsv")
    rows: list[tuple] = []
    for line in (DATA_RAW / "eloratings_world.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        code, rating = parts[2], parts[3]
        name = code_to_name.get(code)
        if name and rating.lstrip("-").isdigit():
            rows.append((name, float(rating), "eloratings.net", SNAPSHOT_DATE))
    conn.execute("DELETE FROM external_elo")
    conn.executemany("INSERT INTO external_elo VALUES (?,?,?,?)", rows)
    return len(rows)


def load_team_mapping(conn: sqlite3.Connection) -> int:
    conn.execute("DELETE FROM team_mapping")
    conn.executemany(
        "INSERT INTO team_mapping VALUES (?,?,?)",
        [(alias, source, canonical) for (alias, source), canonical in EXPLICIT_MAPPING.items()],
    )
    export_mapping_csv()
    return len(EXPLICIT_MAPPING)


def run_ingest() -> dict[str, int]:
    conn = get_connection()
    init_schema(conn)
    counts = {
        "matches": load_matches(conn),
        "fixture": load_fixture(conn),
        "third_allocation": load_third_allocation(conn),
        "external_elo": load_external_elo(conn),
        "team_mapping": load_team_mapping(conn),
    }
    conn.commit()
    conn.close()
    return counts


if __name__ == "__main__":
    for table, n in run_ingest().items():
        print(f"{table}: {n} filas")
