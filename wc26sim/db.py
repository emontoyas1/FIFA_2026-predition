"""Conexión SQLite y creación del esquema."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from wc26sim.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY,
    date TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    home_score INTEGER NOT NULL,
    away_score INTEGER NOT NULL,
    tournament TEXT NOT NULL,
    city TEXT,
    country TEXT,
    neutral INTEGER NOT NULL,
    k_factor INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_matches_date ON matches(date);

CREATE TABLE IF NOT EXISTS team_mapping (
    alias TEXT NOT NULL,
    source TEXT NOT NULL,
    canonical TEXT NOT NULL,
    PRIMARY KEY (alias, source)
);

CREATE TABLE IF NOT EXISTS elo_history (
    match_id INTEGER NOT NULL REFERENCES matches(id),
    team TEXT NOT NULL,
    rating_pre REAL NOT NULL,
    rating_post REAL NOT NULL,
    PRIMARY KEY (match_id, team)
);

CREATE TABLE IF NOT EXISTS elo_snapshot (
    team TEXT PRIMARY KEY,
    rating REAL NOT NULL,
    snapshot_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS external_elo (
    team TEXT PRIMARY KEY,
    rating REAL NOT NULL,
    source TEXT NOT NULL,
    snapshot_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fixture (
    match_number INTEGER PRIMARY KEY,
    date TEXT,
    stage TEXT NOT NULL,
    group_name TEXT,
    home_slot TEXT NOT NULL,
    away_slot TEXT NOT NULL,
    venue TEXT,
    city TEXT,
    venue_country TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_params (
    name TEXT PRIMARY KEY,
    value REAL NOT NULL,
    fitted_on TEXT NOT NULL,
    fit_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS actual_results (
    match_number INTEGER PRIMARY KEY REFERENCES fixture(match_number),
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    home_score INTEGER NOT NULL,
    away_score INTEGER NOT NULL,
    decided_by TEXT NOT NULL DEFAULT '90',
    penalty_winner TEXT
);

CREATE TABLE IF NOT EXISTS third_allocation (
    combo TEXT NOT NULL,        -- grupos clasificados ordenados, p.ej. 'ABCDEFGH'
    winner_group TEXT NOT NULL, -- ganador de grupo que recibe al tercero (A,B,D,E,G,I,K,L)
    third_group TEXT NOT NULL,  -- grupo del tercero asignado
    PRIMARY KEY (combo, winner_group)
);
"""


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()
