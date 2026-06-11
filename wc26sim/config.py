"""Configuración central: rutas, URLs, constantes del modelo y splits temporales."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DB_PATH = DATA_PROCESSED / "wc26.sqlite"
OUTPUT_DIR = PROJECT_ROOT / "output"

SOURCES: dict[str, str] = {
    "results.csv": "https://raw.githubusercontent.com/martj42/international_results/master/results.csv",
    "eloratings_world.tsv": "https://www.eloratings.net/World.tsv",
    "eloratings_teams.tsv": "https://www.eloratings.net/en.teams.tsv",
    "wiki_wc2026.html": "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup",
    "wiki_wc2026_knockout.html": "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_knockout_stage",
    "wiki_wc2026_squads.html": "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_squads",
}

# --- Elo (convenciones eloratings.net) ---
ELO_INITIAL = 1500.0
ELO_HOME_BONUS = 100.0
ELO_SCALE = 400.0

K_WORLD_CUP = 60
K_CONTINENTAL_FINAL = 50
K_QUALIFIER = 40
K_OTHER = 30
K_FRIENDLY = 20

CONTINENTAL_FINALS = {
    "Copa América",
    "African Cup of Nations",
    "UEFA Euro",
    "AFC Asian Cup",
    "CONCACAF Championship",
    "Gold Cup",
    "Oceania Nations Cup",
    "Confederations Cup",
}

# --- Splits temporales (anti-overfitting, no negociable) ---
BURN_IN_START = "1970-01-01"
TUNING_START = "2000-01-01"
TUNING_END = "2017-12-31"
INTERNAL_VALIDATION = "FIFA World Cup 2018"  # WC2018: validación interna iterable
FINAL_TEST_TOURNAMENTS = ("FIFA World Cup 2022", "UEFA Euro 2024")
SNAPSHOT_DATE = "2026-06-10"

# --- Torneo 2026 ---
HOSTS = ("United States", "Mexico", "Canada")
N_TEAMS = 48
N_GROUPS = 12
N_GROUP_MATCHES = 72
N_TOTAL_MATCHES = 104
GROUP_NAMES = tuple("ABCDEFGHIJKL")

# --- Simulación ---
DEFAULT_RUNS = 100_000
DEFAULT_SEED = 42
MAX_GOALS = 10           # matriz de marcadores 0..10 por lado
K_SIM = 60               # re-rating dinámico dentro del torneo simulado
ET_LAMBDA_FACTOR = 30.0 / 90.0   # prórroga: tasa proporcional a 30 min
PENALTY_ELO_SHIFT = 0.05         # ±5 p.p. máximo por diferencia de Elo
