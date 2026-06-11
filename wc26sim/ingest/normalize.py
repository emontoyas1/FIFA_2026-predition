"""Normalización de nombres de equipos entre fuentes.

Canónico = convención de martj42 (results.csv), que cubre histórico y fixture.
Wikipedia 2026 coincide 1:1 con martj42 (verificado en fase 0); eloratings.net
difiere en unos pocos nombres. `canonicalize` devuelve el nombre tal cual si
no hay regla: solo se mapean los conflictos conocidos.
"""
from __future__ import annotations

import csv
from pathlib import Path

from wc26sim.config import DATA_PROCESSED

# (alias, fuente) -> canónico. Solo conflictos reales entre fuentes.
EXPLICIT_MAPPING: dict[tuple[str, str], str] = {
    ("Czechia", "eloratings"): "Czech Republic",
    ("USA", "eloratings"): "United States",
    ("Bosnia & Herzegovina", "eloratings"): "Bosnia and Herzegovina",
    ("Bosnia/Herzegovina", "eloratings"): "Bosnia and Herzegovina",
    ("Korea Republic", "fifa"): "South Korea",
    ("Korea DPR", "fifa"): "North Korea",
    ("IR Iran", "fifa"): "Iran",
    ("Côte d'Ivoire", "fifa"): "Ivory Coast",
    ("Türkiye", "fifa"): "Turkey",
    ("USA", "fifa"): "United States",
    ("Cabo Verde", "fifa"): "Cape Verde",
    ("Czechia", "wikipedia"): "Czech Republic",
    ("Türkiye", "wikipedia"): "Turkey",
    ("Côte d'Ivoire", "wikipedia"): "Ivory Coast",
}


def canonicalize(name: str, source: str) -> str:
    return EXPLICIT_MAPPING.get((name.strip(), source), name.strip())


def export_mapping_csv(path: Path | None = None) -> Path:
    path = path or DATA_PROCESSED / "team_mapping.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["alias", "source", "canonical"])
        for (alias, source), canonical in sorted(EXPLICIT_MAPPING.items()):
            writer.writerow([alias, source, canonical])
    return path


def load_eloratings_names(teams_tsv: Path) -> dict[str, str]:
    """Código eloratings (2 letras) -> nombre canónico."""
    mapping: dict[str, str] = {}
    for line in teams_tsv.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and not parts[0].endswith("_loc"):
            mapping[parts[0]] = canonicalize(parts[1], "eloratings")
    return mapping
