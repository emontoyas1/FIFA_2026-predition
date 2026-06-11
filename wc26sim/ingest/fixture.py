"""Parseo del fixture 2026 desde Wikipedia: grupos, calendario, bracket y Annex C.

Slots del knockout:
    grupo:  nombre canónico del equipo
    R32:    '1A' (ganador), '2A' (segundo), '3:ABCDF' (tercero de uno de esos grupos)
    R16+:   'W74' (ganador del partido 74), 'L101' (perdedor, partido por 3er puesto)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

from wc26sim.config import DATA_RAW, GROUP_NAMES

MEXICO_CITIES = {"Mexico City", "Zapopan", "Guadalupe"}
CANADA_CITIES = {"Toronto", "Vancouver"}

STAGE_SECTIONS = [
    ("Round_of_32", "r32"),
    ("Round_of_16", "r16"),
    ("Quarterfinals", "qf"),
    ("Semifinals", "sf"),
    ("Match_for_third_place", "third"),
    ("Final", "final"),
]


@dataclass(frozen=True)
class FixtureMatch:
    match_number: int
    date: str
    stage: str
    group_name: str | None
    home_slot: str
    away_slot: str
    venue: str
    city: str
    venue_country: str


def _load_soup(filename: str) -> BeautifulSoup:
    html = (DATA_RAW / filename).read_text(encoding="utf-8")
    return BeautifulSoup(html, "lxml")


def _section_footballboxes(soup: BeautifulSoup, section_id: str) -> list[Tag]:
    heading = soup.find(id=section_id)
    if heading is None:
        raise ValueError(f"Sección no encontrada en Wikipedia: {section_id}")
    boxes: list[Tag] = []
    for sib in heading.parent.find_next_siblings():
        if sib.name == "div" and sib.find(["h2", "h3"]):
            break
        if sib.name == "div" and "footballbox" in (sib.get("class") or []):
            boxes.append(sib)
    return boxes


def _normalize_slot(text: str) -> str:
    text = text.strip()
    m = re.match(r"^Winner Group ([A-L])$", text)
    if m:
        return f"1{m.group(1)}"
    m = re.match(r"^Runners?-up Group ([A-L])$", text)
    if m:
        return f"2{m.group(1)}"
    m = re.match(r"^3rd Group ([A-L](?:/[A-L])+)$", text)
    if m:
        return "3:" + "".join(m.group(1).split("/"))
    m = re.match(r"^Winners? Match (\d+)$", text)
    if m:
        return f"W{m.group(1)}"
    m = re.match(r"^Losers? Match (\d+)$", text)
    if m:
        return f"L{m.group(1)}"
    return text  # nombre de equipo (fase de grupos)


def _city_to_country(city: str) -> str:
    if city in MEXICO_CITIES:
        return "Mexico"
    if city in CANADA_CITIES:
        return "Canada"
    return "United States"


def _parse_footballbox(box: Tag, stage: str, group_name: str | None) -> FixtureMatch:
    date_tag = box.select_one(".bday")
    home = box.select_one("th.fhome")
    away = box.select_one("th.faway")
    score = box.select_one("th.fscore")
    location = box.select_one(".fright [itemprop='location']")
    if not all([date_tag, home, away, score, location]):
        raise ValueError(f"footballbox incompleto: {box.get_text(' ', strip=True)[:120]}")

    m = re.search(r"Match (\d+)", score.get_text(" ", strip=True))
    if not m:
        raise ValueError(f"Sin número de partido: {score.get_text(strip=True)}")

    loc_parts = [s.strip() for s in location.get_text(" ", strip=True).rsplit(",", 1)]
    venue, city = (loc_parts[0], loc_parts[1]) if len(loc_parts) == 2 else (loc_parts[0], "")

    return FixtureMatch(
        match_number=int(m.group(1)),
        date=date_tag.get_text(strip=True),
        stage=stage,
        group_name=group_name,
        home_slot=_normalize_slot(home.get_text(" ", strip=True)),
        away_slot=_normalize_slot(away.get_text(" ", strip=True)),
        venue=venue,
        city=city,
        venue_country=_city_to_country(city),
    )


def parse_groups(soup: BeautifulSoup | None = None) -> dict[str, list[str]]:
    """Composición de los 12 grupos desde las tablas de posiciones."""
    soup = soup or _load_soup("wiki_wc2026.html")
    groups: dict[str, list[str]] = {}
    for g in GROUP_NAMES:
        heading = soup.find(id=f"Group_{g}")
        if heading is None:
            raise ValueError(f"Grupo {g} no encontrado")
        table = heading.parent.find_next_sibling("table")
        while table is not None and "wikitable" not in (table.get("class") or []):
            table = table.find_next_sibling("table")
        if table is None:
            raise ValueError(f"Tabla de posiciones del grupo {g} no encontrada")
        teams: list[str] = []
        for row in table.find_all("tr")[1:]:
            cell = row.find("th") or row.find("td")
            link = row.find("a", href=re.compile(r"national_(football|soccer)_team"))
            if link:
                teams.append(link.get_text(strip=True))
        if len(teams) != 4:
            raise ValueError(f"Grupo {g}: se esperaban 4 equipos, hay {len(teams)}: {teams}")
        groups[g] = teams
    return groups


def parse_fixture(soup: BeautifulSoup | None = None) -> list[FixtureMatch]:
    """Los 104 partidos del torneo, ordenados por número de partido."""
    soup = soup or _load_soup("wiki_wc2026.html")
    matches: list[FixtureMatch] = []
    for g in GROUP_NAMES:
        for box in _section_footballboxes(soup, f"Group_{g}"):
            matches.append(_parse_footballbox(box, "group", g))
    for section_id, stage in STAGE_SECTIONS:
        for box in _section_footballboxes(soup, section_id):
            matches.append(_parse_footballbox(box, stage, None))
    matches.sort(key=lambda m: m.match_number)
    return matches


def parse_third_allocation(soup: BeautifulSoup | None = None) -> list[tuple[str, str, str]]:
    """Annex C: las 495 combinaciones de terceros clasificados → asignación al bracket.

    Devuelve tuplas (combo, winner_group, third_group), donde combo son los 8
    grupos cuyos terceros clasifican, ordenados alfabéticamente ('ABCDEFGH').
    """
    soup = soup or _load_soup("wiki_wc2026_knockout.html")
    heading = soup.find(id="Combinations_of_matches_in_the_round_of_32")
    if heading is None:
        raise ValueError("Tabla Annex C no encontrada en el artículo de knockout")
    table = heading.parent.find_next("table", class_="wikitable")
    header_cells = table.find("tr").find_all("th")
    winner_cols: list[str] = []
    for th in header_cells:
        m = re.search(r"1([A-L])", th.get_text(" ", strip=True))
        if m:
            winner_cols.append(m.group(1))
    if len(winner_cols) != 8:
        raise ValueError(f"Encabezado Annex C inesperado: {winner_cols}")

    rows: list[tuple[str, str, str]] = []
    for tr in table.find_all("tr")[1:]:
        tds = [c.get_text(strip=True) for c in tr.find_all("td")]
        if len(tds) < 20:
            continue
        combo = "".join(sorted(c for c in tds[:12] if re.fullmatch(r"[A-L]", c)))
        assignments = [c[1] for c in tds[12:] if re.fullmatch(r"3[A-L]", c)]
        if len(combo) != 8 or len(assignments) != 8:
            raise ValueError(f"Fila Annex C malformada: combo={combo!r}, asign={assignments}")
        for winner, third in zip(winner_cols, assignments):
            rows.append((combo, winner, third))
    n_combos = len({r[0] for r in rows})
    if n_combos != 495:
        raise ValueError(f"Annex C: se esperaban 495 combinaciones, hay {n_combos}")
    return rows
