"""Orquestador Monte Carlo: torneo completo vectorizado, ronda a ronda."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field

import numpy as np

from wc26sim.config import (
    DEFAULT_RUNS,
    DEFAULT_SEED,
    ET_LAMBDA_FACTOR,
    GROUP_NAMES,
    PENALTY_ELO_SHIFT,
)
from wc26sim.model.fit import load_params
from wc26sim.model.poisson import ScoreParams
from wc26sim.simulation.engine import sample_scores, simulate_match, update_elo
from wc26sim.simulation.groups import rank_group
from wc26sim.simulation.thirds import WINNER_SLOTS, assign_thirds, build_allocation_lut, rank_thirds

KO_STAGES = ("r32", "r16", "qf", "sf", "third", "final")
ROUNDS = ("r32", "r16", "qf", "sf", "final", "champion")


@dataclass(frozen=True)
class GroupMatch:
    match_number: int
    group: str
    home_idx: int
    away_idx: int
    home_local: bool
    away_local: bool


@dataclass(frozen=True)
class KnockoutMatch:
    match_number: int
    stage: str
    home_slot: str
    away_slot: str
    venue_country: str


@dataclass
class TournamentSetup:
    teams: list[str]
    team_idx: dict[str, int]
    groups: dict[str, list[int]]
    group_matches: list[GroupMatch]
    ko_matches: list[KnockoutMatch]
    allocation_lut: np.ndarray
    snapshot_elo: np.ndarray
    params: ScoreParams
    host_idx: dict[str, int]


@dataclass
class SimResult:
    n_sims: int
    teams: list[str]
    reached: dict[str, np.ndarray]            # ronda -> (n_sims, 48) bool
    r32_pairs: dict[int, np.ndarray]          # match_number -> counts (48*48,)
    r32_pair_homewins: dict[int, np.ndarray]  # match_number -> wins del 1er slot (48*48,)
    ko_winner_counts: dict[int, np.ndarray]   # match_number -> counts (48,)
    third_place_counts: np.ndarray = field(default=None)


def load_setup(conn: sqlite3.Connection) -> TournamentSetup:
    fixture = conn.execute(
        "SELECT match_number, date, stage, group_name, home_slot, away_slot, venue_country "
        "FROM fixture ORDER BY date, match_number"
    ).fetchall()
    group_rows = [r for r in fixture if r[2] == "group"]
    teams = sorted({r[4] for r in group_rows} | {r[5] for r in group_rows})
    team_idx = {t: i for i, t in enumerate(teams)}

    groups: dict[str, list[int]] = {g: [] for g in GROUP_NAMES}
    group_matches: list[GroupMatch] = []
    for mn, _date, _stage, gname, home, away, vc in group_rows:
        h, a = team_idx[home], team_idx[away]
        for t in (h, a):
            if t not in groups[gname]:
                groups[gname].append(t)
        group_matches.append(GroupMatch(mn, gname, h, a, home == vc, away == vc))

    ko_matches = [
        KnockoutMatch(r[0], r[2], r[4], r[5], r[6]) for r in fixture if r[2] != "group"
    ]
    ko_matches.sort(key=lambda m: (KO_STAGES.index(m.stage), m.match_number))

    snapshot = dict(conn.execute("SELECT team, rating FROM elo_snapshot"))
    snapshot_elo = np.array([snapshot[t] for t in teams])
    host_idx = {c: team_idx[c] for c in ("United States", "Mexico", "Canada")}
    return TournamentSetup(
        teams=teams,
        team_idx=team_idx,
        groups={g: members for g, members in groups.items()},
        group_matches=group_matches,
        ko_matches=ko_matches,
        allocation_lut=build_allocation_lut(conn),
        snapshot_elo=snapshot_elo,
        params=load_params(conn),
        host_idx=host_idx,
    )


def _simulate_ko_match(
    elo: np.ndarray,
    home: np.ndarray,
    away: np.ndarray,
    venue_country: str,
    setup: TournamentSetup,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """(winner_idx, loser_idx) por simulación: 90' -> prórroga -> penales."""
    n = elo.shape[0]
    host = setup.host_idx[venue_country]
    home_local = home == host
    away_local = away == host

    hs, as_ = simulate_match(elo, home, away, home_local, away_local, setup.params, rng)
    draw = hs == as_
    eh, ea = simulate_match(
        elo, home, away, home_local, away_local, setup.params, rng, et_factor=ET_LAMBDA_FACTOR
    )
    hs = hs + np.where(draw, eh, 0)
    as_ = as_ + np.where(draw, ea, 0)

    # penales: 50/50 con ajuste leve por Elo (satura en ±5 p.p. a ±200 de diferencia)
    still = hs == as_
    rows = np.arange(n)
    d = elo[rows, home] - elo[rows, away]
    p_home = 0.5 + np.clip(d * (PENALTY_ELO_SHIFT / 200.0), -PENALTY_ELO_SHIFT, PENALTY_ELO_SHIFT)
    pen_home_wins = rng.random(n) < p_home

    home_wins = np.where(still, pen_home_wins, hs > as_)
    update_elo(elo, home, away, hs, as_, home_local, away_local)
    winner = np.where(home_wins, home, away)
    loser = np.where(home_wins, away, home)
    return winner, loser


def run_tournament(
    setup: TournamentSetup,
    n_sims: int = DEFAULT_RUNS,
    seed: int = DEFAULT_SEED,
    actuals: dict[int, tuple[int, int, str | None]] | None = None,
    initial_elo: np.ndarray | None = None,
) -> SimResult:
    """Simula el torneo completo. `actuals` fija resultados reales por número
    de partido (hs, as, decided_by) — modo live."""
    rng = np.random.default_rng(seed)
    actuals = actuals or {}
    base_elo = initial_elo if initial_elo is not None else setup.snapshot_elo
    elo = np.tile(base_elo, (n_sims, 1))
    n48 = len(setup.teams)

    # --- fase de grupos ---
    goals = {g: np.zeros((n_sims, 4, 4), dtype=np.int8) for g in GROUP_NAMES}
    local_pos = {
        g: {team: k for k, team in enumerate(members)} for g, members in setup.groups.items()
    }
    for gm in setup.group_matches:
        if gm.match_number in actuals:
            ahs, aas, _ = actuals[gm.match_number]
            hs = np.full(n_sims, ahs, dtype=np.int32)
            as_ = np.full(n_sims, aas, dtype=np.int32)
        else:
            hs, as_ = simulate_match(
                elo, gm.home_idx, gm.away_idx, gm.home_local, gm.away_local, setup.params, rng
            )
        i = local_pos[gm.group][gm.home_idx]
        j = local_pos[gm.group][gm.away_idx]
        goals[gm.group][:, i, j] = hs
        goals[gm.group][:, j, i] = as_
        update_elo(elo, gm.home_idx, gm.away_idx, hs, as_, gm.home_local, gm.away_local)

    # --- clasificación ---
    firsts: dict[str, np.ndarray] = {}
    seconds: dict[str, np.ndarray] = {}
    third_team = np.zeros((n_sims, 12), dtype=np.int64)
    third_pts = np.zeros((n_sims, 12), dtype=np.int32)
    third_gd = np.zeros((n_sims, 12), dtype=np.int32)
    third_gf = np.zeros((n_sims, 12), dtype=np.int32)
    for k, g in enumerate(GROUP_NAMES):
        members = np.array(setup.groups[g])
        order, pts, gd, gf = rank_group(goals[g].astype(np.int32), rng)
        firsts[g] = members[order[:, 0]]
        seconds[g] = members[order[:, 1]]
        third_local = order[:, 2]
        rows = np.arange(n_sims)
        third_team[:, k] = members[third_local]
        third_pts[:, k] = pts[rows, third_local]
        third_gd[:, k] = gd[rows, third_local]
        third_gf[:, k] = gf[rows, third_local]

    qualified = rank_thirds(third_pts, third_gd, third_gf, rng)
    assigned = assign_thirds(qualified, setup.allocation_lut)  # (n, 8) idx de grupo
    rows = np.arange(n_sims)
    third_for_slot = {
        w: third_team[rows, assigned[:, k]] for k, w in enumerate(WINNER_SLOTS)
    }

    reached = {r: np.zeros((n_sims, n48), dtype=bool) for r in ROUNDS}
    advancing = list(firsts.values()) + list(seconds.values()) + [
        third_team[rows, np.where(qualified)[1].reshape(n_sims, 8)[:, k]]
        for k in range(8)
    ]
    for arr in advancing:
        reached["r32"][rows, arr] = True

    # --- knockout ---
    winners: dict[int, np.ndarray] = {}
    losers: dict[int, np.ndarray] = {}
    r32_pairs: dict[int, np.ndarray] = {}
    r32_pair_homewins: dict[int, np.ndarray] = {}
    ko_winner_counts: dict[int, np.ndarray] = {}
    third_place_counts = np.zeros(n48, dtype=np.int64)
    stage_to_round = {"r32": "r16", "r16": "qf", "qf": "sf", "sf": "final"}

    def resolve(slot: str, winner_group_hint: str | None) -> np.ndarray:
        m = re.fullmatch(r"([12])([A-L])", slot)
        if m:
            return (firsts if m.group(1) == "1" else seconds)[m.group(2)]
        if slot.startswith("3:"):
            return third_for_slot[winner_group_hint]
        m = re.fullmatch(r"W(\d+)", slot)
        if m:
            return winners[int(m.group(1))]
        m = re.fullmatch(r"L(\d+)", slot)
        if m:
            return losers[int(m.group(1))]
        raise ValueError(f"Slot desconocido: {slot}")

    for km in setup.ko_matches:
        hint = km.home_slot[1] if km.home_slot.startswith("1") else None
        home = resolve(km.home_slot, None)
        away = resolve(km.away_slot, hint)
        if km.stage == "r32":
            r32_pairs[km.match_number] = np.bincount(home * n48 + away, minlength=n48 * n48)

        if km.match_number in actuals:
            ahs, aas, decided = actuals[km.match_number]
            hs = np.full(n_sims, ahs, dtype=np.int32)
            as_ = np.full(n_sims, aas, dtype=np.int32)
            host = setup.host_idx[km.venue_country]
            update_elo(elo, home, away, hs, as_, home == host, away == host)
            if ahs == aas:
                if decided is None:
                    raise ValueError(f"Partido {km.match_number}: empate sin penalty_winner")
                w_idx = setup.team_idx[decided]
                win = np.full(n_sims, w_idx)
                lose = np.where(home == w_idx, away, home)
            else:
                win = home if ahs > aas else away
                lose = away if ahs > aas else home
            winners[km.match_number], losers[km.match_number] = win, lose
        else:
            winners[km.match_number], losers[km.match_number] = _simulate_ko_match(
                elo, home, away, km.venue_country, setup, rng
            )

        win = winners[km.match_number]
        ko_winner_counts[km.match_number] = np.bincount(win, minlength=n48)
        if km.stage == "r32":
            r32_pair_homewins[km.match_number] = np.bincount(
                home * n48 + away, weights=(win == home).astype(float), minlength=n48 * n48
            )
        if km.stage in stage_to_round:
            reached[stage_to_round[km.stage]][rows, win] = True
        elif km.stage == "third":
            third_place_counts = np.bincount(win, minlength=n48)
        elif km.stage == "final":
            reached["champion"][rows, win] = True

    return SimResult(
        n_sims=n_sims,
        teams=setup.teams,
        reached=reached,
        r32_pairs=r32_pairs,
        r32_pair_homewins=r32_pair_homewins,
        ko_winner_counts=ko_winner_counts,
        third_place_counts=third_place_counts,
    )
