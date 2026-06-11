"""Ranking de los 12 terceros y asignación de los 8 mejores al bracket (Annex C)."""
from __future__ import annotations

import sqlite3

import numpy as np

from wc26sim.config import GROUP_NAMES

# Ganadores de grupo que reciben a un tercero en R32, en orden Annex C
WINNER_SLOTS = ("A", "B", "D", "E", "G", "I", "K", "L")


def rank_thirds(
    pts: np.ndarray, gd: np.ndarray, gf: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Top-8 de los 12 terceros. Criterios: puntos, DG, GF, sorteo (sin h2h).

    pts/gd/gf: (n_sims, 12) — stats del tercero de cada grupo A..L.
    Devuelve qualified: (n_sims, 12) booleano.
    """
    jitter = rng.random(pts.shape)
    order = np.lexsort((-jitter, -gf, -gd, -pts), axis=1)  # (n,12) índices de grupo
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(12)[None].repeat(len(order), 0), axis=1)
    return ranks < 8


def build_allocation_lut(conn: sqlite3.Connection) -> np.ndarray:
    """LUT (4096, 8): máscara de grupos clasificados -> índice de grupo del
    tercero asignado a cada slot de WINNER_SLOTS. -1 en combos inválidos."""
    lut = np.full((4096, 8), -1, dtype=np.int8)
    slot_idx = {g: k for k, g in enumerate(WINNER_SLOTS)}
    for combo, winner, third in conn.execute(
        "SELECT combo, winner_group, third_group FROM third_allocation"
    ):
        mask = 0
        for g in combo:
            mask |= 1 << GROUP_NAMES.index(g)
        lut[mask, slot_idx[winner]] = GROUP_NAMES.index(third)
    return lut


def assign_thirds(qualified: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """(n_sims, 8): índice de grupo (0-11) del tercero que enfrenta cada
    ganador de WINNER_SLOTS, según Annex C."""
    masks = (qualified.astype(np.int64) << np.arange(12)[None]).sum(axis=1)
    assignment = lut[masks]
    if (assignment < 0).any():
        raise RuntimeError("Combinación de terceros sin fila en Annex C")
    return assignment
