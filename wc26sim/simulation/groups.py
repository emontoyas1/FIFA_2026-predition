"""Ranking de grupos con tiebreakers FIFA, vectorizado sobre todas las simulaciones.

Orden FIFA: a) puntos, b) diferencia de gol, c) goles a favor; si persiste el
empate, los mismos criterios SOLO entre los equipos empatados (mini-tabla),
con dos niveles de refinamiento; fair play no se simula -> sorteo (jitter
aleatorio). Ver DECISIONS.md.

Representación por grupo: tensores (n_sims, 4, 4) donde
    P[s, i, j] = puntos que i obtuvo contra j (3/1/0; 0 en la diagonal)
    G[s, i, j] = goles que i marcó contra j
"""
from __future__ import annotations

import numpy as np


def points_tensor(goals: np.ndarray) -> np.ndarray:
    """P a partir de G: 3 por victoria, 1 por empate (diagonal en 0)."""
    n, t, _ = goals.shape
    scored = goals
    conceded = np.swapaxes(goals, 1, 2)
    pts = np.where(scored > conceded, 3, np.where(scored == conceded, 1, 0))
    played = np.ones((t, t), dtype=bool) & ~np.eye(t, dtype=bool)
    return (pts * played[None]).astype(np.int32)


def _mini_table(P: np.ndarray, G: np.ndarray, tied: np.ndarray) -> tuple[np.ndarray, ...]:
    """Stats restringidas a los rivales empatados: tied[s,i,j]=1 si i y j comparten clave."""
    mpts = (P * tied).sum(axis=2)
    mgf = (G * tied).sum(axis=2)
    mga = (np.swapaxes(G, 1, 2) * tied).sum(axis=2)
    return mpts, mgf - mga, mgf


def _tied_mask(keys: list[np.ndarray]) -> np.ndarray:
    """(n,t,t) booleano: i y j (i≠j) empatados en TODAS las claves dadas."""
    eq = np.ones((keys[0].shape[0], keys[0].shape[1], keys[0].shape[1]), dtype=bool)
    for k in keys:
        eq &= k[:, :, None] == k[:, None, :]
    t = keys[0].shape[1]
    eq &= ~np.eye(t, dtype=bool)[None]
    return eq


def rank_group(
    goals: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Posiciones del grupo para cada simulación.

    goals: (n_sims, 4, 4) goles de i contra j.
    Devuelve (order, pts, gd, gf): order[s, k] = índice local del k-ésimo
    clasificado (0=primero); stats por equipo para el ranking de terceros.
    """
    P = points_tensor(goals)
    pts = P.sum(axis=2)
    gf = goals.sum(axis=2)
    ga = np.swapaxes(goals, 1, 2).sum(axis=2)
    gd = gf - ga

    tied1 = _tied_mask([pts, gd, gf])
    m1pts, m1gd, m1gf = _mini_table(P, goals, tied1)

    tied2 = _tied_mask([pts, gd, gf, m1pts, m1gd, m1gf])
    m2pts, m2gd, m2gf = _mini_table(P, goals, tied2)

    jitter = rng.random(pts.shape)
    # lexsort: última clave = más significativa; orden descendente vía negación
    order = np.lexsort(
        (-jitter, -m2gf, -m2gd, -m2pts, -m1gf, -m1gd, -m1pts, -gf, -gd, -pts), axis=1
    )
    return order, pts, gd, gf
