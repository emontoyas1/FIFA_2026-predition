# wc26sim — Simulador del Mundial FIFA 2026

Pipeline completo: ingesta de datos → Elo propio → modelo de marcador
Poisson/Dixon-Coles → Monte Carlo (100,000 corridas) → reportes, con modo
live para re-simular durante el torneo.

## Instalación

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows
```

Python 3.12. Dependencias fijadas en `requirements.txt`.

## Construcción de la base (una vez)

```bash
python -m wc26sim.ingest.download     # descarga con caché a data/raw/
python -c "from wc26sim.ingest.load import run_ingest; run_ingest()"
python -c "from wc26sim.ratings.elo import replay_all, persist; from wc26sim.db import get_connection; c=get_connection(); persist(c, replay_all(c)); c.close()"
```

(El repositorio ya incluye `data/processed/wc26.sqlite` construido; estos
pasos solo se necesitan para regenerar desde cero.)

## Uso

```bash
# Simulación completa + 4 entregables en output/
python -m wc26sim.simulate --runs 100000 --seed 42

# Predicción de un partido aislado (código FIFA o nombre)
python -m wc26sim.predict ARG FRA
python -m wc26sim.predict USA MEX --home USA

# Modo live: fija resultados reales y re-simula el resto
python -m wc26sim.update --actuals data/actual_results.csv
```

Formato de `actual_results.csv`:

```csv
match_number,home_team,away_team,home_score,away_score,decided_by,penalty_winner
1,Mexico,South Africa,2,1,90,
77,France,Sweden,1,1,pens,France
```

## Entregables (`output/`)

| Archivo | Contenido |
|---|---|
| `predictions_group_stage.csv` | 72 partidos de grupos: prob V/E/D, marcador modal, distribución de goles |
| `tournament_odds.csv` | Por equipo: P(avanzar de grupo / R16 / QF / SF / final / campeón) |
| `most_likely_bracket.md` | Cruces modales de R32 con probabilidades condicionales + rondas siguientes |
| `simulation_report.md` | Metodología, test final, calibración, top 10, limitaciones |
| `reliability_plot.png` | Curva de calibración del modelo |

## Arquitectura

```
wc26sim/
├── config.py          constantes, rutas, seeds
├── db.py              esquema SQLite (data/processed/wc26.sqlite)
├── ingest/            descarga con caché, normalización de nombres, fixture,
│                      tabla Annex C (terceros), carga a BD
├── ratings/           motor Elo (convenciones eloratings.net) + validación
├── model/             Poisson→λ, corrección Dixon-Coles, MLE, evaluación
├── simulation/        Monte Carlo vectorizado: grupos (tiebreakers FIFA),
│                      terceros (Annex C), eliminatorias, orquestador
├── report/            generación de entregables + reliability plot
├── simulate.py        CLI principal
├── predict.py         CLI partido aislado
└── update.py          CLI modo live
```

**Fuentes de datos:** histórico de partidos de martj42/international_results
(GitHub), Elo externo de eloratings.net (solo validación), fixture/grupos/
Annex C de Wikipedia. No se usa Transfermarkt (ToS).

**Decisiones de diseño:** todas registradas en `DECISIONS.md` (splits
temporales anti-overfitting, parámetros congelados, aproximaciones).

## Validación

- `pytest` — 30 tests: golden Elo a mano, tiebreakers sintéticos, Annex C
  (495 combinaciones), invariantes del torneo, anti-leakage, reproducibilidad.
- Spearman 0.9765 vs eloratings.net (umbral 0.9).
- Test final intocable (WC2022 + Euro2024, walk-forward, una sola evaluación):
  el modelo bate a ambos baselines en log-loss y Brier.
- 100k corridas en ~48 s (target <5 min); mismo seed → resultados idénticos.

## Notas

- Reproducibilidad: `numpy.random.default_rng(seed)` en todo; snapshot Elo
  congelado al 2026-06-10.
- PostgreSQL: el esquema es SQL estándar y portable; para producción
  multi-usuario bastaría un `docker-compose` con Postgres y cambiar la capa
  de conexión en `db.py`. No implementado: SQLite cubre el caso de uso
  (lectura local, un escritor).
