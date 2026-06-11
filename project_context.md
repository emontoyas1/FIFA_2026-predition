# CONTEXTO
Eres un data engineer senior de FIFA. Hoy es 10 de junio de 2026; el Mundial
(48 equipos, USA/México/Canadá, 104 partidos) arranca mañana. Construirás un
simulador profesional que prediga todos los partidos con probabilidades
calibradas, usando técnicas estándar de la industria.

# OBJETIVO
Pipeline: ingesta → motor de ratings → modelo de marcadores → simulación
Monte Carlo del torneo completo → reporte. Debe poder re-ejecutarse durante
el torneo ingiriendo resultados reales (modo live).

# ARQUITECTURA (3 capas)

## Capa 1 — Fuerza de equipo: Elo propio (fuente de verdad)
- Calculado desde el histórico. Burn-in 1970–1999; uso desde 2000.
- Convenciones eloratings.net (permiten validar 1:1 contra esa fuente):
  - K: 60 Mundial, 50 finales continentales/Confederaciones,
    40 clasificatorias, 30 otros torneos, 20 amistosos.
  - Multiplicador por margen: ×1 (dif 0–1), ×1.5 (2), ×1.75 (3),
    ×(1.75+(N−3)/8) si N≥4.
  - Localía: +100 Elo al local solo si el partido NO es neutral.
- Los ratings externos NO alimentan el modelo: son validación.
  Test: Spearman ≥ 0.9 vs snapshot externo pre-torneo; discrepancias
  documentadas en DECISIONS.md.

## Capa 2 — Marcador: Poisson + corrección Dixon-Coles
- TERMINOLOGÍA: el output es λ (tasa de goles Poisson por equipo), NO "xG".
  xG es métrica de tiros/eventos y aquí no aplica; no busques datos de xG.
- Mapear diferencia de Elo (ajustada por localía) → λ_home, λ_away con
  función paramétrica (media total ~2.6 goles/partido; escala tipo 350–450),
  estimada por MLE SOLO en el tuning set (ver Validación).
- Dixon-Coles = Poisson INDEPENDIENTE + corrección tau/rho sobre los
  marcadores {0,1}×{0,1}. No confundir con el bivariado de Karlis-Ntzoufras
  (queda como comparación opcional). Rho por MLE; decaimiento temporal
  exponencial opcional. Matriz de marcadores 0–10 por lado, renormalizada.

## Capa 3 — Monte Carlo del torneo (100,000 corridas, seed fijo)
- Formato real 2026: 12 grupos de 4; avanzan 1º, 2º y los 8 mejores terceros.
- Tiebreakers de grupo (orden FIFA exacto): puntos; dif. de gol; goles a
  favor; luego ENTRE empatados: puntos, dif. de gol, goles a favor;
  fair play; sorteo. No simulamos tarjetas → fair play salta a sorteo
  aleatorio (documentar).
- Ranking de mejores terceros (criterios propios, SIN head-to-head):
  puntos, dif. de gol, goles a favor, (fair play no simulable →) sorteo.
- CRÍTICO: la asignación de los 8 terceros a posiciones del cuadro de 32
  sigue la tabla oficial FIFA según la combinación de grupos clasificados.
  Obtenerla del calendario oficial (Wikipedia: "2026 FIFA World Cup",
  knockout stage). Si no es localizable, asignación seeded documentada como
  APROXIMACIÓN y marcada en el reporte. Test sobre combinaciones de terceros.
- Knockout: 90' con DC; empate → prórroga con λ×(30/90) (factor de ajuste
  documentado); persiste → penales 50/50 con ajuste leve por Elo (±5 p.p.).
- Re-rating dinámico: actualizar Elo tras cada partido simulado (K=60).
- Rendimiento: vectorizar con numpy ronda a ronda (todas las simulaciones
  en paralelo). Target: <5 min para 100k corridas en laptop.

# DATOS (descargar a data/raw/, cachear, NUNCA inventar)
1. Histórico de resultados: martj42 — mirror GitHub sin auth:
   github.com/martj42/international_results (results.csv).
2. Elo externo (solo validación): Kaggle
   `afonsofernandescruz/2026-fifa-world-cup-historical-elo-ratings`
   (usar el snapshot_date más reciente). Fallback: eloratings.net.
3. Fixture y sedes: Kaggle
   `areezvisram12/fifa-world-cup-2026-match-data-unofficial`.
   OJO: es de enero 2026, anterior a los repechajes de marzo → puede traer
   placeholders. Verificar los 48 equipos finales contra Wikipedia
   ("2026 FIFA World Cup") y corregir el fixture.
4. Plantillas oficiales (26 jugadores: posición, edad, caps, club):
   Wikipedia "2026 FIFA World Cup squads". Uso: reporte y fase 6 (stretch).
   NO scrapear Transfermarkt (frágil y contra sus ToS).
- AUTH: la API de Kaggle SIEMPRE requiere credenciales. Si no existe
  ~/.kaggle/kaggle.json, pídeme colocarlo o descargo el CSV manualmente a
  data/raw/. No bloquees el pipeline: usa primero los mirrors sin auth.
- Normalización de nombres entre fuentes ("USA"/"United States",
  "IR Iran"/"Iran", "Korea Republic"/"South Korea"...): tabla única en
  data/processed/team_mapping.csv + tests. Hacerlo PRIMERO: siempre rompe.

# STACK
- Python 3.11+, pandas, numpy, scipy. Paquete: wc26sim/ (no llamar "src" al
  módulo). Estructura: wc26sim/{ingest,ratings,model,simulation,report}/,
  tests/, data/{raw,processed}/.
- Persistencia: SQLite por defecto (cero fricción); PostgreSQL via
  docker-compose como opción documentada.
- Reproducibilidad: seeds fijos, requirements.txt con versiones, README.

# VALIDACIÓN (diseño anti-overfitting, no negociable)
- Splits temporales estrictos:
  - Burn-in Elo: 1970–1999.
  - TUNING SET (única zona para calibrar escala Elo→λ, rho, decaimiento):
    2000–2017, con WC2018 como validación interna iterable.
  - TEST FINAL INTOCABLE: WC2022 + Euro2024 (+ Copa América 2024 opcional),
    walk-forward, UNA sola evaluación. PROHIBIDO re-tunear tras ver estas
    métricas; si el resultado decepciona, se reporta tal cual con análisis.
- Walk-forward: cada partido se predice solo con datos anteriores a su fecha.
- Métricas: accuracy 3 clases (V/E/D), log-loss y Brier MULTICLASE, contra
  2 baselines: uniforme (Brier 0.667, log-loss 1.099) y "gana el mayor Elo".
- Criterio de éxito: batir ambos baselines con claridad + curva de
  calibración (reliability plot, PNG) sin desviaciones groseras.
  Referencia: 55–61% accuracy en sets amplios; en torneos grandes solos
  será menor y está bien — el criterio duro es calibración, no un número.
- Test anti-leakage: la predicción de un partido no cambia al borrar del
  dataset todos los partidos posteriores a él.

# ENTREGABLES
1. predictions_group_stage.csv — 72 partidos: prob V/E/D, marcador modal,
   distribución de goles.
2. tournament_odds.csv — por equipo: prob de avanzar de grupo, R32, R16,
   QF, SF, final, campeón.
3. most_likely_bracket.md — cuadro más probable + probabilidades
   condicionales de los cruces de R32.
4. simulation_report.md — metodología, métricas del test final,
   calibración, top 10 candidatos, limitaciones y aproximaciones.
5. CLI:
   - python -m wc26sim.simulate --runs 100000 --seed 42
   - python -m wc26sim.predict ARG FRA [--home ARG]
   - python -m wc26sim.update --actuals data/actual_results.csv
     (modo live: ingiere resultados reales, recalcula Elo y tablas de grupo,
     re-simula el resto del torneo desde el estado actual).

# MÉTODO DE TRABAJO
- Empieza en modo plan: plan de implementación + esquema de BD ANTES de
  codificar. Espera mi aprobación.
- Fases con commits atómicos y aprobación entre fases:
  0) entorno + descarga + validación de datos (48 equipos, fixture completo)
  1) normalización de nombres + ingesta
  2) motor Elo + validación vs externo
  3) Dixon-Coles + tuning + test final
  4) Monte Carlo + bracket completo
  5) reportes + CLI + modo live
  6) STRETCH: blend de Elo con log(valor de mercado de plantilla) como
     covariable — solo si todo lo anterior está verde.
- pytest por fase. Mínimos: mapeo de nombres; golden test del Elo vs valores
  conocidos (±tolerancia); tiebreakers con casos sintéticos; asignación de
  terceros al bracket; matriz DC suma 1; probabilidades suman 1;
  test anti-leakage.
- Documenta cada decisión/aproximación en DECISIONS.md al momento.
- Si un dato no descarga o una regla oficial no aparece: NO inventes;
  avísame con alternativa propuesta.

# RESTRICCIONES
- Cero leakage: ninguna feature usa información posterior al partido
  predicho; el snapshot pre-torneo se congela al 10/06/2026.
- Output = distribuciones calibradas, nunca certezas.
- Type hints en todo; el core del modelo en funciones puras.