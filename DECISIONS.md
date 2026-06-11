# DECISIONS.md — Decisiones y aproximaciones

Registro cronológico. Cada entrada: decisión, motivo, impacto.

## Fase 0 — Entorno y datos (2026-06-10)

1. **Kaggle descartado, fallbacks aprobados por el usuario.** No hay
   `~/.kaggle/kaggle.json`. Elo externo de validación: `eloratings.net`
   (endpoints TSV `World.tsv` + `en.teams.tsv`). Fixture y sedes: Wikipedia
   "2026 FIFA World Cup". Ventaja añadida: ambas fuentes están actualizadas
   a junio 2026, mientras el dataset de Kaggle era de enero 2026
   (pre-repechajes).

2. **El fixture 2026 también está en martj42.** `results.csv` incluye los 72
   partidos de fase de grupos con marcador `NA`. Se usa como verificación
   cruzada del fixture de Wikipedia: los 48 equipos coinciden 1:1 en nombre
   (cero conflictos de normalización entre estas dos fuentes). Las filas con
   marcador NA se EXCLUYEN del replay de Elo.

3. **Tabla de asignación de terceros: EXACTA, sin aproximación.** El Annex C
   completo (495 combinaciones × 8 asignaciones) está publicado en Wikipedia
   "2026 FIFA World Cup knockout stage" → sección "Combinations of matches in
   the round of 32". Parseado y validado: 495 combos, cada tercero asignado
   pertenece a su combinación, y la fila base es consistente con las
   restricciones de slots del bracket (M74 1E vs 3A/B/C/D/F, etc.).
   El fallback seeded previsto en el plan NO fue necesario.

4. **Esquema: `venue_country` en lugar de `is_home_advantage`.** En
   eliminatorias los equipos no se conocen hasta simular, así que la localía
   (+100 Elo si USA/México/Canadá juegan en su país) se resuelve
   dinámicamente comparando equipo vs país de la sede. Mapeo de ciudades:
   México = {Mexico City, Zapopan, Guadalupe}; Canadá = {Toronto, Vancouver};
   resto = Estados Unidos.

5. **Wikipedia muestra los partidos en orden cronológico, no numérico.** El
   número oficial de partido se toma del `th.fscore` ("Match N") de cada
   footballbox, no de la posición en la página.

## Fase 1 — Normalización e ingesta (2026-06-10)

6. **Canónico = nombres de martj42.** Cubre histórico y fixture con la misma
   convención. Solo se mapean conflictos reales (Czechia→Czech Republic,
   USA→United States, etc.); 14 reglas en `team_mapping.csv` + tests.

7. **Sin fusión de linajes estatales.** Checoslovaquia/Yugoslavia/URSS y sus
   sucesores se tratan como entidades separadas que arrancan en 1500
   (eloratings.net sí hereda ratings). Impacto acotado: todos los
   clasificados de 2026 tienen ≥30 años de historia propia.

8. **K-factor por torneo (espec):** WC=60; finales continentales y
   Confederations Cup=50; todo lo que contiene "qualification"=40;
   Friendly=20; resto (Nations League, copas regionales)=30.

## Fase 2 — Elo y validación (2026-06-10)

9. **Spearman vs eloratings.net = 0.9765 (≥0.9 exigido). PASA.** Sobre los
   48 clasificados, snapshot 2026-06-10.

10. **Discrepancia sistemática conocida:** nuestro Elo corre +120 a +170
    arriba en selecciones débiles (Curaçao, Nueva Zelanda, Haití, Qatar...).
    Causa: arranque uniforme en 1500 en 1970 sin historia previa ni herencia
    de linajes, mientras eloratings acumula desde 1900s. El ranking relativo
    (lo que usa el modelo) es consistente; la escala absoluta no se compara
    entre fuentes porque los ratings externos no alimentan el modelo.

## Fase 3 — Dixon-Coles, tuning y test final (2026-06-10)

11. **Parámetros congelados (MLE en tuning 2000-2017, n=17,235):**
    μ=2.443, s=532.0, γ=1.036, ρ=-0.0547. La escala s quedó fuera de la
    guía orientativa (350-450) pero dentro de los bounds del optimizador
    (250-600): es el valor que maximiza la verosimilitud; no se fuerza.

12. **Decaimiento temporal descartado.** Half-life 5a y 10a empeoran
    levemente el log-loss en WC2018 (0.9780/0.9776 vs 0.9771 sin
    decaimiento). El Elo ya adapta la fuerza en el tiempo; pesar la
    verosimilitud no añade nada.

13. **TEST FINAL (única evaluación, parámetros ya congelados —
    WC2022 n=64 + Euro2024 n=51 = 115 partidos, walk-forward):**
    | | accuracy | log-loss | Brier |
    |---|---|---|---|
    | Modelo | 0.513 | 1.0562 | 0.6229 |
    | Baseline uniforme | 0.400 | 1.0986 | 0.6667 |
    | Baseline mayor Elo | 0.522 | 2.2130 | 0.9284 |
    El modelo bate a ambos baselines en las métricas probabilísticas
    (criterio duro del spec). En accuracy queda 1 partido por debajo del
    baseline determinista (59 vs 60 de 115) — esperable: el baseline no
    paga su sobreconfianza en accuracy, sí en log-loss/Brier. Se reporta
    tal cual; NO se re-tuneó.

14. **Marcadores de evaluación = marcador final registrado** (incluye
    prórroga en eliminatorias, sin penales), consistente con el fit y con
    la convención eloratings.

15. **Baseline "mayor Elo" suavizado a (0.98, 0.01, 0.01)** para que su
    log-loss sea finito y comparable.

## Fase 4 — Monte Carlo

16. **Tiebreakers FIFA con dos niveles de mini-tabla.** El reglamento
    aplica criterios entre empatados de forma recursiva; aquí se
    implementan dos pasadas de refinamiento (suficiente para grupos de 4)
    y, si persiste el empate, sorteo. Fair play (tarjetas) no se simula:
    el sorteo aleatorio lo sustituye, documentado como aproximación.

17. **Ranking de terceros sin head-to-head** (los 12 terceros no se
    enfrentaron entre sí): puntos, DG, GF, sorteo. La asignación al
    bracket usa la tabla oficial Annex C (495 combinaciones) extraída de
    Wikipedia — sin aproximación seeded.

18. **Penales: 50/50 con ajuste lineal por Elo acotado a ±5 p.p.**
    (satura a ±200 de diferencia). Para el re-rating dinámico, un partido
    decidido por penales cuenta como empate (convención eloratings).

19. **Re-rating dinámico dentro de la simulación con K=60** sobre el
    marcador final (90' o prórroga), una actualización por partido.
    El estado Elo es un tensor (n_sims, 48) actualizado in place.

20. **Rendimiento: 100,000 corridas con seed 42 en ~48 s** (target <5 min
    ✓). Muestreo por búsqueda en CDF de la matriz DC aplanada, partido a
    partido para acotar memoria.

## Fase 5 — Entregables y modo live

21. **`predictions_group_stage.csv` es analítico desde el snapshot congelado**
    (matriz DC exacta por partido), no frecuencias Monte Carlo: es la
    predicción "pre-torneo" pura, sin la dinámica de re-rating que sí usa la
    simulación del torneo completo.

22. **El cuadro más probable reporta modos marginales por partido**, no el
    bracket conjunto más probable (espacio combinatorio enorme y cualquier
    bracket individual tiene probabilidad ínfima). Documentado en el propio
    entregable.

23. **Modo live re-simula desde el snapshot aplicando los resultados reales
    tal cual** (incluido su efecto Elo con K=60) y deja el resto a la
    simulación. Empates eliminatorios reales requieren `penalty_winner`.

24. **Fase 6 (stretch: blend Elo + valor de mercado) NO realizada**: la única
    fuente contemplada (Transfermarkt) está prohibida por ToS en el spec y no
    se localizó alternativa libre comparable. Se deja documentado.
