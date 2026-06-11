# Reporte de simulación — Mundial 2026

Generado: 2026-06-10 · 100,000 simulaciones · seed 42 ·
47.2 s

## Metodología

1. **Elo propio** recalculado desde 1970 con las convenciones de eloratings.net
   (K por torneo 60/50/40/30/20, multiplicador por margen, +100 de localía real).
   Snapshot congelado al 2026-06-10. Validación: Spearman 0.9765 vs
   eloratings.net sobre los 48 clasificados (umbral 0.9).
2. **Modelo de marcador** Poisson bivariado con corrección Dixon-Coles:
   λ_home=(μ/2)·exp(d/s)·γ, λ_away=(μ/2)·exp(−d/s)/γ; matriz 11×11 renormalizada.
   Parámetros por MLE **solo** en tuning 2000-2017:
   μ=2.443, s=532.0, γ=1.036, ρ=-0.0547.
3. **Monte Carlo**: 100,000 corridas vectorizadas con re-rating Elo
   dinámico (K=60) tras cada partido simulado. Grupos con tiebreakers FIFA
   (puntos, DG, GF, mini-tabla entre empatados ×2, sorteo); 8 mejores terceros
   al bracket según la tabla oficial Annex C (495 combinaciones). Eliminatorias:
   90' → prórroga (λ×⅓) → penales (50/50 ± 5 p.p. por Elo).

## Test final (walk-forward, una sola evaluación — WC2022 + Euro2024)

| | n | accuracy | log-loss | Brier |
|---|---|---|---|---|
| Modelo | 115 | 0.513 | 1.0562 | 0.6229 |
| Baseline uniforme | 115 | 0.400 | 1.0986 | 0.6667 |
| Baseline mayor Elo | 115 | 0.522 | 2.2130 | 0.9284 |

El modelo bate a ambos baselines en log-loss y Brier (criterio principal).
En accuracy queda un partido por debajo del baseline determinista, que no paga
su sobreconfianza en esa métrica. **No se re-tuneó tras el test.**

## Calibración

Reliability plot (frecuencia observada vs probabilidad predicha) en
`output/reliability_plot.png`: las tres clases agrupadas siguen la diagonal.

## Top 10 candidatos

| # | Equipo | Grupo | Elo | P(avanza) | P(SF) | P(final) | P(campeón) |
|---|---|---|---|---|---|---|---|
| 1 | Spain | H | 2204 | 99.5% | 42.9% | 29.1% | 18.5% |
| 2 | Argentina | J | 2184 | 97.8% | 38.3% | 25.5% | 15.4% |
| 3 | France | I | 2115 | 94.8% | 29.4% | 16.2% | 9.1% |
| 4 | England | L | 2076 | 96.0% | 20.6% | 11.0% | 5.7% |
| 5 | Brazil | C | 2063 | 93.9% | 21.1% | 10.6% | 5.4% |
| 6 | Colombia | K | 2059 | 91.9% | 17.8% | 10.0% | 5.1% |
| 7 | Ecuador | E | 2023 | 94.3% | 16.2% | 7.6% | 3.7% |
| 8 | Portugal | K | 2020 | 88.4% | 13.7% | 7.1% | 3.3% |
| 9 | Mexico | A | 1974 | 97.6% | 18.2% | 7.3% | 3.0% |
| 10 | Netherlands | F | 2005 | 90.6% | 14.3% | 6.4% | 3.0% |

## Limitaciones y aproximaciones

- Fair play (tarjetas) no se simula: el último tiebreaker es sorteo aleatorio.
- Tiebreakers FIFA con dos niveles de mini-tabla (suficiente para grupos de 4).
- Penales: 50/50 con ajuste lineal por Elo acotado a ±5 p.p.
- El Elo no captura lesiones, convocatorias ni forma reciente más allá de los
  resultados; no se usó valor de mercado (fuente prohibida por ToS).
- La ventaja de localía (+100 y γ) se estimó sobre histórico general, no
  específico de mundiales con coanfitriones.
- Ver `DECISIONS.md` para el registro completo de decisiones.
