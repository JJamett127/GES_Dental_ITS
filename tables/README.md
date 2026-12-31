# Tables

CSV outputs produced by `scripts/its_revision_analisis.py` and
`scripts/robustness_checks.py` (seed 20261226, N = 200,000 Monte Carlo draws).
Percentage changes with 95% confidence intervals.

Mapping to the manuscript:

| File | Manuscript table / content |
|---|---|
| `table1_composition.csv` | Table 1 — composition of primary dental care by activity type |
| `tabits_B2.csv` | Table 2 — ITS estimates (GES guarantee, pandemic, ρ̂); canonical B2 model |
| `tost_ges_B2.csv` | GES estimate with TOST equivalence (±15%) and ρ̂ |
| `control_placebo_B2.csv` | Table 3 — negative-outcome control (fluoride + sealants) and pandemic |
| `placebo_2004_B2.csv` | Table 3 — temporal placebo (false 2004 cut) |
| `sensibilidad_ges_B2.csv` | Table 4 — sensitivity of the GES estimate to pre-specified changes |
| `robustez_mde_B2.csv` | Table 5, Panel A — statistical power / minimum detectable effect (produced by `robustness_checks.py`) |
| `robustez_diferencia_edad_B2.csv` | Table 5, Panel B — age difference in the guarantee effect (under-20 minus adult) |
| `robustez_placebos_B2.csv` | Table 5, Panel C — temporal placebos (false cuts at 2004, 2011, 2012) |
| `robustez_autocorrelacion_B2.csv` | Supplementary — GES sensitivity to the autocorrelation specification (produced by `autocorrelation_sensitivity.py`) |
| `tabits_B_canonico.csv`, `conjunto_PW_vs_tabits.csv`, `comparacion_vs_tabits.csv` | Intermediate / verification outputs |

Note: CI bounds are Monte Carlo and may differ by ±1 at the last digit from the
manuscript (independent random streams); the point estimates match.
