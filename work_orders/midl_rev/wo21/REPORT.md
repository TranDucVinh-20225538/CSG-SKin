# WO-21 REPORT: prior-slice and matched-leakage (final 2026-12-05 16:15 ICT)

## Verdict
- **Slice 1 (ISIC-mix prior, only λ changes): done.** Turning λ 0→0.5/2 drops within-class leakage (c) 0.7467→0.6175/0.6185 and moves Fitz/MED/SD (pooled+macro) from not-inverted to inverted.
- **Slice 2 (matched (c) ±0.02, prior100 vs prior0): band not reached** — neither from saved cells nor from the fill train. **No AUROC contrast is reported** (locked rule). The question "does the prior change OOD AUROC at equal within-class leakage?" is **not answered by a matched pair**.

Locked: `PRECOMMIT.md` sha256 c4a2918b21cc7dcb7af83c9ac08d854b8d4cf1d90d95980b07316a694d070938; `PRECOMMIT_AMEND1.md` sha256 c850c43e69b749e2212db7f5f8863adcb0e3879ecc306daa5e9a20c2a7167614 (before any fill job id).

## 1. Slice 1 (r12 prior100, grid G={42,52,62,72,82}) — from `slice1.csv`
| λ | (c) mean ± sd | Fitz pooled | inverted? |
|---|---|---|---|
| 0 | 0.7467 ± 0.0335 | 0.7284 [0.6664,0.7904] | no |
| 0.5 | 0.6175 ± 0.0104 | 0.3852 [0.3560,0.4143] | **yes** |
| 2 | 0.6185 ± 0.0034 | 0.3397 [0.2584,0.4209] | **yes** |
Primary panels (Fitz, MED-NODE, SD-198) invert at λ>0 for both pooled and class-macro; SCIN pooled does not. Full numbers in `slice1.csv`.

## 2. Slice 2 saved cells — `slice2.csv`
All 6 locked pairs outside ±0.02 (diffs −0.0523 to −0.0648). See earlier report / `slice2.csv`.

## 3. Fill train (PRECOMMIT_AMEND1) — done, 11 runs
F1 seed42 (c): λ0.05=0.5840, λ0.1=0.5697, λ0.2=0.5703 → selected **λ 0.05 and 0.2**. F2 completed both × seeds {52,62,72,82}. Jobs 82533/82534/82608. No corrupt / degraded runs. Features under `~/midl_rev/wo21/fill_runs/`.

### Fill (c) grid means (`fill_inventory.csv`, `slice2_fill.csv`)
| cell | n | (c) mean ± sd | vs prior100 λ0.5 (0.6175) | vs prior100 λ2 (0.6185) | in band ±0.02? |
|---|---|---|---|---|---|
| prior0 λ**0.05** | 5 | **0.5725 ± 0.0139** | −0.0450 | −0.0459 | **no** |
| prior0 λ**0.2** | 5 | **0.5556 ± 0.0119** | −0.0619 | −0.0628 | **no** |
| prior0 λ0.5 (saved) | 5 | 0.5652 | −0.0523 | −0.0533 | no |
| prior0 λ2 (saved) | 5 | 0.5569 | −0.0606 | −0.0616 | no |

Fill verdict: **band not reached**. Softest fill λ (0.05) already sits on the prior0 plateau (~0.56–0.57), not near the prior100 plateau (~0.618). The ±0.02 matched-leakage window was not hit; AUROC of fill runs was not used for any contrast.

## 4. Reading for the paper
- With prior fixed at ISIC mix, alignment (λ>0) is enough for inversion (slice 1).
- Separating **prior** from **alignment at matched within-class leakage** failed: no pair (saved or fill) lands in the ±0.02 band. A prior0 vs prior100 AUROC contrast at the same λ would mix a prior effect with a ~0.05 leakage gap and is not reported.

## 5. Files
`inventory.csv`, `slice1.csv`, `slice2.csv`, `slice2_fill.csv`, `fill_inventory.csv`, `fill_selection.json`, `leakage_ladder.csv`, `excluded_runs.csv`, `PRECOMMIT.md`, `PRECOMMIT_AMEND1.md`, `REPORT.md`, `code/`.
