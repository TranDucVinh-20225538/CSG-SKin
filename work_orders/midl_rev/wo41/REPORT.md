# WO-41 REPORT

Dates Asia/Saigon. PRECOMMIT sha256 `6dc0f0316bcac4631ac7c3357dbbbd3751c7c701da73b8a3f26428cf753dbb9c` (priority C→A→B→D; epoch 9/19/29 ckpts).
Sources: `~/midl_rev/wo41/runs/partC/*/summary.json`, `scores.npz`, `features/*.npz`;
`partC_table1.csv`, `partC_bootstrap.json`, `partC_seed_ci.csv`, `partC_paired_delta.csv`, `partC_epoch_table.csv`.

## Step 0 — train_wo41 vs train_wo17 (pad two-stream)
- match / mismatch / not run: **match** (`step0/STEP0_LOSS.flag` ok=True; loss_cls/adv absdiff 0).
- Dual-proc trial: 1proc 313s, 2proc wall 296s, ratio 0.9457 ≤ 1.6 → **use_two_proc=true** (`dualproc_decision.json`).

## Phần C — s07 ISIC→PAD (complete)
- match / mismatch / not run: **match** (10/10 summaries; hygiene max|z| ≤ 26.32, no NaN, no reject).
- Config: gw_lr30_d1, K16, recipe p8; λ ∈ {0,2} × seeds {42,52,62,72,82}; primary=**last**; GPU-h sum 13.24.
- Gate (last, ID bal ≥ 0.528): λ0 5/5; λ2 **5/5** (all meet; none degraded).

### Per-run table (`partC_table1.csv`, last)
| lam | seed | ID bal | V1 | Maha pad | Maha Fitz | Maha MED | Maha SD-198 | Maha SCIN | GPU-h |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 42 | 0.5903 | 0.8006 | 0.8057 | 0.7684 | 0.5690 | 0.7818 | 0.8055 | 1.380 |
| 0 | 52 | 0.5737 | 0.7633 | 0.8122 | 0.7960 | 0.5926 | 0.7852 | 0.8240 | 1.380 |
| 0 | 62 | 0.6279 | 0.7975 | 0.8089 | 0.7858 | 0.5755 | 0.7787 | 0.8302 | 1.315 |
| 0 | 72 | 0.6306 | 0.7918 | 0.8398 | 0.8239 | 0.5781 | 0.8110 | 0.8391 | 1.312 |
| 0 | 82 | 0.5911 | 0.8057 | 0.8293 | 0.7459 | 0.5389 | 0.7329 | 0.7586 | 1.301 |
| 2 | 42 | 0.5844 | 0.5113 | 0.5253 | 0.5198 | 0.3796 | 0.5302 | 0.7032 | 1.298 |
| 2 | 52 | 0.5849 | 0.5083 | 0.4864 | 0.5287 | 0.3614 | 0.5435 | 0.6938 | 1.372 |
| 2 | 62 | 0.5938 | 0.5015 | 0.5228 | 0.5865 | 0.3802 | 0.5872 | 0.7870 | 1.371 |
| 2 | 72 | 0.5891 | 0.5020 | 0.4049 | 0.3005 | 0.3229 | 0.3357 | 0.5402 | 1.257 |
| 2 | 82 | 0.5755 | 0.5289 | 0.5084 | 0.4489 | 0.4135 | 0.5081 | 0.5382 | 1.257 |

### Seed means ± sd and t-interval (`partC_seed_ci.csv`)
| lam | measure | mean ± sd | t-interval | inverted (t upper < 0.5) |
|---:|---|---|---|---|
| 0 | V1 | 0.7918 ± 0.0167 | [0.7711, 0.8125] | — |
| 0 | ID bal | 0.6027 ± 0.0252 | [0.5714, 0.6340] | — |
| 0 | Maha pad_heldout | 0.8192 ± 0.0147 | [0.8010, 0.8374] | no |
| 0 | Maha Fitzpatrick17k | 0.7840 ± 0.0293 | [0.7476, 0.8204] | no |
| 0 | Maha MED-NODE | 0.5708 ± 0.0198 | [0.5462, 0.5954] | no |
| 0 | Maha SD-198 | 0.7779 ± 0.0283 | [0.7428, 0.8130] | no |
| 0 | Maha SCIN | 0.8115 ± 0.0320 | [0.7718, 0.8512] | no |
| 2 | V1 | 0.5104 ± 0.0112 | [0.4965, 0.5242] | — |
| 2 | ID bal | 0.5855 ± 0.0068 | [0.5771, 0.5939] | — |
| 2 | Maha pad_heldout | 0.4896 ± 0.0498 | [0.4278, 0.5514] | no |
| 2 | Maha Fitzpatrick17k | 0.4769 ± 0.1100 | [0.3403, 0.6135] | no |
| 2 | Maha MED-NODE | 0.3715 ± 0.0331 | [0.3305, 0.4126] | **yes** |
| 2 | Maha SD-198 | 0.5010 ± 0.0968 | [0.3808, 0.6211] | no |
| 2 | Maha SCIN | 0.6525 ± 0.1096 | [0.5164, 0.7885] | no |

### Paired λ2−λ0 (`partC_paired_delta.csv`)
- pad_heldout: -0.3296 [-0.4068, -0.2524]
- fitzpatrick17k: -0.3071 [-0.4635, -0.1506]
- mednode: -0.1993 [-0.2605, -0.1380]
- sd198: -0.2770 [-0.4175, -0.1364]
- scin: -0.1590 [-0.2844, -0.0336]
- v1: -0.2814 [-0.3017, -0.2612]
- id_bal: -0.0172 [-0.0436, 0.0093]

### Rule A bootstrap last (`partC_bootstrap.json`; 2000 draws, rng 20261005)
Primary (locked): pad_heldout at λ=2; all 5 seeds meet gate.
| lam | panel | mean | pooled 95% CI | k CI entirely < 0.5 | rule | inverts? |
|---:|---|---:|---|---:|---|---|
| 2 | pad_heldout | 0.4896 | [0.4696, 0.5089] | 1/5 | C | no |
| 2 | fitzpatrick17k | 0.4769 | [0.4641, 0.4894] | 2/5 | B | no |
| 2 | mednode | 0.3715 | [0.3493, 0.3969] | 5/5 | A | **yes** |
| 2 | sd198 | 0.5010 | [0.4898, 0.5129] | 1/5 | C | no |
| 2 | scin | 0.6525 | [0.6416, 0.6633] | 0/5 | above | no |
| 0 | pad_heldout | 0.8192 | [0.8040, 0.8339] | 0/5 | above | no |
| 0 | fitzpatrick17k | 0.7840 | [0.7722, 0.7959] | 0/5 | above | no |
| 0 | mednode | 0.5708 | [0.5423, 0.5986] | 0/5 | above | no |
| 0 | sd198 | 0.7779 | [0.7664, 0.7895] | 0/5 | above | no |
| 0 | scin | 0.8115 | [0.8009, 0.8222] | 0/5 | above | no |

**Locked read (part C, last, pad_heldout λ=2): does not invert** (Rule C; pooled CI [0.4696, 0.5089]; k=1/5).

### Epoch descriptive table (means over 5 seeds; `partC_epoch_means.csv`)
| lam | epoch | ID bal mean | Maha pad mean | Maha Fitz mean | gate n/5 |
|---:|---|---:|---:|---:|---:|
| 0 | 9 | 0.6040 | 0.8276 | 0.8178 | 5/5 |
| 0 | 19 | 0.5865 | 0.8305 | 0.7906 | 5/5 |
| 0 | 29 | 0.5796 | 0.8215 | 0.7598 | 5/5 |
| 2 | 9 | 0.6181 | 0.6447 | 0.6470 | 5/5 |
| 2 | 19 | 0.5940 | 0.5290 | 0.5618 | 5/5 |
| 2 | 29 | 0.5845 | 0.5138 | 0.5205 | 5/5 |
| 0 | last39 | 0.6027 | 0.8192 | 0.7840 | 5/5 |
| 0 | bestval | 0.5895 | 0.8274 | 0.7756 | 5/5 |
| 2 | last39 | 0.5855 | 0.4896 | 0.4769 | 5/5 |
| 2 | bestval | 0.5819 | 0.5220 | 0.5689 | 5/5 |

### Best-val secondary (`partC_bestval_bootstrap.json`)
- λ2 pad_heldout best-val: mean 0.5220 [0.5028, 0.5413] k=1/5 Rule A=no.
- Best-val gate λ2: 5/5.
- Primary remains **last**; epoch/bestval are descriptive only.

## Phần A — ISIC→MILK10k
- match / mismatch / not run: **not run** (part C prioritized; milk/three_stream path not submitted).

## Phần B — three-stream prior0 vs prior100
- match / mismatch / not run: **not run** (awaits A; not submitted).

## Phần D — λ=0.5 s09 (optional)
- match / mismatch / not run: **not run**.

## Kết luận mô tả
Part C (s07, K16, p8): all 5 λ=2 seeds meet the ID gate at last; Mahalanobis on pad_heldout at λ=2 does not invert under Rule A (mean 0.4896, CI [0.4696, 0.5089], k=1/5). Seed-level t-interval on pad_heldout λ=2 is not entirely below 0.5. At early epochs (esp. epoch 9) λ=2 pad AUROC is often still high; inversion strengthens toward last. Best-val λ=2 pad Rule A is not met. Parts A/B/D were not run.

## Files
`PRECOMMIT.md`(+sha256), `REPORT.md`, `partC_table1.csv`, `partC_bootstrap.json`, `partC_bestval_bootstrap.json`, `partC_seed_ci.csv`, `partC_paired_delta.csv`, `partC_epoch_table.csv`, `partC_epoch_means.csv`, `gate_status.csv`, `dualproc_decision.json`, `code/` (train_wo41.py, finalize_partC.py, sbatch).
