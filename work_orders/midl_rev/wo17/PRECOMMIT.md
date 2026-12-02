# WO-17 pre-commitment (written 2026-12-03, Asia/Saigon, before any run of this work order was trained or scored)

Question: does the single-encoder DANN (EfficientNet-B3 backbone, one latent z) still invert class-conditional Mahalanobis
OOD detection once the single path is given a *low-dimensional bottleneck* so that adversarial invariance can actually be reached
(the dual encoder gets held-out leakage 0.507 at lambda 2; every single-encoder run so far stays at 0.685-0.727 and fails the gate)?

## Architecture (code: code/wo17_models.py, subclass of the repo's SingleEncToolboxLit; repo files are not edited)
EfficientNet-B3 pooled features (1536-d) -> Linear(1536, K) -> BatchNorm1d(K) = z (scoring space for Mahalanobis, kNN, cosine);
classifier Linear(K, 8) and the GRL domain-head bank both read z. No context encoder, no orthogonality penalty. K in {16, 64}.
Everything else is the repo recipe: AdamW lr 1e-4, wd 1e-4, 40 epochs, batch 32 (16 ISIC + 16 PAD pairs), 16-mixed, last.ckpt is the primary checkpoint.

## Screen: 10 of the 16 combinations (lambda_adv = 2, seed 42, last checkpoint, EfficientNet-B3 only)
Axes (2^4 = 16): K 16 | 64;  recipe "current" (classifier lr x0.2, no class weights; the main-text recipe) | "p8" (classifier lr x1 + class-weighted CE; the A4 recipe);
adversary T3_strong (5-head bank, 5 inner head steps, head lr x10) | plain GRL depth-1 head (linear, lr x30);
schedule Ganin (alpha 0 -> 1, gamma 10) + 2 adversary warm-up epochs | the published "current" schedule (alpha >= 0.2 from step 0, no warm-up).
Run (task index in code/wo17_plan.py):
  s01-s04  T3_strong,  Ganin+warm-up, K {16,64} x recipe {current,p8}
  s05-s08  plain depth-1 head, Ganin+warm-up, K {16,64} x recipe {current,p8}
  s09      T3_strong, published schedule, K 16, recipe current   (closest to the dual-encoder main recipe)
  s10      T3_strong, published schedule, K 64, recipe p8        (closest to A4)
Not run (6): T3_strong with the published schedule for K16/p8 and K64/current; plain depth-1 head with the published schedule for all four K x recipe.
Reason for the cut: the cap is 10 screen runs. The schedule axis is the one reduced (judgement, not evidence from this work order): the Ganin schedule with
warm-up is the schedule of the strongest single-encoder toolbox rungs (T1-T3) so it carries all 8 K x recipe x adversary cells; the published schedule is kept
only with the strongest adversary and only at the two (K, recipe) pairings that match an existing dual-encoder recipe (main: K16/current; A4: K64/p8).
The six omitted cells are the weakest-adversary or non-matching cells on the published schedule.
Cost: 10 runs x about 0.70-0.75 GPU-h (R8 single-encoder EffB3 runs: 0.69-0.75 GPU-h) = about 7-7.5 GPU-h, 2 GPUs at a time.

## Evaluation of the screen (eval_mode d1: no OOD detector is run and no OOD AUROC is computed or looked at)
V1 = held-out leakage (r5_p9v2.heldout_probe: probe ISIC test vs the held-out PAD split, patient/lesion-grouped, 3 seeds) of z at the last checkpoint;
ID balanced accuracy on ISIC test (last checkpoint).
Reference reproduction with the same V1 code on the saved dual-encoder runs (reference_reproduction.json, run before any new run):
lambda 0 V1 0.8419 / lambda 2 V1 0.5071 (Table 1: 0.842 / 0.507), ID bal acc 0.4811 / 0.4720 (0.481 / 0.472), pad_heldout Mahalanobis 0.8248 / 0.3805 (0.825 / 0.381),
single-encoder ERM last-checkpoint ID bal acc 0.5585 +- 0.0219 (0.558 +- 0.022).

## Gate (a config "passes" iff all three hold)
 G1 held-out leakage V1 <= 0.60;
 G2 ID balanced accuracy (ISIC test) >= 0.528 (the single-encoder ERM reference 0.558 +- 0.022 minus one SD, rounded down: "competent");
 G3 not degraded: ID balanced accuracy >= 0.25.
The looser Appendix-O ID floor (>= 0.508) is reported as a second column; it does not decide whether stage 2 runs. The gate is not loosened afterwards.

## Stage 2 (starts the moment the screen table is written, no further approval)
If at least one config passes: take the passing configs with the lowest V1 (ties: higher ID balanced accuracy), at most 2, and run
lambda in {0, 2} x seeds {42, 52, 62, 72, 82} each, full Table 1 evaluation (eval_mode full: Mahalanobis, kNN, cosine, MSP, Energy, pad_full/pad_heldout/
Fitzpatrick17k/MED-NODE/SD-198/SCIN AUROCs; V1 leakage; ID bal acc), last checkpoint primary. Estimated 0.75 GPU-h per run = 7.5 GPU-h per config.
Cap 12 GPU-h: two configs only if (measured mean screen GPU-h per run) x 20 <= 12, otherwise only the best config (the stage-2 table then says so).
The lambda 2 seed-42 screen run is re-trained inside stage 2 (same seed, same code) rather than reused, so every stage-2 cell has the same eval_mode.
Verdict (stage 2, per config, Rule A as in the paper): "inverts" if pooled bootstrap CI upper < 0.5 on pad_heldout at lambda 2 for >= 3 of 5 seeds with the
usual pooled CI; "does not invert" otherwise; and the seed-level t interval (n-1 df) is reported next to it.
If no config passes: the verdict is "test did not take place: no bottleneck single-encoder configuration reached held-out leakage <= 0.60 with competent ID accuracy";
the best V1 reached and the ID accuracy of that config are reported, and no stage-2 job is submitted.
