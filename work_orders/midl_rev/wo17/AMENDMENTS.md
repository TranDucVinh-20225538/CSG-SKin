# WO-17 amendments to PRECOMMIT.md (PRECOMMIT.md and its sha256 are unchanged)

Amendment 1 (2026-12-03 10:30 ICT, after screen runs s01 and s02 had finished, before the stage-2 decision; no OOD score was looked at):
the screen runs s01-s04 were submitted with 2 CPUs each because the account's 48-CPU cap was full of other jobs; they took 2.97-3.05 GPU-h each
(CPU-bound data loading, 2 workers) instead of the 0.70-0.75 GPU-h of the R8 runs with 6-8 CPUs. The mean screen GPU-h of CPU-starved runs is therefore not a
fair estimate for stage 2. Changes: (1) screen tasks s05-s10 are submitted with 4 CPUs (job 81672), (2) stage 2 requests 6 CPUs per run, (3) the stage-2 estimate in the
"two configs only if" rule uses 0.75 GPU-h per run (R8 benchmark, 6 workers) instead of the screen mean: 20 runs x 0.75 = 15 GPU-h > 12, so stage 2 runs ONE config
(the passing config with the lowest V1; ties: higher ID balanced accuracy), 10 runs, estimated 7.5 GPU-h. Gate, configs, seeds and the verdict rule are unchanged.
If stage-2 runs turn out slower than 1.2 GPU-h each the cumulative GPU-h is reported against the 12 GPU-h cap.
