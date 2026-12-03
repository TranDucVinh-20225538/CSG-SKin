# WO-17 screen gate (auto-generated)

Gate: V1 <= 0.60 and ID bal acc >= 0.528 and ID bal acc >= 0.25 (not degraded). Looser Appendix-O ID floor 0.508 shown as a second column.

| run | config | K | recipe | source | V1 (heldout, 3 probe seeds) | V1 pca16 | ID bal acc | val bal acc | ID ECE | GPU-h | pass strict | pass ID>=0.508 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s01 | T3_strong | 16 | current | re-evaluated on node004 | 0.5117 +/- 0.0069 | 0.5136 | 0.5974 | 0.5064 | 0.1783 | 3.05 | YES | YES |
| s02 | T3_strong | 64 | current | original | 0.5292 +/- 0.0086 | 0.5040 | 0.5793 | 0.5115 | 0.1820 | 2.97 | YES | YES |
| s03 | T3_strong | 16 | p8 | CORRUPT features (max|z|=1.84e+14), not re-evaluated | | | | | | | | |
| s04 | T3_strong | 64 | p8 | original | 0.5754 +/- 0.0187 | 0.4998 | 0.6037 | 0.5255 | 0.1764 | 3.06 | YES | YES |
| s05 | gw_lr30_d1 | 16 | current | original | 0.5560 +/- 0.0066 | 0.5763 | 0.5605 | 0.5034 | 0.1523 | 1.46 | YES | YES |
| s06 | gw_lr30_d1 | 64 | current | original | 0.5422 +/- 0.0082 | 0.5000 | 0.5653 | 0.4954 | 0.1757 | 1.44 | YES | YES |
| s07 | gw_lr30_d1 | 16 | p8 | original | 0.5113 +/- 0.0028 | 0.5138 | 0.5844 | 0.5476 | 0.1861 | 1.44 | YES | YES |
| s08 | gw_lr30_d1 | 64 | p8 | original | 0.5297 +/- 0.0068 | 0.5012 | 0.5947 | 0.5199 | 0.1667 | 1.39 | YES | YES |
| s09 | T3_strong_cursched | 16 | current | original | 0.4998 +/- 0.0015 | 0.4998 | 0.5575 | 0.5033 | 0.1836 | 1.48 | YES | YES |
| s10 | T3_strong_cursched | 64 | p8 | original | 0.5221 +/- 0.0110 | 0.5000 | 0.5892 | 0.5285 | 0.1705 | 1.43 | YES | YES |

Passing configs: s09, s07, s01, s10, s02, s08, s06, s05, s04. Stage 2: 1 config(s) x lambda {0,2} x 5 seeds = 10 runs, estimated 7.5 GPU-h (cap 12).
