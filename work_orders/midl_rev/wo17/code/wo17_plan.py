"""WO-17 screen plan: task index -> (config, bottleneck K, recipe). 10 of the 16 combinations (see PRECOMMIT.md)."""
import sys
PLAN = [  # name,       toolbox config,        K,  recipe
    ("s01", "T3_strong",          16, "current"),
    ("s02", "T3_strong",          64, "current"),
    ("s03", "T3_strong",          16, "p8"),
    ("s04", "T3_strong",          64, "p8"),
    ("s05", "gw_lr30_d1",         16, "current"),
    ("s06", "gw_lr30_d1",         64, "current"),
    ("s07", "gw_lr30_d1",         16, "p8"),
    ("s08", "gw_lr30_d1",         64, "p8"),
    ("s09", "T3_strong_cursched", 16, "current"),
    ("s10", "T3_strong_cursched", 64, "p8"),
]
if __name__ == "__main__":
    n, c, k, r = PLAN[int(sys.argv[1])]
    print(c, k, r)
