# Deviations and interruptions (frozen files unchanged)
1. 2026-12-01, log last written 02:17:17 EST. The run stopped after 2 of 17 cells (s101 base, s101 dense). Modal refused the third
   cell (s101 attr): `ConflictError: workspace ... is disabled`. The cause is not known from the app logs. The shell reported exit 0
   only because the command ended in `tail`. All 9 frozen hashes verified after the stop.
   Nothing was judged by judges 2/3, scored or analyzed. Outcome fields of confirm.log were masked when checking.
   Plan: when the workspace is enabled, rerun `confirm.py` unchanged. Finished cells are cached; s101 attr starts from scratch.
   Each cell is generated in its own call, so the interruption is not a stopping decision based on outcomes.
2. 2026-12-01 ~02:18 EST. One unchanged retry was refused with the same ConflictError before any GPU started (exit 1, no new cell, usage still $31.01). Attempt 1 log: confirm_attempt1.log. Waiting for the account owner.
3. 2026-12-01 06:49:46 EST. User reported Modal fixed; confirm.py restarted unchanged (all 17 cells still planned, 2 cached). Attempt 2 log: confirm_attempt2.log.
4. 2026-12-01 11:14:33 EST. With 7 of 17 cells done and no outcome viewed, the user chose to drop the six secondary cells (proj_matched, act, align on builds 101-102) to save about $32. Primary and co-primary cells, scoring and analysis are unchanged. confirm.py is not edited; it will be stopped externally once s105_attr.json is saved. Any partly generated secondary cell is discarded unseen. Consequence: no confirmatory selector-control data; pilot only.
5. 2026-12-01 14:38:38 EST. 11 primary cells labelled; runner and Modal app stopped.
6. 2026-12-01 14:43:17 EST. Scored and analyzed once, no judge errors, hashes verified beforehand. Modal app stopped, 0 containers. The watcher's 'exit 1' was grep -c finding no containers.
