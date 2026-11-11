# Bottle cap opening (bimanual)

The left hand picks up a BODYARMOR LYTE 28 oz bottle by its lower end and holds it, leaning 0-15 deg, at an opening
station; the right hand comes down along the bottle axis, pinches the cap and unscrews it in up to three 50 deg strokes
until the thread releases (140-160 deg), then lifts the cap off. If the cap falls, the right hand picks it up from the
table. Goal state of every demo: cap in the right hand, bottle in the left. This is recipe **v4** (2026-11-08).
The bottle, cap and the thread physics are assets in `real2sim/assets/bottle/`. Design notes, measurements and the
change log: [HISTORY.md](HISTORY.md).

## Commands (repo root; GPU 4 or 5)

```bash
# collect demos (one env; failed attempts are retried until --episodes successes)
real2sim/run.sh --gpu 4 real2sim/tasks/bottle_cap/collect_open_v4.py --name my_bottle --seed 60 --episodes 3 \
    --max_attempts 8 --observer
#   --observer also records an outside view; visual randomization flags: collect_open_v4.py --help

# merge sets, then package selected episodes in the ROBOTIS MCAP layout and upload them for real-robot replay
python3 real2sim/tools/merge_sets.py --out data_local/sim_demos/my_bottle_all data_local/sim_demos/my_bottle_a data_local/sim_demos/my_bottle_b
python3 real2sim/tasks/bottle_cap/make_replay_upload.py --src data_local/sim_demos/my_bottle_all --recipe v4 \
    --out data_local/hf_upload/my_bottle --repo padiredd/<name> --episodes 0 1 2 3 4 [--public]
```

`make_replay_upload.py` exports with `real2sim/tools/export_robotis_mcap.py`, which needs the small MCAP venv in
`data_local/scratch_claude/mcap_venv` (mcap, pyarrow, yaml).

## Code

| file | role |
|---|---|
| `collect_open_v4.py` | collector: pick, carry and tilt, top-down pinch, twist strokes, re-grip, cap release, cap pick-up after a fall; success rule; `index.json` |
| `make_replay_upload.py` | sim episodes -> ROBOTIS robotis_v2 MCAP + first-frame sheet + dataset card -> Hugging Face |
| `real2sim/assets/bottle/` | bottle and cap USD (`build_lyte_usd.py`, `lyte_assets.py`, geometry, textures), thread model (`screw.py`), preview |

Earlier recipes (flat bottle, side opening, first top-down version) were removed in the 2026-11-11 cleanup; they are in
the git history (`git show pre-cleanup-2026-11-11:real2sim/tasks/bottle_cap/<file>`), and HISTORY.md describes them.

## Experiments

| folder | what |
|---|---|
| `experiments/v4_1000` | 1,000-success v4 collection with visual randomization (paused; see its README) |
| `experiments/v4_dp` | DP configs for the v4 demos (all, first 200) |

Public replay sets on Hugging Face: `padiredd/open_bottle_topdown_replay` and the later v2/v3 sets (HISTORY.md).
