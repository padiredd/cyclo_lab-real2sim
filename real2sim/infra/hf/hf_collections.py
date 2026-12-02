"""Group padiredd's Hugging Face repos into one Collection per day (user, 2026-10-31: "a folder by date").

HF has no folders for repos, so each Arizona (MST, UTC-7, no DST) date gets a public Collection titled "YYYY-MM-DD"
holding every model + dataset repo created that day, sorted by creation time, with a short note per repo (recipe /
eval numbers from NOTES). Repos stay where they are; links do not change. Repos created before 2026-10-28 (pre-project)
are skipped. Also makes every private MODEL repo from that date on public (user: runs public by default;
KEEP_PRIVATE lists exceptions; datasets untouched). Idempotent: run it again any time; --watch re-runs every 10 min so new uploads land in their day.

    HF_HOME=/mount/scratch3/prabhath/huggingface_cache <lerobot env>/bin/python real2sim/infra/hf/hf_collections.py [--watch]
"""
import argparse
import datetime as dt
import time

from huggingface_hub import HfApi

OWNER = "padiredd"
AZ = dt.timezone(dt.timedelta(hours=-7))          # Arizona = MST all year
FIRST_DAY = dt.date(2026, 10, 28)
KEEP_PRIVATE = set()                              # model repo names the user wants left private (datasets are never touched)

# Notes shown on each collection card (max 500 chars). Eval = 50 sim episodes unless noted.
NOTES = {
    "pick-cup-place-basket-sim-cap-replay5": "5 CaP sim demos of the bimanual cup handover onto the 3.25 in basket (SG2, CAD gripper, right close 0.45 = no finger-through-cup), ROBOTIS robotis_v2 MCAP layout.",
    "pick-cube-lime-sim-100-leftcam-heavyaug-dp": "First sim block-pick DP: 100 demos, left head cam, heavy aug. 100k: DDPM 38/50 (76%), DDIM-10 46/50 (92%).",
    "pick-cube-lime-sim-250-board-wrist-heavyaug-dp": "250 demos, board env, wrist cams only, heavy aug. 100k: DDPM 22/50 (44%), DDIM-10 16/50 (32%).",
    "pick-cube-lime-sim-250-board-3cam-heavyaug-dp": "250 demos, board env, 3 cams, heavy aug (baseline). 100k: DDPM 47/50 (94%), DDIM-10 43/50 (86%).",
    "pick-cube-lime-sim-250-board-3cam-heavyaug-sn1deg-dp": "Baseline + 1 deg joint-state noise. 100k: DDPM 50/50, DDIM-10 50/50.",
    "pick-cube-lime-sim-250-board-3cam-heavyaug-sn1deg-drop10-dp": "Baseline + 1 deg state noise + 10% state dropout. 100k: DDPM 50/50, DDIM-10 50/50.",
    "pick-cube-lime-sim-250-board-dr-3cam-dp": "250 domain-randomized demos, 3 cams. 100k clean scene: 50/50 both samplers; under DR: DDIM-10 43/50, DDPM 40/50; held-out textures 45/50, 42/50.",
    "pick-cube-lime-sim-250-board-replay5": "5 sim demos of the 250-board set in the ROBOTIS robotis_v2 MCAP layout (BG2).",
    "pick-cube-lime-sim-sg2-rev1pads-29in-replay5": "5 sim demos, real-matched SG2 + Rev 1 pads + 29 in table, ROBOTIS MCAP layout.",
    "pick-cube-topdown-25cm-500-3cam-heavyaug-dp": "Top-down grasp, 500 clean demos with FIXED timing, heavy aug. 100k: DDPM 15/50, DDIM-10 22/50; 60k DDIM-10 32/50. Fails by closing on a clock (timing bug).",
    "pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg-dp": "Top-down, clean fixed-timing set, heavy aug + 1 deg state noise. 100k DDIM-10 35/50, 60k 37/50.",
    "pick-cube-topdown-25cm-dr-500-3cam-dp": "Top-down, 500 DR demos (visual DR + varied timing). 100k DDIM-10 41/50 (41/41 valid), 60k 39/50; edge points DDIM-10 16/18, DDPM 14/18.",
    "pick-cube-topdown-25cm-500-3cam": "Dataset: 500 clean top-down demos (77,220 frames), LeRobot v3. Fixed demo timing (see the timing bug).",
    "groot-blockpick-clean": "GR00T N1.7 on the clean top-down set, heavy aug + 1 deg state noise (local GPU run). step-20000: 11/50 (22%).",
    "dp-blockpick-varied-timing": "DP on the varied-timing top-down set (clean visuals, x 0.28-0.48), heavy aug. 100k: DDPM 50/50, DDIM-10 49/50; 60k DDIM-10 45/50.",
    "pick-cube-lime-sim-topdown-varied-timing-replay5": "5 varied-timing top-down demos with the block fully in the left-wrist first frame, ROBOTIS MCAP layout.",
    "groot-blockpick-dr-statenoise": "GR00T N1.7 on the DR top-down set, heavy aug + 1 deg state noise (Sol).",
    "groot-blockpick-dr-defaultaug": "GR00T N1.7 on the DR top-down set, repo default aug, no state noise (Sol).",
    "dp-blockpick-dr-statenoise": "DP on the DR top-down set, heavy aug + 1 deg state noise (Sol). Not evaluated yet.",
    "dp-blockpick-varied-timing-statenoise": "DP on the varied-timing top-down set, heavy aug + 1 deg state noise (Sol). Not evaluated yet.",
    "dp-blockpick-dr-noaug-statenoise": "DP on the DR top-down set, no image aug, 1 deg state noise (Sol). Not evaluated yet.",
    "groot-blockpick-clean-run2-statenoise": "GR00T N1.7 on the clean top-down set, heavy aug + 1 deg state noise (Sol rerun).",
    "groot-blockpick-varied-timing-statenoise": "GR00T N1.7 on the varied-timing top-down set, heavy aug + 1 deg state noise (Sol).",
    "pick-cube-topdown-region10k-raw": "Raw collector output behind region10k-full: 11,734 episodes (24 failed kept), full-resolution mp4 per camera, obs.npz (state/action/cube/tcp poses, pushes) and meta.json (block pose, lights, table height, start offsets).",
    "dp-blockpick-10k-cotrain-real075-statenoise": "DP co-trained on region10k-full sim (11,710 eps) + 14 real lime-block teleop demos, alpha 0.75 real per sample, heavy aug, 1 deg left-arm state noise, 100k steps batch 32 (RTX 4090).",
    "dp-blockpick-10k": "DP on region10k-full-dr2 (11,710 sim eps, whole left-arm region), heavy image aug, 100k steps batch 32 (A5000).",
    "dp-blockpick-10k-statenoise": "DP on region10k-full-dr2 (11,710 sim eps), heavy image aug + 1 deg left-arm joint-state noise, 100k steps batch 32 (A5000).",
    "pick-cube-topdown-regiondr10k-dr-dr2-3cam": "Dataset: 10K top-down left-arm block picks over the whole pickable region with dr2 + full visual DR (backdrop, table colour/texture, block look), 3 cams 240x240, LeRobot v3.",
    "pick-cube-topdown-region10k-dr-dr2-3cam": "Dataset: 10,000 top-down left-arm block picks over the whole pickable region, dr2 (start pose, pushes, gripper, table height, lights, spotlights, cameras) PLUS appearance DR (backdrop: real lab photo / ambientCG texture / grid; table: nominal / colour / texture; block colour + roughness), 3 cams 240x240, LeRobot v3.",
    "pick-cube-topdown-region10k-full-dr2-3cam": "Dataset: 11,710 top-down left-arm block picks over the whole pickable region (x 0.275-0.50, y -0.07-0.64) with dr2 (start pose, pushes, gripper, table height, lights 0.15-3x, spotlights, cameras), 3 cams 240x240, LeRobot v3.",
    "Ablation_Block_visual": "DR ablation: 2,000 CaP block-pick sim demos (2k_withoutpush recipe), VISUAL randomization only (table look, backdrop, block colour, room + spot lights). Paired episode-for-episode with Ablation_Block_physical.",
    "dp-yellowthrow-715": "DP on the 715 yellow-block -> bowl throw demos (left arm, head + wrist cams), 100k steps batch 32. Sim (5.1, real look, 25 layouts): DDIM-10 7/25 in bowl, 25/25 picked, 21 safe; DDPM-100 8/25. Misses land long (near bowls 1/15).",
    "fm-yellowthrow-715": "Flow matching (dpflow plugin, DP network) on the 715 yellow-block throw demos, 100k steps. Sim (5.1, real look, 25 layouts): 10 steps 7/25 in bowl, 4 steps 8/25 at 33 ms per chunk.",
    "cm-yellowthrow-715": "Consistency distillation (dpcm plugin) from dp-yellowthrow-715 100k, 50k steps. Sim: 1 step 3/25, 2 steps 4/25 in bowl; every episode jerky (0/25 safe), not deployable as is.",
    "Yellow_block_throw_left_arm_only_5974": "5,974 successful yellow-block -> blue bowl throws, left-arm-only LeRobot layout (state 14 / action 8, head + left wrist 240x240, 15 fps). Episodes 0-797 from Isaac Sim 5.1 (lab server), the rest Isaac Sim 6.2 on Sol. Superset of the 715 set.",
    "Yellow_block_throw_left_arm_only_5974_raw":"Raw collector output behind the 5,974-demo yellow-block -> blue bowl throw set: 55 finished Sol chunks (Isaac Sim 6.2), complete batches of 8 cut-off Sol chunks, 10 lab-server chunks (Isaac Sim 5.1, 83 % success). Failures included.",
    "Ablation_Block_physical": "DR ablation: 2,000 CaP block-pick sim demos (2k_withoutpush recipe), PHYSICAL randomization only (start pose +-2 deg, table height -2..+2 cm, camera mount/FOV). Paired episode-for-episode with Ablation_Block_visual.",
}


def sync(api):
    repos = [(m, "model") for m in api.list_models(author=OWNER, full=True)] + \
            [(d, "dataset") for d in api.list_datasets(author=OWNER, full=True)]
    by_day = {}
    for r, kind in repos:
        day = r.created_at.astimezone(AZ).date()
        if day >= FIRST_DAY:
            by_day.setdefault(day, []).append((r.created_at, r.id, kind))
    # user 2026-10-31: model runs are public by default (upload scripts may still create them private)
    for r, kind in repos:
        if kind == "model" and r.private and r.created_at.astimezone(AZ).date() >= FIRST_DAY \
                and r.id.split("/", 1)[1] not in KEEP_PRIVATE:
            api.update_repo_settings(r.id, private=False)
            print(f"made public: {r.id}")
    existing = {c.title: c for c in api.list_collections(owner=OWNER, limit=100)}
    added = 0
    for day, items in sorted(by_day.items()):
        title = day.isoformat()
        if title in existing:
            col = api.get_collection(existing[title].slug)
        else:
            col = api.create_collection(title=title, namespace=OWNER, private=False, exists_ok=True,
                                        description=f"Models and datasets created on {title} (Arizona time).")
            print(f"created collection {title}: https://huggingface.co/collections/{col.slug}")
        have = {i.item_id: i for i in col.items}
        for _, rid, kind in sorted(items):
            note = NOTES.get(rid.split("/", 1)[1])
            if rid not in have:
                api.add_collection_item(col.slug, item_id=rid, item_type=kind, note=note, exists_ok=True)
                print(f"  {title}: + {rid}")
                added += 1
            elif note and have[rid].note != note:
                api.update_collection_item(col.slug, have[rid].item_object_id, note=note)
                print(f"  {title}: note updated {rid}")
    return added


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true", help="re-sync every 10 minutes")
    a = ap.parse_args()
    api = HfApi()
    while True:
        try:
            n = sync(api)
            print(time.strftime("%F %T UTC", time.gmtime()), f"sync done, {n} added", flush=True)
        except Exception as e:  # network etc.: retry next round
            print(time.strftime("%F %T UTC", time.gmtime()), f"sync failed: {type(e).__name__}: {e}", flush=True)
        if not a.watch:
            break
        time.sleep(600)
