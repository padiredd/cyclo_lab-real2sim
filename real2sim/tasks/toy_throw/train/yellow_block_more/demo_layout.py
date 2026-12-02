"""Block / bowl placement of the 5,974 training demos, for the model cards (where to put the block and bowl).

The raw collector output was deleted here after its upload, so the per-episode meta.json files are read back from
padiredd/Yellow_block_throw_left_arm_only_5974_raw (only the meta.json files, ~6.6k small files; HF throttles them,
so they go to data_local/yb5974_meta_tmp where a rerun resumes; that folder is deleted at the end). Keeps the successful
episodes (meta "success" = in the bowl AND safe, the converter's rule) and writes demo_layout_5974.json next to this
file: one row per episode [block x, block y, block yaw deg, bowl x, bowl y] in the robot frame (m).
    HF_HOME=/mount/scratch3/prabhath/huggingface_cache <lerobot env>/bin/python demo_layout.py
"""
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

RAW = "padiredd/Yellow_block_throw_left_arm_only_5974_raw"
OUT = Path(__file__).resolve().parent / "demo_layout_5974.json"

TMP = Path("/mount/scratch4/prabhath/cyclo_lab/data_local/yb5974_meta_tmp")  # resumable: HF throttles many small files
d = Path(snapshot_download(RAW, repo_type="dataset", allow_patterns=["*/meta.json"], local_dir=TMP, max_workers=4))
metas = [json.loads(f.read_text()) for f in sorted(d.glob("*/*/episode_*/meta.json"))]
rows = [[m["toy_xy"][0], m["toy_xy"][1], m["block_yaw_deg"], m["basket_xy"][0], m["basket_xy"][1]]
        for m in metas if m["success"]]
print(f"{len(metas)} episodes, {len(rows)} successful")
assert len(rows) == 5974, len(rows)
OUT.write_text(json.dumps({"source": RAW, "columns": ["block_x", "block_y", "block_yaw_deg", "bowl_x", "bowl_y"],
                           "rows": rows}))
print("wrote", OUT)
shutil.rmtree(TMP)
