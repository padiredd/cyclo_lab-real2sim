"""Download a texture library for the randomized surroundings and table: colour maps of CC0 materials from ambientCG
(https://ambientcg.com, public domain), a few per category of what a lab floor, wall or table top can look like.

Per material: the 1K-JPG zip is downloaded, only its *_Color.jpg is kept, resized to 512 px, saved as
<out>/<assetId>.jpg. manifest.json lists id, category, link and split: every 5th texture of a category is "heldout"
(for evaluating on textures the policy never saw), the rest "train".
Run on the host:  /usr/bin/python3 data_collection/surroundings/fetch_textures.py
"""
import argparse
import io
import json
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

API = "https://ambientcg.com/api/v2/full_json"
CATEGORIES = {   # ambientCG search term: how many materials
    "Wood": 8, "WoodFloor": 8, "Planks": 4, "Concrete": 8, "Plaster": 6, "Fabric": 10, "Carpet": 6, "Tiles": 8,
    "Marble": 4, "Paint": 4, "Leather": 4, "Metal": 4, "Cardboard": 2, "Paper": 2, "Asphalt": 3, "Bricks": 4,
    "Terrazzo": 3, "Rubber": 2,
}
SIZE = 512


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "cyclo-lab-texture-fetch"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def search(term, n):
    q = urllib.parse.urlencode({"type": "Material", "q": term, "limit": n, "sort": "Popular", "include": "downloadData"})
    assets = json.loads(get(f"{API}?{q}"))["foundAssets"]
    out = []
    for a in assets:
        zips = a["downloadFolders"]["default"]["downloadFiletypeCategories"]["zip"]["downloads"]
        url = next((d["fullDownloadPath"] for d in zips if d["attribute"] == "1K-JPG"), None)
        if url:
            out.append({"id": a["assetId"], "category": term, "link": a["shortLink"], "zip": url})
    return out


def fetch(entry, out):
    path = out / f"{entry['id']}.jpg"
    if not path.exists():
        with zipfile.ZipFile(io.BytesIO(get(entry["zip"], timeout=300))) as z:
            name = next(n for n in z.namelist() if n.endswith("_Color.jpg"))
            img = Image.open(io.BytesIO(z.read(name))).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
        img.save(path, quality=92)
    return entry["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="data_local/textures/ambientcg")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    entries, seen = [], set()
    for term, n in CATEGORIES.items():
        found = [e for e in search(term, n + 4) if e["id"] not in seen][:n]   # extra results cover overlaps
        for i, e in enumerate(found):
            e["split"] = "heldout" if i % 5 == 4 else "train"
            seen.add(e["id"])
        entries += found
        time.sleep(0.5)
    with ThreadPoolExecutor(4) as pool:
        for k, done in enumerate(pool.map(lambda e: fetch(e, out), entries)):
            print(f"[{k + 1}/{len(entries)}] {done}", flush=True)
    manifest = {"source": "ambientCG (CC0 1.0, public domain)", "size_px": SIZE,
                "textures": [{k: e[k] for k in ("id", "category", "link", "split")} for e in entries]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    n_train = sum(e["split"] == "train" for e in entries)
    print(f"{len(entries)} textures ({n_train} train, {len(entries) - n_train} heldout) in {out}")


if __name__ == "__main__":
    main()
