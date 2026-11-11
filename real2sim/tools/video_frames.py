"""Contact sheet of frames from an mp4: video_frames.py <mp4> <out.jpg> <frame> [<frame> ...] (0-based, 15 fps)."""
import sys
import imageio_ffmpeg
import numpy as np
from PIL import Image
src, out, want = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3:]]
reader = imageio_ffmpeg.read_frames(src)
meta = reader.__next__()
w, h = meta["size"]
frames = {}
for i, buf in enumerate(reader):
    if i in want:
        frames[i] = Image.fromarray(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
    if i > max(want):
        break
print("total read", i, "size", w, h)
cols = 2
tiles = [frames[i].resize((w // 2, h // 2)) for i in want if i in frames]
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w // 2, rows * h // 2))
for k, t in enumerate(tiles):
    sheet.paste(t, ((k % cols) * w // 2, (k // cols) * h // 2))
sheet.save(out)
