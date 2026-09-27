"""Make a local overview of the actual saved research figures for visual QA."""

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

out = Path("outputs/hf_sae_pilot/20260923_core")
paths = sorted((out / "figures").glob("*.png"))
assert paths
w, h = 750, 510
canvas = Image.new("RGB", (w * 2, h * ((len(paths) + 1) // 2)), "white")
draw = ImageDraw.Draw(canvas)
for i, path in enumerate(paths):
    im = Image.open(path).convert("RGB")
    thumb = ImageOps.contain(im, (w - 30, h - 40))
    x = (i % 2) * w + (w - thumb.width) // 2
    y = (i // 2) * h + 30
    canvas.paste(thumb, (x, y))
    draw.text(((i % 2) * w + 12, (i // 2) * h + 8), path.stem, fill="black")
canvas.save(out / "figure_overview.png")
print(out / "figure_overview.png")
