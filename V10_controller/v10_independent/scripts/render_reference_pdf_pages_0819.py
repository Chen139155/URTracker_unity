from __future__ import annotations

import math
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


PDF_PATH = Path(
    r"D:/xwechat_files/wxid_c4rflua3u7u622_d43d/msg/file/2026-06/"
    r"An online reinforcement learning method to improve control adaptability in.pdf"
)
OUT_DIR = Path(r"D:/RL/figures/reference_online_rl_boxplot_style")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(PDF_PATH)
    thumbnails: list[tuple[int, Image.Image]] = []
    mat = fitz.Matrix(0.55, 0.55)

    for page_idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=mat, alpha=False)
        page_path = OUT_DIR / f"page_{page_idx:02d}.png"
        pix.save(page_path)
        thumbnails.append((page_idx, Image.open(page_path).convert("RGB")))

    cols = 3
    width = max(im.width for _, im in thumbnails)
    height = max(im.height for _, im in thumbnails) + 28
    rows = math.ceil(len(thumbnails) / cols)
    sheet = Image.new("RGB", (cols * width, rows * height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    for idx, (page_idx, image) in enumerate(thumbnails):
        x = (idx % cols) * width
        y = (idx // cols) * height
        draw.text((x + 8, y + 6), f"Page {page_idx}", fill=(0, 0, 0))
        sheet.paste(image, (x, y + 28))

    sheet.save(OUT_DIR / "contact_sheet.png")
    print(OUT_DIR / "contact_sheet.png")


if __name__ == "__main__":
    main()
