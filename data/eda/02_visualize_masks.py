from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import random

ROOT = Path(__file__).resolve().parents[2]

TP_DIR = ROOT / "data" / "CASIA2" / "Tp"
GT_DIR = ROOT / "data" / "CASIA2" / "CASIA 2 Groundtruth"

IMAGE_EXTS = {".jpg", ".jpeg", ".tif", ".tiff"}

valid_pairs = []

for tp_path in TP_DIR.iterdir():
    if tp_path.suffix.lower() not in IMAGE_EXTS:
        continue

    gt_path = GT_DIR / f"{tp_path.stem}_gt.png"

    if not gt_path.exists():
        continue

    with Image.open(tp_path) as img, Image.open(gt_path) as mask:
        if img.size == mask.size:
            valid_pairs.append((tp_path, gt_path))

print("시각화 가능한 이미지 수:", len(valid_pairs))

random.seed(42)
samples = random.sample(valid_pairs, min(6, len(valid_pairs)))

fig, axes = plt.subplots(len(samples), 3, figsize=(12, 4 * len(samples)))

for i, (tp_path, gt_path) in enumerate(samples):

    image = np.array(Image.open(tp_path).convert("RGB"))

    # 우선 RGB 변환 후 확인용 마스크 생성
    mask_rgb = np.array(Image.open(gt_path).convert("RGB"))
    mask = np.any(mask_rgb > 127, axis=2)

    # Overlay 생성
    overlay = image.copy()
    overlay[mask] = (
        0.5 * overlay[mask] + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    axes[i, 0].imshow(image)
    axes[i, 0].set_title("Tampered Image")

    axes[i, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[i, 1].set_title("GT Mask")

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Overlay")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()

OUTPUT_DIR = ROOT / "results" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.savefig(OUTPUT_DIR / "mask_samples.png", dpi=150)
plt.show()