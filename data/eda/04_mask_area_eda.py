from pathlib import Path
from PIL import Image
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
TP_DIR = ROOT / "data" / "CASIA2" / "Tp"
GT_DIR = ROOT / "data" / "CASIA2" / "CASIA 2 Groundtruth"
OUTPUT_DIR = ROOT / "results" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".tif", ".tiff"}

records = []
invalid_masks = []
channel_issues = []

for tp_path in sorted(TP_DIR.iterdir()):
    if tp_path.suffix.lower() not in IMAGE_EXTS:
        continue

    gt_path = GT_DIR / f"{tp_path.stem}_gt.png"

    if not gt_path.exists():
        continue

    with Image.open(tp_path) as img, Image.open(gt_path) as gt:
        if img.size != gt.size:
            continue

        arr = np.array(gt)

        # RGB/RGBA 채널 일치 여부 확인
        if arr.ndim == 3:
            if not (
                np.array_equal(arr[:, :, 0], arr[:, :, 1])
                and np.array_equal(arr[:, :, 1], arr[:, :, 2])
            ):
                channel_issues.append(gt_path.name)
                continue

            if arr.shape[2] == 4 and not np.all(arr[:, :, 3] == 255):
                channel_issues.append(gt_path.name)
                continue

        mask = np.array(gt.convert("L"))
        binary_mask = mask > 127

        ratio = binary_mask.mean()

        if ratio == 0 or ratio == 1:
            invalid_masks.append(gt_path.name)

        records.append({
            "filename": tp_path.name,
            "width": img.width,
            "height": img.height,
            "mask_mode": gt.mode,
            "area_ratio": ratio,
            "area_percent": ratio * 100,
            "is_empty": ratio == 0,
            "is_full": ratio == 1,
        })

df = pd.DataFrame(records)

print("\n[전체 GT Mask 분석]")
print("분석 이미지 수:", len(df))
print("채널 이상:", len(channel_issues))
print("빈/전체 마스크:", len(invalid_masks))

print("\n[조작 영역 비율 통계 (%)]")
print(df["area_percent"].describe())

print("\n[조작 영역 비율 구간별 개수]")
bins = [0, 1, 5, 10, 20, 40, 60, 80, 100]
labels = [
    "0-1%", "1-5%", "5-10%", "10-20%",
    "20-40%", "40-60%", "60-80%", "80-100%"
]

df["area_group"] = pd.cut(
    df["area_percent"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

print(df["area_group"].value_counts().sort_index())

# CSV 저장
df.to_csv(OUTPUT_DIR / "mask_area_statistics.csv", index=False)

# Histogram
plt.figure(figsize=(9, 5))
plt.hist(df["area_percent"], bins=40, edgecolor="black")
plt.xlabel("Manipulated Area (%)")
plt.ylabel("Number of Images")
plt.title("Distribution of Manipulated Area Ratio")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "mask_area_distribution.png", dpi=200)
plt.show()

# 이상 파일 목록 저장
pd.DataFrame({"filename": channel_issues}).to_csv(
    OUTPUT_DIR / "channel_issues.csv", index=False
)

pd.DataFrame({"filename": invalid_masks}).to_csv(
    OUTPUT_DIR / "invalid_masks.csv", index=False
)