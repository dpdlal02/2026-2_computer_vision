
from pathlib import Path
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

AU_DIR = ROOT / "data" / "CASIA2" / "Au"
TP_DIR = ROOT / "data" / "CASIA2" / "Tp"

OUTPUT_DIR = ROOT / "results" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

records = []

# 정상 이미지와 조작 이미지 모두 분석
for label, folder in [("Authentic", AU_DIR), ("Tampered", TP_DIR)]:

    for path in sorted(folder.iterdir()):

        if path.suffix.lower() not in IMAGE_EXTS:
            continue

        with Image.open(path) as img:
            width, height = img.size

        records.append({
            "filename": path.name,
            "type": label,
            "width": width,
            "height": height,
            "resolution": width * height,
            "aspect_ratio": width / height,
            "orientation": (
                "Landscape" if width > height
                else "Portrait" if width < height
                else "Square"
            )
        })

df = pd.DataFrame(records)

# 기본 통계
print("\n[전체 이미지 수]")
print(df["type"].value_counts())

print("\n[이미지 크기 통계]")
print(
    df.groupby("type")[
        ["width", "height", "resolution", "aspect_ratio"]
    ].describe().round(2).to_string()
)

print("\n[이미지 방향 분포]")
print(pd.crosstab(df["type"], df["orientation"]))

print("\n[가장 빈번한 이미지 크기 TOP 10]")
print(
    df.groupby(["width", "height"])
    .size()
    .sort_values(ascending=False)
    .head(10)
)

# 정사각형 Resize 시 비율 왜곡 정도
df["distortion_factor"] = np.maximum(
    df["aspect_ratio"],
    1 / df["aspect_ratio"]
)

print("\n[정사각형 Resize 시 형태 왜곡 지표]")
print(df.groupby("type")["distortion_factor"].describe().round(2))

print("\n[Aspect Ratio 1.5 초과 또는 0.67 미만]")
distorted = (
    (df["aspect_ratio"] > 1.5)
    | (df["aspect_ratio"] < 1 / 1.5)
)

print(f"{distorted.sum()} / {len(df)} ({distorted.mean()*100:.2f}%)")

# CSV 저장
df.to_csv(
    OUTPUT_DIR / "image_resolution_statistics.csv",
    index=False
)

# 시각화
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

axes[0].hist(df["width"], bins=40, edgecolor="black")
axes[0].set_title("Image Width")
axes[0].set_xlabel("Width (pixels)")
axes[0].set_ylabel("Number of Images")

axes[1].hist(df["height"], bins=40, edgecolor="black")
axes[1].set_title("Image Height")
axes[1].set_xlabel("Height (pixels)")

axes[2].hist(df["aspect_ratio"], bins=40, edgecolor="black")
axes[2].set_title("Aspect Ratio")
axes[2].set_xlabel("Width / Height")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "image_resolution_distribution.png",
    dpi=200
)
plt.show()
